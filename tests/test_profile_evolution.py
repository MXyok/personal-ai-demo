from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from user_profile.grpo_export import export_jsonl, training_examples
from user_profile.lupe_evolver import ProfileEvolution, interactions
from user_profile.predictor_eval import FrozenPredictor, parse_rating, preference_reward, rolling_evaluate

ORIGIN = datetime(2026, 11, 1, tzinfo=timezone.utc)


def event(index, label="摄影", action="search", *, day=0, **updates):
    timestamp = (ORIGIN + timedelta(days=day, minutes=index)).isoformat()
    return {
        "id": f"run:event-{index}", "event_id": f"event-{index}", "status": "closed",
        "subject": "机主", "concepts": [label], "summary": f"行动结果 {label} {index}",
        "action_kind": action, "start": timestamp, "end": timestamp, "app": "相册",
        "frame_ids": [f"frame-{index}"], **updates,
    }


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "profile.sqlite3"

    def test_chunk_trigger_evidence_and_audit(self):
        store = ProfileEvolution(self.path)
        rows = [event(index) for index in range(14)]
        self.assertIsNone(store.evolve(rows, as_of=ORIGIN + timedelta(hours=1))["version"])
        outcome = store.evolve(rows + [event(14)], as_of=ORIGIN + timedelta(hours=2))
        self.assertEqual(outcome["input_count"], 15)
        self.assertIn("摄影", outcome["text"])
        self.assertLessEqual(len(outcome["text"]), 800)
        claim = outcome["assertions"][0]
        self.assertEqual(claim["dimension"], "stable")
        self.assertEqual(claim["support_count"], 15)
        self.assertIn("run:event-0", claim["event_ids"])
        self.assertIn("frame-0", claim["frame_ids"])
        self.assertIn("Add", {step["op"] for step in outcome["operations"]})
        self.assertEqual(store.evolve(rows + [event(14)], as_of=ORIGIN + timedelta(hours=3))["version"],
                         outcome["version"])
        self.assertEqual(len(store.history()), 1)

    def test_timed_chunk_and_filtering_owner_duplicate(self):
        store = ProfileEvolution(self.path)
        rows = [
            event(0, "咖啡", chain_id="chain"),
            event(1, "咖啡", chain_id="chain"),
            event(2, "咖啡", attribution_conflict=True),
            event(3, "咖啡", disclaimer=True),
            event(4, "咖啡", subject="联系人"),
            event(5, "咖啡", status="open"),
            event(6, "汽车", "view"),
            event(7, "新闻", "view"),
        ]
        self.assertEqual(len(interactions(rows)), 3)
        self.assertIsNone(store.evolve(rows, as_of=ORIGIN + timedelta(days=2))["version"])
        result = store.evolve(rows, as_of=ORIGIN + timedelta(days=3, minutes=1))
        self.assertEqual(result["input_count"], 3)
        self.assertEqual(result["text"], "")
        self.assertEqual(result["assertions"][0]["status"], "candidate")
        self.assertEqual(result["assertions"][0]["support_count"], 1)

    def test_revision_recomputes_head_and_manual_is_current(self):
        store = ProfileEvolution(self.path, chunk_size=3)
        rows = [event(index) for index in range(3)]
        original = store.evolve(rows, as_of=ORIGIN + timedelta(hours=1))
        correction = [{"action": "remove", "key": "camera", "label": "相机", "aliases": ["摄影"]}]
        self.assertNotIn("摄影", store.latest(manual=correction)["text"])
        user_memory = [{"action": "modify", "label": "摄影", "text": "改用定焦镜头"}]
        self.assertIn("改用定焦镜头", store.latest(manual=user_memory)["text"])
        self.assertNotIn("改用定焦镜头", store.latest()["text"])
        rows[0], rows[1] = event(0, "人像", "view"), event(1, "人像", "view")
        revised = store.evolve(rows, as_of=ORIGIN + timedelta(hours=2))
        self.assertNotEqual(revised["version"], original["version"])
        self.assertNotIn("摄影", store.latest()["text"])
        self.assertIn("摄影", store.history()[1]["text"])
        self.assertEqual(store.rollback(original["version"])["version"], original["version"])
        self.assertEqual(store.evolve(rows, as_of=ORIGIN + timedelta(hours=3))["version"], original["version"])
        store.resume()
        self.assertEqual(store.evolve(rows, as_of=ORIGIN + timedelta(hours=3))["version"], revised["version"])

    def test_enhancement_decay_and_explicit_rejection(self):
        store = ProfileEvolution(self.path, chunk_size=3)
        rows = [event(index, has_comparison=True) for index in range(6)]
        with_evidence = store.evolve(rows, as_of=ORIGIN + timedelta(hours=1))
        self.assertIn("多次对比选项", with_evidence["text"])
        self.assertIn("Strengthen", {op["op"] for op in with_evidence["operations"]})
        rows.extend(event(index, "无关信息", "view") for index in range(6, 15))
        decayed = store.evolve(rows, as_of=ORIGIN + timedelta(hours=2))
        self.assertIn("Weaken", {op["op"] for op in decayed["operations"]})
        self.assertTrue(any(op["op"] == "Keep" for state in store.history() for op in state["operations"]))
        rows.extend([event(15, action="reject"), event(16, "案例", "view"), event(17, "案例", "view")])
        rejected = store.evolve(rows, as_of=ORIGIN + timedelta(hours=3))
        self.assertTrue(any(item["dimension"] == "avoid" for item in rejected["assertions"]))
        override = [{"label": "摄影", "action": "confirm", "text": "确认持续关注摄影"}]
        self.assertIn("确认持续关注摄影", store.latest(manual=override)["text"])
        self.assertNotIn("拒绝或屏蔽「摄影」", store.latest(manual=override)["text"])

    def test_model_candidate_keeps_evidence_and_uses_past_validation(self):
        store = ProfileEvolution(self.path, chunk_size=3)
        prompts = []
        targets = []

        def infer(prompt):
            prompts.append(prompt)
            return json.dumps({"reason": "重复交互", "assertions": {"摄影": "持续关注摄影", "未知主题": "添加"}})

        def predict(text, item):
            targets.append(item)
            return 4.0 if "持续关注摄影" in text else 2.0

        rows = [event(index, session_intent="会话主导兴趣") for index in range(6)]
        result = store.evolve(rows, as_of=ORIGIN + timedelta(hours=1), infer=infer, predictor=predict, samples=4)
        self.assertIn("会话主导兴趣", prompts[0])
        self.assertIn("持续关注摄影", result["text"])
        self.assertNotIn("未知主题", result["text"])
        self.assertEqual(result["utility"], 1.0)
        self.assertTrue(targets)
        self.assertTrue(all("rating" not in target and "summary" not in target for target in targets))

    def test_predictor_and_rolling_time_barrier(self):
        self.assertEqual(parse_rating("<rating>1.00</rating>"), 1)
        for invalid in ("<rating>0.50</rating>", "<rating>5.01</rating>", "result <rating>3.00</rating>"):
            with self.assertRaises(ValueError):
                parse_rating(invalid, strict=True)
        self.assertEqual(preference_reward(1, 5), 0)
        seen = []
        predictor = FrozenPredictor(lambda prompt: seen.append(prompt) or "<rating>4.00</rating>")
        rows = [event(0, "摄影"), event(1, "摄影"), event(2, "建筑"),
                event(3, "未来目标"), event(4, "下一个目标"), event(5, "再下一个目标"),
                event(6, "更远目标")]
        output = rolling_evaluate(rows, predictor=predictor, cutoff_every=3, chunk_size=3, negatives=1)
        self.assertEqual(output["count"], 2)
        self.assertEqual(output["mae"], 0)
        self.assertEqual(output["ranking_count"], 2)
        self.assertGreater(output["ndcg"]["5"], 0)
        first_profile = seen[0].split("目标：")[-2]
        self.assertNotIn("未来目标", first_profile)
        self.assertNotIn("行动结果", seen[0])

    def test_training_labels_are_kept_out_of_prompt(self):
        rows = [event(0), event(1), event(2), event(3, "后续目标"), event(4, "尾部")]
        examples = list(training_examples(rows, chunk_size=3))
        self.assertEqual(len(examples), 1)
        example = examples[0]
        self.assertLess(example["extra_info"]["chunk_end"], example["extra_info"]["target_time"])
        self.assertNotIn("后续目标", example["prompt"][0]["content"])
        self.assertEqual(example["reward_model"]["ground_truth"]["item"]["labels"], ["后续目标"])
        output = self.path.with_suffix(".jsonl")
        self.assertEqual(export_jsonl(rows, output, chunk_size=3), 1)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), example)


if __name__ == "__main__":
    unittest.main()
