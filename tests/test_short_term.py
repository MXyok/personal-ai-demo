from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from short_term.prompt_opt import build_cases, optimize
from short_term.service import ShortTerm


BASE_TIME = datetime(2026, 11, 15, 10, tzinfo=timezone.utc)


def time_at(minutes):
    return BASE_TIME + timedelta(minutes=minutes)


def evidence(event_id, minutes, *, app="微信", concepts=(), summary="", **additional):
    start = time_at(minutes)
    return {
        "id": event_id, "event_id": event_id, "device_id": "phone", "run_id": "run", "status": "closed",
        "start": start.isoformat(), "end": (start + timedelta(seconds=5)).isoformat(),
        "app": app, "concepts": list(concepts), "summary": summary or event_id,
        "action_kind": "input", "subject": "机主", "frame_ids": [f"frame-{event_id}"],
        **additional,
    }


class ShortTermTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.store = ShortTerm(Path(self.scratch.name) / "short_term.sqlite3")

    def test_cross_app_resume_then_expire_with_owner_grounding(self):
        first = evidence("camera-search", 0, summary="搜索索尼 A6700 的视频防抖",
                         entities=["索尼 A6700"], entry_trace={"source": "search", "frame_id": "search-screen"})
        unrelated = evidence("delivery", 1, app="微信", concepts=["快递"], summary="查询包裹送达时间")
        ignored = evidence("notification", 2, app="抖音", concepts=["索尼 A6700"], subject="他人")
        result = self.store.refresh([first, unrelated, ignored], as_of=time_at(3))
        camera = next(row for row in result["sessions"] if row["event_ids"] == ["camera-search"])
        new = evidence("camera-compare", 20, app="京东", summary="比较索尼 A6700 和富士 XS20 的机身重量",
                       entities=["索尼 A6700", "富士 XS20"], action_kind="open")
        self.assertIsNone(self.store.context(as_of=time_at(17))["session_id"])

        result = self.store.refresh([new], as_of=time_at(21))
        self.assertEqual(result["session_id"], camera["session_id"])
        self.assertEqual(result["event_ids"], ["camera-search", "camera-compare"])
        self.assertEqual(result["evidence_frame_ids"], ["frame-camera-search", "search-screen", "frame-camera-compare"])
        self.assertNotIn("notification", str(result))
        self.assertEqual(self.store.context(as_of=time_at(38))["sessions"], [])

        self.store.refresh([], as_of=time_at(66))
        closed = {item["session_id"]: item for item in self.store.closed_interests()}
        self.assertEqual(closed[camera["session_id"]]["entities"], ["索尼 A6700", "富士 XS20"])
        self.assertEqual(closed[camera["session_id"]]["evidence_ids"], ["camera-search", "camera-compare"])

    def test_lock_pauses_idle_timer_and_suppresses_live_context(self):
        first = evidence("query", 0, concepts=["桂林"], summary="检索桂林景点")
        locked = evidence("lock", 5, subject="系统", device_state={"locked": True})
        unlocked = evidence("unlock", 20, subject="系统", device_state={"locked": False})
        self.store.refresh([first, locked], as_of=time_at(9))
        self.assertIsNone(self.store.context(as_of=time_at(9))["session_id"])
        self.store.refresh([unlocked], as_of=time_at(23))
        self.assertEqual(self.store.context(as_of=time_at(23))["event_ids"], ["query"])
        self.assertIsNone(self.store.context(as_of=time_at(31))["session_id"])

    def test_model_evidence_validation_and_retry_bound(self):
        item = evidence("shop", 0, app="京东", concepts=["索尼"], summary="搜索索尼相机预算 8000 元")
        calls = []

        def invalid(prompt):
            calls.append(prompt)
            return json.dumps({"combinations": [{
                "source_ids": ["fabricated"], "inferred_intent": "伪造目标", "confidence": 1,
            }], "dominant": {"source_ids": ["fabricated"]}})

        result = self.store.refresh([item], as_of=time_at(1), infer=invalid)
        self.assertEqual(result["sessions"][0]["mode"], "rules")
        self.store.refresh([item], as_of=time_at(2), infer=invalid)
        self.assertEqual(len(calls), 1)

        def valid(prompt):
            calls.append(prompt)
            return json.dumps({
                "combinations": [{"source_ids": ["shop"], "pattern": "搜相机", "inferred_intent": "比较索尼相机",
                                  "confidence": 0.95}],
                "dominant": {"source_ids": ["shop"], "entities": ["索尼", "富士"],
                             "constraints": {"budget": "8000 元", "fiction": "不存在"}, "stage": "exploring",
                             "urgency": "low", "evidence_frame_ids": ["invented"]},
            })

        result = self.store.refresh([item], as_of=time_at(7), infer=valid)
        dominant = result["dominant_short_term_intent"]
        self.assertEqual(result["sessions"][0]["mode"], "model")
        self.assertEqual(dominant["entities"], ["索尼"])
        self.assertEqual(dominant["constraints"], {"budget": "8000 元"})
        self.assertEqual(dominant["evidence_frame_ids"], ["frame-shop"])
        self.store.refresh([item], as_of=time_at(8), infer=valid)
        self.assertEqual(len(calls), 2)
        result = self.store.refresh([{"id": "shop", "status": "deleted"}], as_of=time_at(9), infer=valid)
        self.assertIsNone(result["dominant_short_term_intent"])

    def test_stream_isolation_and_maximum_model_calls(self):
        items = [evidence(f"topic-{i}", i, concepts=["相机"], run_id=f"run-{i}") for i in range(5)]
        calls = []

        def infer(prompt):
            calls.append(prompt)
            return ""

        result = self.store.refresh(items, as_of=time_at(6), infer=infer)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(result["sessions"]), 3)
        self.assertTrue(all(len(session["event_ids"]) == 1 for session in result["sessions"]))

    def test_offline_prompt_selection_has_temporal_holdouts(self):
        events = []
        for i in range(8):
            topic = f"device{i}"
            events.extend([
                evidence(f"prefix-{i}", 60 * i, app="京东", concepts=[topic], summary=f"{topic} 搜索线索"),
                evidence(f"target-{i}", 60 * i + 2, app="京东", concepts=[topic], summary=f"{topic} 筛选结果"),
            ])
        current = time_at(550)
        self.store.refresh(events, as_of=current)
        cases = build_cases(self.store.training_sessions(), candidate_count=3)["shopping_research"]
        self.assertGreaterEqual(len(cases), 3)
        for case in cases:
            self.assertTrue(all(candidate.end_ts < case.prefix[-1].end_ts
                                for candidate in case.candidates if candidate != case.target))

        def model(request):
            if request.startswith("反思"):
                return json.dumps({"reasons": ["低估了相关型号"], "refined_prompt": "PrioritizeExactEntity",
                                   "variant": "PreferExactEntity"})
            case, _ = json.JSONDecoder().raw_decode(request.split("\n案例：", 1)[1])
            self.assertIn(f"Allowed IDs: {list(range(1, len(case['candidates']) + 1))}", request)
            topic = case["prefix"][-1]["entities"][0]
            target = next(item["id"] for item in case["candidates"] if item["summary"] == f"{topic} 筛选结果")
            others = [item["id"] for item in case["candidates"] if item["id"] != target]
            guide = request.split("\nGuide: ", 1)[1].split("\n案例：", 1)[0]
            optimized = guide in {"PrioritizeExactEntity", "PreferExactEntity"}
            return json.dumps({"ranking": [target, *others] if optimized else [*others, target]})

        report = optimize(self.store, model, as_of=current, candidate_count=3, rounds=1, budget=4,
                          batch_size=2, publish=True)
        self.assertTrue(report["published"])
        self.assertEqual(report["test"]["shopping_research"]["selected"]["ndcg@1"], 1)
        self.assertEqual(report["test"]["shopping_research"]["baseline"]["ndcg@1"], 0)
        active = self.store.refresh([evidence("new", 551, app="京东")], as_of=time_at(552))
        self.assertNotEqual(active["sessions"][0]["prompt_version"], "po4isr-v1")


    def test_pirf_transitions_are_grounded_and_idempotent(self):
        items = [
            evidence("cam-start", 0, concepts=["A6700"], summary="搜索 A6700 参数"),
            evidence("cam-more", 1, concepts=["A6700"], summary="查看 A6700 价格"),
            evidence("trip-start", 2, concepts=["黄山"], summary="查询黄山车票"),
            evidence("cam-back", 3, concepts=["A6700"], summary="比较 A6700 报价"),
            evidence("idle", 4, subject="他人", summary="无关通知"),
            evidence("cam-end", 5, concepts=["A6700"], summary="已取消 A6700 订单", action_kind="complete"),
        ]
        for count, action in enumerate(("CREATE", "UPDATE", "CREATE", "RESUME", "IDLE", "DELETE"), 1):
            snapshot = self.store.refresh(items[:count], as_of=time_at(count))
            self.assertEqual(snapshot["recent_transitions"][0]["action"], action)
            if count == 3:
                self.assertEqual([t["status"] for t in snapshot["intent_threads"]], ["active", "suspended"])
            if count == 4:
                self.assertIn("A6700", snapshot["intent_threads"][0]["entities"])
        self.assertIsNone(snapshot["active_intent_id"])
        self.assertEqual(snapshot["deleted_intents"][0]["status"], "deleted")
        self.assertIn("A6700", snapshot["deleted_intents"][0]["entities"])
        repeat = self.store.refresh(items, as_of=time_at(6.1))
        self.assertEqual(repeat["recent_transitions"], snapshot["recent_transitions"])

    def test_historical_model_budget_and_read_only_anchor(self):
        records = [
            evidence("start", 0, concepts=["相机"], summary="搜索相机参数"),
            evidence("other", 1, concepts=["旅行"], summary="查看旅行计划"),
            evidence("next", 2, concepts=["相机"], summary="整理相机参数"),
        ]
        calls = []

        def pirf_model(prompt):
            packet = json.loads(prompt.split("\n", 1)[1])
            latest = packet["window"][-1]
            calls.append(latest["id"])
            return json.dumps({"action": "CREATE", "evidence_source_ids": [latest["id"]],
                               "description": "在手机上整理相机的主要参数", "confidence": .9})
        def short_model(prompt):
            packet = json.loads(prompt.rsplit("手机事件：", 1)[1])
            key = packet[-1]["id"]
            return json.dumps({
                "combinations": [{"source_ids": [key], "inferred_intent": "查看手机里的近期活动记录",
                                  "confidence": .8}],
                "dominant": {"source_ids": [key]},
            })
        result = self.store.refresh(records, as_of=time_at(60), pirf_infer=pirf_model, infer=short_model,
                                    allow_historical_model=True, pirf_model_budget=2)
        self.assertEqual(calls, ["other", "next"])
        self.assertEqual(result["intent_threads"], [])
        anchor = self.store.latest_event_at()
        replay = self.store.context(as_of=anchor, historical=True)
        self.assertTrue(replay["active_intent_id"])
        self.assertTrue(any(row["source"] == "model" for row in replay["recent_transitions"]))
        self.assertTrue(all(12 <= len(row["description"]) <= 30 for row in replay["intent_threads"]))
        self.assertIn("model", {item["mode"] for item in self.store.recent_sessions(as_of=anchor)})
        self.assertEqual(self.store.context(as_of=time_at(60))["intent_threads"], [])

    def test_invalid_pirf_model_falls_back_and_unmatched_reflection_is_rejected(self):
        first = evidence("start", 0, concepts=["键盘"], summary="搜索键盘")
        context = self.store.refresh([first], as_of=time_at(1),
                                     pirf_infer=lambda _: "broken JSON")
        self.assertEqual(context["recent_transitions"][0]["source"], "rule")
        self.assertEqual(context["recent_transitions"][0]["action"], "CREATE")
        current = context["active_intent_id"]
        second = evidence("next", 1, concepts=["键盘"], summary="比较键盘")
        context = self.store.refresh([second], as_of=time_at(2), pirf_infer=lambda _: json.dumps({
            "action": "RESUME", "intent_id": "nonexistent", "evidence_source_ids": ["next"],
        }))
        self.assertEqual(context["active_intent_id"], current)
        self.assertEqual(context["recent_transitions"][0]["action"], "UPDATE")
        third = evidence("after", 2, concepts=["键盘"], summary="输入键盘型号")
        context = self.store.refresh([third], as_of=time_at(3), pirf_infer=lambda _: json.dumps({
            "action": "UPDATE", "intent_id": current, "evidence_source_ids": ["after"],
            "description": "选键盘", "entities": ["键盘", "无法核实"], "confidence": .9,
            "constraints": {"price": "10000"}, "delete_intent_ids": [current],
        }, ensure_ascii=False))
        self.assertEqual(context["recent_transitions"][0]["source"], "model")
        self.assertEqual(context["intent_threads"][0]["entities"], ["键盘"])
        self.assertEqual(context["intent_threads"][0]["constraints"], {})
        self.assertEqual(context["deleted_intents"], [])


if __name__ == "__main__":
    unittest.main()
