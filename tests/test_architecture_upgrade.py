import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from proactive.tool_runner import calendar_export, structured_draft
from short_term.semantic import SemanticSimilarity
from short_term.sessionizer import Event, action_trajectory, sessionize
from tests.test_short_term import evidence, time_at
from user_profile.lupe_evolver import evolve_block, merge_topics, interactions
from user_profile.predictor_eval import target_metadata
from user_profile.topic_filter import clean_topics
from user_profile.routine_memory import RoutineMemory, match_routines, mine_routines
from tests.test_profile_evolution import event


class ArchitectureTests(unittest.TestCase):
    def test_semantic_sessions_and_fallback(self):
        class Encoder:
            def identity_id(self):
                return "fake-model"

            def encode_documents(self, labels):
                return [[1, 0] for _ in labels]

        events = [Event.from_evidence(evidence("a", 0, app="App A", summary="路线攻略")),
                  Event.from_evidence(evidence("b", 1, app="App B", summary="预订住宿"))]
        as_of = time_at(2).timestamp()
        with tempfile.TemporaryDirectory() as folder:
            semantic = SemanticSimilarity(Encoder(), Path(folder) / "cache.sqlite3")
            self.assertEqual(len(sessionize(events, as_of=as_of, semantic=semantic)), 1)
            self.assertTrue(semantic.path.is_file())
            self.assertEqual(len(sessionize(events, as_of=as_of, semantic=lambda *_: 0)), 2)
        self.assertEqual(action_trajectory(events)[1]["from_app"], ["App A"])

    def test_open_topic_merge(self):
        rows = [event(0, concepts=[], entities=["ABC", "未验证实体"], open_topics=["分布式追踪"]),
                event(1, concepts=[], open_topics=["链路监控"])]
        block = interactions(rows)
        self.assertEqual(block[0]["labels"], ["分布式追踪"])
        merged = merge_topics(block, [], lambda *_: 0.98, 0.86)
        self.assertEqual(merged[0]["labels"], merged[1]["labels"])

    def test_routine_promotion_context_guard_and_override(self):
        start = datetime(2026, 11, 2, 9, tzinfo=timezone.utc)
        rows = []
        for day in range(3):
            for index, app in enumerate(("A", "B")):
                stamp = (start + timedelta(days=day, minutes=index)).isoformat()
                rows.append(dict(id=f"{day}-{index}", end=stamp, app=app, action_kind="open",
                                 subject="机主", status="closed", owner_frame_ids=[f"f-{day}-{index}"]))
        self.assertEqual({x["status"] for x in mine_routines(rows[:2], start + timedelta(hours=1))}, {"candidate"})
        end = start + timedelta(days=2, minutes=2)
        with tempfile.TemporaryDirectory() as folder:
            store = RoutineMemory(Path(folder) / "profile.sqlite3")
            store.refresh(rows, end)
            patterns = [row for row in store.list() if row["routine_type"] == "app_transition"]
            self.assertEqual(patterns[0]["status"], "active")
            self.assertFalse(match_routines({"app": "wrong"}, {"locked": False}, end, patterns))
            self.assertFalse(match_routines({"app": "A"}, {"locked": True}, end, patterns))
            self.assertTrue(match_routines({"app": "A"}, {"locked": False}, end, patterns))
            store.override(patterns[0]["routine_id"], "disable")
            self.assertEqual(next(row for row in store.list() if row["routine_id"] == patterns[0]["routine_id"])
                             ["status"], "disabled")

    def test_structured_citations_and_calendar(self):
        source = "评审 2026-12-04 14:00 [截图 1]"
        fields = {"title": "评审", "start": "2026-12-04T14:00:00+08:00"}
        self.assertIn("DTSTART:20261204T060000Z", calendar_export(fields, source))
        self.assertIsNone(calendar_export({**fields, "title": "无依据"}, source))
        for kind in ("research", "compare", "calendar", "notes"):
            draft = {"kind": kind, "sections": [source], "evidence": [{"event_id": "e", "frame_id": "f"}]}
            result = structured_draft(draft, lambda _: '{"markdown":"# 评审\\n时间见记录 [截图 1]"}')
            self.assertIn("markdown", result)
            self.assertEqual(structured_draft(draft, lambda _: '{"markdown":"无依据 [截图 2]"}'), draft)


    def test_topic_noise_and_predictor_targets(self):
        noise = ["ＡＢＣ", "DEF", "gHi", "JKL", "MNO", "PQRS", "TUV", "WXYZ", "Gallery", "Right",
                 "同意", "不同意", "确认", "取消", "返回", "跳过", "下一步", "关闭", "分享",
                 "淘宝App商品详情页面", "搜索结果页面", "当前界面显示帐号", "这是一张社交媒体平台",
                 "截图显示购物", "xqrzpl"]
        self.assertEqual(clean_topics(noise), [])
        self.assertEqual(target_metadata({"labels": noise + ["图书馆", "GitHub"], "title": "Gallery",
                                          "description": "当前页面内容"}), {"labels": ["图书馆", "GitHub"]})
        rows = interactions([event(0, concepts=noise, open_topics=["Gallery"],
                                    entities=["Caterpillar"], entry_trace={"source": "search", "title": "器材选购"}),
                             event(1, concepts=[], session_intent="查询摄影教程")])
        self.assertEqual([item["labels"] for item in rows], [["器材选购"], ["摄影教程"]])

    def test_model_can_add_new_grounded_theme(self):
        import json

        block = interactions([event(0, concepts=["夜景摄影"]), event(1, concepts=["写实摄影"])])
        def infer(label, ids, dimension="active"):
            update = {"key": label, "label": label, "dimension": dimension, "op": "Add", "source_ids": ids}
            return lambda _: json.dumps({"updates": [update], "reason": "两次独立互动"}, ensure_ascii=False)

        ids = [row["id"] for row in block]
        rows, _, ops, _ = evolve_block([], block, infer=infer("城市摄影", ids))
        added = next(row for row in rows if row["label"] == "城市摄影")
        self.assertEqual(set(added["event_ids"]), set(ids))
        self.assertEqual(len(added["frame_ids"]), 2)
        self.assertTrue(any(op["key"] == added["key"] and op["op"] == "Add" for op in ops))
        for label, sources in (("Gallery", ids), ("城市摄影", ids + ["invented"]),
                               ("城市摄影", ids[:1] * 3)):
            rows, _, _, _ = evolve_block([], block, infer=infer(label, sources))
            self.assertNotIn(label, [row["label"] for row in rows])
        rows, _, _, _ = evolve_block([], block, infer=infer("城市摄影", ids),
                                     manual=[{"key": "城市摄影", "label": "城市摄影", "aliases": [], "action": "remove"}])
        self.assertNotIn("城市摄影", [row["label"] for row in rows])
        negative = interactions([event(0, concepts=["夜景摄影"], feedback="reject")])
        rows, _, _, _ = evolve_block([], negative, infer=infer("城市摄影", [negative[0]["id"]], "avoid"))
        self.assertEqual(next(row["dimension"] for row in rows if row["label"] == "城市摄影"), "avoid")

    def test_time_habit_aliases_and_false_trigger(self):
        from user_profile.routine_memory import evaluate_routines
        start = datetime(2026, 11, 2, 9, tzinfo=timezone.utc)
        rows = []
        for week in range(4):
            for day in range(3):
                stamp = (start + timedelta(days=7 * week + day)).isoformat()
                number = len(rows)
                rows.append(dict(id=f"habit-{number}", end=stamp, app=["Douyin", "抖音", "短视频平台"][day],
                                 apps=["抖音"] if day == 2 else [], action_kind="view", subject="机主",
                                 status="closed", owner_frame_ids=[f"f-{number}"]))
        end = start + timedelta(days=23)
        patterns = mine_routines(rows, end)
        self.assertEqual(len(patterns), 1)
        self.assertEqual(patterns[0]["routine_type"], "time_habit")
        self.assertEqual(patterns[0]["status"], "active")
        self.assertTrue(match_routines({"app": "Douyin", "action_kind": "open"}, {"locked": False}, end, patterns))
        for action, app, dnd in (("view", "抖音", False), ("open", "短视频平台", False), ("open", "抖音", True)):
            self.assertFalse(match_routines({"app": app, "action_kind": action},
                                           {"locked": False, "do_not_disturb": dnd}, end, patterns))
        self.assertFalse(match_routines({"app": "抖音", "action_kind": "open"}, {"locked": False}, end,
                                       patterns, history=rows))
        result = evaluate_routines(rows, end)
        self.assertGreater(result["correct"], 0)
        self.assertEqual(result["false_routine_rate"], 0)

    def test_disabled_legacy_runner_drains_only_on_manual_request(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from user_profile.jobs import ProfileJobRunner
        service = Mock()
        service.ensure_analysis.return_value = {"job_id": "j1"}
        store = Mock()
        store.recover_interrupted_jobs.return_value = 0
        store.claim_next_job.side_effect = [{"job_id": "j1"}, None]
        config = SimpleNamespace(enabled=True, auto_build=False, watcher_seconds=15)
        runner = ProfileJobRunner(service, store, config)
        runner.start()
        self.assertFalse(runner.status()["running"])
        self.assertIsNone(runner._watcher)
        store.claim_next_job.assert_not_called()
        import threading
        completed = threading.Event()
        service.run_job.side_effect = lambda *_: completed.set() or {}
        self.assertEqual(runner.submit_manual("scope")["job_id"], "j1")
        self.assertTrue(completed.wait(3))
        with runner._worker_lock:
            worker = runner._thread
        if worker is not None:
            worker.join(3)
        self.assertFalse(runner.status()["running"])
        service.ensure_initial_analysis.assert_not_called()
        service.check_source_changes.assert_not_called()

    def test_relative_calendar_requires_matching_cited_event_time(self):
        reference = datetime.fromisoformat("2026-12-01T09:00:00+08:00")
        fields = {"title": "项目评审", "start": "2026-12-02T15:00:00+08:00"}
        text = "项目评审明天下午3点"
        result = calendar_export(fields, text, reference)
        self.assertIn("DTSTART:20261202T070000Z", result)
        self.assertIn("时间由相对表达推算，请核对", result.replace("\r\n ", ""))
        self.assertIsNone(calendar_export(fields, text))
        self.assertIsNone(calendar_export({**fields, "start": "2026-12-03T15:00:00+08:00"}, text, reference))
        self.assertIsNone(calendar_export(fields, "项目评审明天下午", reference))
        friday = {"title": "项目评审", "start": "2026-12-04T20:00:00+08:00"}
        self.assertIn("DTSTART:20261204T120000Z", calendar_export(
            friday, "项目评审周五晚上8点 [截图 2]", evidence_times={2: reference}))
