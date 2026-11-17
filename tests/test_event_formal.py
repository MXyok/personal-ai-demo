"""正式事件聚合：身份、状态机、待定回看、复核、接续、导出、恢复和故障注入。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tests.event_helpers import ScriptedJudge, make_deterministic_data, make_settings
from tools.event_engine import (
    ConflictError,
    EventEngine,
    ModelFailure,
    ReviewRequired,
)
from tools.event_export import EventExporter
from tools.event_ingest import PreflightError, load_manifest
from tools.event_store import EventStore, Lease, LeaseBusy
from tools.event_verify import verify_run


def rows(store: EventStore, sql: str, params=()):
    return [dict(row) for row in store.query(sql, params)]


class FormalEventBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def data(self, count: int, **kwargs):
        frames = kwargs.pop("frames", None)
        if frames is None:
            frames = [{"name": f"shot_{i}.jpg",
                       "capture_time": f"2026-11-10T09:00:{i:02d}+08:00",
                       "description": f"页面{i}"} for i in range(1, count + 1)]
        manifest = make_deterministic_data(self.root, frames, **kwargs)
        settings = make_settings(self.root)
        batch = load_manifest(settings, manifest)
        return settings, batch

    def engine_and_ingest(self, count: int, judge: ScriptedJudge | None = None, **kwargs):
        settings, batch = self.data(count, **kwargs)
        judge = judge or ScriptedJudge()
        engine = EventEngine(settings, judge=judge)
        result = engine.ingest(batch, stream_id="phone-01", device_id="phone-01")
        return settings, engine, judge, result


class IngestTests(FormalEventBase):
    def test_identity_same_second_order_duplicate_content_and_missing_fields(self):
        frames = [
            {"name": "base_10.jpg", "capture_time": "2026-11-10T09:00:00+08:00",
             "color": (10, 20, 30), "description": "第十"},
            {"name": "base.jpg", "capture_time": "2026-11-10T09:00:00+08:00",
             "color": (40, 50, 60), "description": "原名"},
            {"name": "base_2.jpg", "capture_time": "2026-11-10T09:00:00+08:00",
             "color": (70, 80, 90), "description": "第二"},
            {"name": "base_1.jpg", "capture_time": "2026-11-10T09:00:00+08:00",
             "color": (100, 110, 120), "description": "第一"},
            {"name": "dup.jpg", "capture_time": "2026-11-10T09:00:01+08:00",
             "color": (40, 50, 60), "description": "重复内容"},
        ]
        settings, batch = self.data(0, frames=frames, missing_ocr={1},
                                    missing_description={2})
        self.assertTrue(batch.warnings)
        judge = ScriptedJudge()
        engine = EventEngine(settings, judge=judge)
        result = engine.ingest(batch, stream_id="phone-01", device_id="phone-01")
        self.assertTrue(result.created_run)
        store = EventStore(settings)
        ordered = rows(store, "SELECT f.source_key FROM run_frames rf JOIN frames f"
                       " ON f.frame_id = rf.frame_id WHERE rf.run_id = ? ORDER BY rf.seq",
                       (result.run_id,))
        self.assertEqual([r["source_key"] for r in ordered],
                         ["src-2", "src-4", "src-3", "src-1", "src-5"])
        self.assertEqual(len(rows(store, "SELECT * FROM frames WHERE stream_id='phone-01'")), 5)
        self.assertEqual(len(rows(store, "SELECT * FROM blobs")), 4,
                         "相同内容只保留一份证据字节")
        missing = rows(store, "SELECT frame_id, input_metadata_json FROM run_frames"
                              " WHERE run_id = ? ORDER BY seq", (result.run_id,))
        metadata = [json.loads(r["input_metadata_json"]) for r in missing]
        all_missing = [m["missing_fields"] for m in metadata]
        self.assertTrue(any("ocr" in m for m in all_missing))
        self.assertTrue(any("description" in m for m in all_missing))
        # 重复导入同一清单：身份和帧数不变，不重复消费。
        again = engine.ingest(batch, stream_id="phone-01", device_id="phone-01")
        self.assertEqual(again.run_id, result.run_id)
        self.assertEqual(again.added_frames, 0)
        self.assertEqual(len(rows(store, "SELECT * FROM run_frames WHERE run_id = ?",
                                  (result.run_id,))), 5)

    def test_directory_adapter_uses_filename_time_and_text_roots(self):
        input_dir = self.root / "in"
        input_dir.mkdir()
        for name in ("20261110_090001.jpg", "20261110_090002.jpg"):
            Image.new("RGB", (40, 60), (10, 20, 30)).save(input_dir / name)
        (self.root / "ocr").mkdir(exist_ok=True)
        (self.root / "desc").mkdir(exist_ok=True)
        (self.root / "ocr/20261110_090001.md").write_text(
            "## Complete OCR Text\n\n文字\n\n## Text Blocks\n", encoding="utf-8")
        (self.root / "desc/20261110_090001.md").write_text("目录描述", encoding="utf-8")
        settings = make_settings(self.root)
        from tools.event_ingest import load_directory
        batch = load_directory(settings, input_dir)
        self.assertEqual(len(batch.rows), 2)
        self.assertEqual(batch.rows[0].capture_source, "filename_default_timezone")
        self.assertIsNotNone(batch.rows[0].ocr_text)
        self.assertIn("description", batch.rows[1].missing_fields)

    def test_corrupt_image_aborts_preflight_without_advancing(self):
        manifest = make_deterministic_data(self.root, [
            {"name": "ok.jpg", "capture_time": "2026-11-10T09:00:01+08:00"},
        ])
        broken = self.root / "in/broken.jpg"
        broken.write_bytes(b"not-an-image")
        line = {"source_key": "broken", "capture_time": "2026-11-10T09:00:02+08:00",
                "image": str(broken), "ocr": "", "description": ""}
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        settings = make_settings(self.root)
        with self.assertRaises(PreflightError):
            load_manifest(settings, manifest)
        self.assertFalse(settings.path("events.store").exists())


class StateMachineTests(FormalEventBase):
    def test_same_defer_backfill_finalize_and_export(self):
        frames = [{"name": f"f{i}.jpg", "description": f"页面{i}",
                   "capture_time": f"2026-11-10T09:00:{i:02d}+08:00"}
                  for i in range(1, 7)]
        settings, engine, judge, ingested = self.engine_and_ingest(
            0, frames=frames, judge=ScriptedJudge())
        judge.actions = {2: "same", 3: "defer", 4: "defer", 5: "new", 6: "same"}

        def start3(context):
            return context["pending"]["trajectory"][0]["frame_id"]

        judge.starts = {5: start3}
        outcome = engine.run("phone-01")
        self.assertEqual(outcome.observed_seq, 6)
        self.assertEqual(outcome.stable_seq, 6)
        self.assertEqual(outcome.pending_frames, 0)
        self.assertEqual(outcome.events_total, 2)
        self.assertTrue(outcome.export_revision.startswith("export-"))
        store = EventStore(settings)
        events = rows(store, "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq",
                      (outcome.run_id,))
        self.assertEqual([(e["start_seq"], e["end_seq"], e["status"]) for e in events],
                         [(1, 2, "closed"), (3, None, "open")])
        assignments = rows(store, "SELECT status, event_id FROM frame_assignments"
                                 " WHERE run_id = ? ORDER BY frame_id", (outcome.run_id,))
        self.assertEqual([a["status"] for a in assignments], ["confirmed"] * 6)
        e2_facts = rows(store, "SELECT * FROM facts WHERE run_id = ? AND event_id = ?",
                        (outcome.run_id, events[1]["event_id"]))
        self.assertGreaterEqual(len(e2_facts), 2)
        for fact in e2_facts:
            evidence = rows(store, "SELECT * FROM fact_evidence WHERE run_id = ? AND fact_id = ?",
                            (outcome.run_id, fact["fact_id"]))
            self.assertTrue(evidence)
        final = engine.finalize("phone-01", outcome.run_id)
        self.assertEqual(final.status, "ended")
        self.assertEqual(final.events_closed, 2)
        report = verify_run(settings, "phone-01", final.run_id, expect_final=True)
        self.assertTrue(report.ok, report["errors"])
        run_dir = settings.path("events.export_root") / "phone-01" / final.run_id
        current = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
        self.assertEqual(current["state_version"], final.state_version)
        snapshot = run_dir / current["snapshot"]
        self.assertTrue((snapshot / "manifest.json").is_file())
        self.assertEqual(len(list((snapshot / "events").iterdir())), 2)
        for event_dir in (snapshot / "events").iterdir():
            self.assertTrue((event_dir / "event.json").is_file())
            self.assertTrue((event_dir / "summary.md").is_file())
            self.assertTrue((event_dir / "frames.jsonl").is_file())
            self.assertTrue(any((event_dir / "images").iterdir()))
            summary = json.loads((event_dir / "event.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["summary_state"], "ready")
        # 第二次 finalize 幂等。
        again = engine.finalize("phone-01", final.run_id)
        self.assertEqual(again.events_total, 2)
        self.assertEqual(again.status, "ended")

    def test_correction_keeps_old_fact_evidence_and_replacement_chain(self):
        settings, engine, judge, ingested = self.engine_and_ingest(3)
        original_fact_id = {"value": ""}

        def correct(context, action):
            target = context["current_event"]["facts"][0]["fact_id"]
            original_fact_id["value"] = target
            return [{
                "op": "correct", "scope": "current", "target_fact_id": target,
                "fact": {"subject": "机主", "action": "阅读", "object": "文章标题已确认",
                         "result": "正文显示"},
                "evidence_frame_ids": [context["current"]["frame_id"]],
            }]

        judge.actions = {2: "same", 3: "same"}
        judge.facts = {2: correct}
        outcome = engine.run("phone-01")
        store = EventStore(settings)
        facts = rows(store, "SELECT * FROM facts WHERE run_id = ? ORDER BY created_at, fact_id",
                     (outcome.run_id,))
        corrected = [f for f in facts if f["status"] == "corrected"]
        replacement = [f for f in facts if f["supersedes_fact_id"]]
        self.assertEqual(corrected[0]["fact_id"], original_fact_id["value"])
        self.assertEqual(replacement[0]["supersedes_fact_id"], original_fact_id["value"])
        for fact in facts:
            self.assertTrue(rows(store, "SELECT * FROM fact_evidence WHERE run_id = ? AND fact_id = ?",
                                 (outcome.run_id, fact["fact_id"])))
        report = verify_run(settings, "phone-01", outcome.run_id)
        self.assertTrue(report.ok, report["errors"])

    def test_new_event_without_model_fact_gets_synthesized_evidence(self):
        settings, engine, judge, ingested = self.engine_and_ingest(3)
        judge.actions = {2: "new", 3: "same"}
        judge.facts = {2: lambda context, action: [], 3: lambda context, action: []}
        outcome = engine.run("phone-01")
        store = EventStore(settings)
        events = rows(store, "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq",
                      (outcome.run_id,))
        facts = rows(store, "SELECT * FROM facts WHERE run_id = ? AND event_id = ?",
                     (outcome.run_id, events[1]["event_id"]))
        self.assertEqual(len(facts), 1)
        evidence = rows(store, "SELECT * FROM fact_evidence WHERE run_id = ? AND fact_id = ?",
                        (outcome.run_id, facts[0]["fact_id"]))
        self.assertEqual(len(evidence), 1)
        payload = json.loads(facts[0]["fact_json"])
        self.assertEqual(payload["subject"], "机主")
        self.assertTrue(payload["object"])
        decision = rows(store, "SELECT * FROM decisions WHERE run_id = ? AND kind = 'pair'"
                              " AND cursor_seq = 2", (outcome.run_id,))[0]
        normalized = json.loads(decision["normalized_response_json"])
        self.assertTrue(normalized["fact_changes"][0].get("_synthesized_fact"))

    def test_history_continuation_and_unknown_reference_repair(self):
        settings, engine, judge, ingested = self.engine_and_ingest(4)
        judge.actions = {2: "new", 3: "new", 4: "new"}

        def first_history(context):
            return context["history_candidates"][0]["event_id"]

        judge.continues = {3: "e000001"}
        outcome = engine.run("phone-01")
        store = EventStore(settings)
        events = rows(store, "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq",
                      (outcome.run_id,))
        self.assertEqual(events[2]["continues_from"], "e000001")
        self.assertEqual(events[2]["start_seq"], 3)


class StreamLifecycleTests(FormalEventBase):
    def test_two_streams_independent_and_cross_midnight_continuity(self):
        # 两台设备时间重叠：独立流、独立事件，不互相接续。
        frames_a = [{"name": f"a{i}.jpg", "capture_time": f"2026-11-10T23:59:5{i}+08:00",
                     "description": f"设备A页面{i}"} for i in range(1, 3)]
        settings, batch_a = self.data(0, frames=frames_a)
        judge_a = ScriptedJudge()
        engine_a = EventEngine(settings, judge=judge_a)
        ing_a = engine_a.ingest(batch_a, stream_id="phone-A", device_id="phone-A")
        out_a = engine_a.run("phone-A")
        frames_b = [{"name": f"b{i}.jpg", "capture_time": f"2026-11-10T23:59:5{i}+08:00",
                     "description": f"设备B页面{i}"} for i in range(1, 3)]
        manifest_b = make_deterministic_data(self.root / "b", frames_b)
        batch_b = load_manifest(settings, manifest_b)
        engine_b = EventEngine(settings, judge=ScriptedJudge())
        ing_b = engine_b.ingest(batch_b, stream_id="phone-B", device_id="phone-B")
        out_b = engine_b.run("phone-B")
        self.assertNotEqual(ing_a.run_id, ing_b.run_id)
        store = EventStore(settings)
        self.assertEqual(rows(store, "SELECT * FROM streams"), [
            dict(row) for row in store.query("SELECT * FROM streams ORDER BY stream_id")
        ])
        self.assertEqual(len(rows(store, "SELECT * FROM events WHERE run_id=?", (out_a.run_id,))), 1)
        self.assertEqual(len(rows(store, "SELECT * FROM events WHERE run_id=?", (out_b.run_id,))), 1)
        # 同一流跨零点：不因日期变化切分。
        frames_c = [{"name": "m1.jpg", "capture_time": "2026-11-10T23:59:59+08:00",
                     "description": "同一任务"},
                    {"name": "m2.jpg", "capture_time": "2026-11-11T00:00:01+08:00",
                     "description": "同一任务"}]
        manifest_c = make_deterministic_data(self.root / "c", frames_c)
        batch_c = load_manifest(settings, manifest_c)
        engine_c = EventEngine(settings, judge=ScriptedJudge())
        ing_c = engine_c.ingest(batch_c, stream_id="phone-C", device_id="phone-C")
        out_c = engine_c.run("phone-C")
        events_c = rows(store, "SELECT * FROM events WHERE run_id=?", (out_c.run_id,))
        self.assertEqual(len(events_c), 1)
        self.assertEqual(events_c[0]["start_seq"], 1)
        self.assertEqual(out_c.observed_seq, 2)

    def test_append_batch_inherits_open_event(self):
        settings, engine, judge, first = self.engine_and_ingest(2)
        out1 = engine.run("phone-01")
        self.assertEqual(out1.events_total, 1)
        # 第二批时间晚于已处理位置，续用活动版本和开放事件。
        manifest2 = make_deterministic_data(self.root / "second_batch", [
            {"name": f"n{i}.jpg", "source_key": f"new-{i}",
             "capture_time": f"2026-11-10T09:00:0{i}+08:00", "description": f"后续{i}"}
            for i in range(3, 5)
        ])
        batch2 = load_manifest(settings, manifest2)
        second = engine.ingest(batch2, stream_id="phone-01", device_id="phone-01")
        self.assertFalse(second.created_run)
        self.assertEqual(second.run_id, first.run_id)
        out2 = engine.run("phone-01", run_id=second.run_id)
        events = rows(EventStore(settings), "SELECT * FROM events WHERE run_id=? ORDER BY start_seq",
                      (second.run_id,))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["start_seq"], 1)
        self.assertEqual(out2.observed_seq, 4)

    def test_prefix_fact_ids_align_with_new_event_ids(self):
        settings, engine, judge, ingested = self.engine_and_ingest(6)
        judge.actions = {2: "same", 3: "same", 4: "new", 5: "same", 6: "new"}
        first = engine.run("phone-01")
        store = EventStore(settings)
        events = rows(store, "SELECT * FROM events WHERE run_id=? ORDER BY start_seq",
                      (first.run_id,))
        self.assertEqual([e["start_seq"] for e in events], [1, 4, 6])
        new_run = engine.rebuild("phone-01", reason="fact_id_prefix",
                                 recovery_start_seq=6)
        out = engine.run("phone-01", run_id=new_run)
        facts = rows(store, "SELECT fact_id,event_id FROM facts WHERE run_id=?",
                     (out.run_id,))
        self.assertTrue(facts)
        for fact in facts:
            self.assertTrue(fact["fact_id"].startswith("f" + fact["event_id"][-6:]),
                            fact)
        report = verify_run(settings, "phone-01", out.run_id, expect_final=False)
        self.assertTrue(report.ok, report["errors"])


    def test_rebuild_can_reuse_confirmed_prefix(self):
        settings, engine, judge, ingested = self.engine_and_ingest(4)
        judge.actions = {2: "new", 3: "same", 4: "same"}
        first = engine.run("phone-01")
        store = EventStore(settings)
        events = rows(store, "SELECT * FROM events WHERE run_id=? ORDER BY start_seq",
                      (first.run_id,))
        self.assertEqual(events[0]["status"], "closed")
        self.assertEqual(events[1]["start_seq"], 2)
        new_run = engine.rebuild("phone-01", reason="hotfix_prefix",
                                 recovery_start_seq=2)
        out = engine.run("phone-01", run_id=new_run)
        new_events = rows(store, "SELECT * FROM events WHERE run_id=? ORDER BY start_seq",
                          (out.run_id,))
        self.assertEqual(len(new_events), 2)
        self.assertEqual(new_events[0]["start_seq"], 1)
        self.assertEqual(new_events[0]["status"], "closed")
        self.assertEqual(new_events[1]["start_seq"], 2)
        self.assertEqual(out.observed_seq, 4)
        report = verify_run(settings, "phone-01", out.run_id, expect_final=False)
        self.assertTrue(report.ok, report["errors"])


    def test_input_modification_creates_new_version_and_keeps_old(self):
        settings, engine, judge, first = self.engine_and_ingest(3)
        out1 = engine.run("phone-01")
        # 修改既有采集的单帧描述，重新导入。
        desc_dir = self.root / "desc"
        target = desc_dir / "shot_2.md"
        target.write_text("修改后的页面2描述", encoding="utf-8")
        manifest = self.root / "manifest.jsonl"
        batch = load_manifest(settings, manifest)
        second = engine.ingest(batch, stream_id="phone-01", device_id="phone-01")
        self.assertTrue(second.created_run)
        self.assertEqual(second.parent_run_id, first.run_id)
        self.assertEqual(second.rebuild_reason, "input_modified")
        store = EventStore(settings)
        self.assertTrue(rows(store, "SELECT * FROM events WHERE run_id=?", (out1.run_id,)))
        new_run = store.get_run(second.run_id)
        self.assertEqual(new_run["status"], "active")
        out2 = engine.run("phone-01", run_id=second.run_id)
        self.assertEqual(out2.observed_seq, 3)
        report = verify_run(settings, "phone-01", out2.run_id)
        self.assertTrue(report.ok, report["errors"])


class PendingReviewTests(FormalEventBase):
    def test_ten_changed_pending_trigger_lookback_pause_stale_review_and_resolution(self):
        frames = []
        for i in range(1, 13):
            color = (20, 20, 20) if i in (5, 6) else (i * 15, i * 17 % 255, i * 19 % 255)
            frames.append({"name": f"p{i}.jpg", "color": color,
                           "capture_time": f"2026-11-10T09:00:{i:02d}+08:00",
                           "description": f"待定{i}"})
        settings, engine, judge, ingested = self.engine_and_ingest(0, frames=frames,
                                                                   judge=ScriptedJudge())
        judge.actions = {i: "defer" for i in range(2, 13)}
        judge.lookback_action = "defer"
        with self.assertRaises(ReviewRequired) as ctx:
            engine.run("phone-01")
        store = EventStore(settings)
        run = store.active_run("phone-01")
        stream = store.get_stream("phone-01")
        self.assertEqual(stream["status"], "paused")
        self.assertEqual(stream["pause_reason"], "review")
        review = rows(store, "SELECT * FROM review_items WHERE run_id = ?", (run["run_id"],))[0]
        self.assertEqual(review["status"], "open")
        checkpoint = store.checkpoint(run["run_id"])
        self.assertEqual(checkpoint["observed_seq"], 12)
        self.assertEqual(checkpoint["stable_seq"], 1)
        pending = rows(store, "SELECT * FROM pending_intervals WHERE run_id = ?",
                       (run["run_id"],))[0]
        self.assertEqual(pending["status"], "review")
        self.assertEqual(pending["changed_count"], 10, "完全重复帧不增加变化计数")
        self.assertEqual(judge.lookback_calls, 1)
        with self.assertRaises(ReviewRequired):
            engine.run("phone-01")
        review_file = self.root / "review.json"
        with self.assertRaises(ConflictError):
            review_file.write_text(json.dumps({
                "review_id": review["review_id"],
                "state_version": checkpoint["state_version"] - 1,
                "action": "new",
                "new_event_start_frame_id": "frame-does-not-matter",
                "reason": "过期版本",
            }, ensure_ascii=False), encoding="utf-8")
            engine.resolve_review("phone-01", review_file, continue_processing=False)
        observations = json.loads(pending["observations_json"])
        start_frame = observations[0]["frame_id"]
        review_file.write_text(json.dumps({
            "review_id": review["review_id"],
            "state_version": checkpoint["state_version"],
            "action": "new",
            "new_event_start_frame_id": start_frame,
            "reason": "人工确认待定导航帧属于新任务",
            "operator": "tester",
        }, ensure_ascii=False), encoding="utf-8")
        resolved = engine.resolve_review("phone-01", review_file, continue_processing=False)
        self.assertEqual(resolved["action"], "new")
        stream = store.get_stream("phone-01")
        self.assertEqual(stream["status"], "active")
        pending_after = rows(store, "SELECT * FROM pending_intervals WHERE run_id = ?",
                             (run["run_id"],))[0]
        self.assertEqual(pending_after["status"], "resolved")
        events = rows(store, "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq",
                      (run["run_id"],))
        self.assertEqual(events[-1]["start_seq"], 2)
        final = engine.finalize("phone-01", run["run_id"])
        self.assertEqual(final.status, "ended")
        report = verify_run(settings, "phone-01", final.run_id, expect_final=True)
        self.assertTrue(report.ok, report["errors"])


class ExportAndRecoveryTests(FormalEventBase):
    def test_export_copy_fallback_and_retry(self):
        settings, engine, judge, ingested = self.engine_and_ingest(3)
        outcome = engine.run("phone-01")
        original_link = os.link

        def deny_link(*args, **kwargs):
            raise OSError("hardlink denied")

        os.link = deny_link
        try:
            result = EventExporter(EventStore(settings)).export("phone-01", outcome.run_id)
        finally:
            os.link = original_link
        snapshot = Path(result["snapshot"])
        self.assertTrue(snapshot.is_dir())
        # 已取消全局事件索引：快照内与运行目录根部都不再生成 events.jsonl。
        self.assertFalse((snapshot / "events.jsonl").exists())
        self.assertFalse((snapshot.parent.parent / "events.jsonl").exists())
        manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("events.jsonl", [item["path"] for item in manifest["files"]])
        self.assertTrue((snapshot / "events").is_dir())
        report = verify_run(settings, "phone-01", outcome.run_id)
        self.assertTrue(report.ok, report["errors"])
        # 再次导出同一状态：复用已有快照，不重复导出。
        again = EventExporter(EventStore(settings)).export("phone-01", outcome.run_id)
        self.assertTrue(again["reused"])
        self.assertEqual(again["export_revision"], result["export_revision"])

    def test_export_failure_can_be_retried_independently(self):
        settings, engine, judge, ingested = self.engine_and_ingest(3)
        hooks = {"after_snapshot_before_db_ready": lambda **kwargs: (_ for _ in ()).throw(OSError("模拟发布失败"))}
        with self.assertRaises(OSError):
            EventExporter(EventStore(settings), hooks=hooks).export("phone-01", ingested.run_id)
        store = EventStore(settings)
        job = rows(store, "SELECT * FROM export_jobs WHERE run_id = ?", (ingested.run_id,))[0]
        self.assertEqual(job["status"], "failed")
        result = EventExporter(store).export("phone-01", ingested.run_id)
        self.assertTrue(Path(result["snapshot"]).is_dir())
        report = verify_run(settings, "phone-01", ingested.run_id)
        self.assertTrue(report.ok, report["errors"])

    def test_lease_excludes_second_consumer_and_stale_commit_is_rejected(self):
        settings, engine, judge, ingested = self.engine_and_ingest(4)
        store = EventStore(settings)
        lease = Lease(store, ingested.run_id).acquire()
        try:
            with self.assertRaises(LeaseBusy):
                Lease(store, ingested.run_id).acquire()
        finally:
            lease.stop()

        def steal(**kwargs):
            with store.transaction() as conn:
                conn.execute(
                    "UPDATE checkpoints SET lease_owner = 'intruder', lease_epoch = lease_epoch + 1"
                    " WHERE run_id = ?", (ingested.run_id,)
                )

        engine.hooks = {"before_commit": steal}
        with self.assertRaises(ConflictError):
            engine.run("phone-01")
        rows_after = rows(store, "SELECT * FROM events WHERE run_id = ?", (ingested.run_id,))
        self.assertEqual(rows_after, [], "竞争失败不能提交事件")

    def test_interruption_before_commit_resumes_same_position(self):
        settings, engine, judge, ingested = self.engine_and_ingest(4)

        def interrupt(**kwargs):
            raise RuntimeError("模拟进程中断")

        engine.hooks = {"after_model": interrupt}
        with self.assertRaises(RuntimeError):
            engine.run("phone-01")
        store = EventStore(settings)
        checkpoint = store.checkpoint(ingested.run_id)
        self.assertEqual(checkpoint["observed_seq"], 0)
        engine.hooks = {}
        outcome = engine.run("phone-01")
        self.assertEqual(outcome.observed_seq, 4)
        self.assertEqual(judge.seen, [2, 3, 4])

    def test_late_insert_creates_new_version_and_preserves_old(self):
        frames = [{"name": f"l{i}.jpg", "capture_time": f"2026-11-10T09:00:0{i}+08:00",
                   "description": f"页面{i}"} for i in range(1, 5)]
        settings, engine, judge, ingested = self.engine_and_ingest(0, frames=frames)
        judge.actions = {2: "same", 3: "new", 4: "same"}
        first = engine.run("phone-01")
        store = EventStore(settings)
        old_events = rows(store, "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq",
                          (first.run_id,))
        late = make_deterministic_data(self.root, [
            {"name": "late.jpg", "source_key": "late-1",
             "capture_time": "2026-11-10T09:00:01.500000+08:00",
             "description": "迟到页面"},
        ])
        batch = load_manifest(settings, late)
        second = engine.ingest(batch, stream_id="phone-01", device_id="phone-01")
        self.assertTrue(second.created_run)
        self.assertNotEqual(second.run_id, first.run_id)
        self.assertEqual(second.parent_run_id, first.run_id)
        self.assertIn("late", second.rebuild_reason)
        new_run = store.get_run(second.run_id)
        self.assertEqual(new_run["status"], "active")
        self.assertEqual(rows(store, "SELECT * FROM events WHERE run_id = ?",
                              (first.run_id,)), old_events)
        outcome = engine.run("phone-01", run_id=second.run_id)
        self.assertEqual(outcome.observed_seq, 5)
        self.assertEqual(outcome.stable_seq, 5)
        report = verify_run(settings, "phone-01", outcome.run_id)
        self.assertTrue(report.ok, report["errors"])


class VerifyInjectionTests(FormalEventBase):
    def test_verify_detects_coverage_and_interval_corruption(self):
        settings, engine, judge, ingested = self.engine_and_ingest(3)
        outcome = engine.run("phone-01")
        store = EventStore(settings)
        frame = rows(store, "SELECT frame_id FROM run_frames WHERE run_id=? AND seq=2",
                     (outcome.run_id,))[0]["frame_id"]
        with store.transaction() as conn:
            conn.execute("DELETE FROM frame_assignments WHERE run_id=? AND frame_id=?",
                         (outcome.run_id, frame))
        report = verify_run(settings, "phone-01", outcome.run_id)
        self.assertFalse(report.ok)
        codes = {error["code"] for error in report["errors"]}
        self.assertIn("frame_unassigned", codes)
        self.assertIn("stable_seq_mismatch", codes)
        # 重新跑一个干净版本，注入事件区间错误。
        settings2 = make_settings(self.root / "interval")
        manifest2 = make_deterministic_data(self.root / "interval", [
            {"name": f"z{i}.jpg", "capture_time": f"2026-11-10T11:00:0{i}+08:00",
             "description": f"页面{i}"} for i in range(1, 4)
        ])
        batch2 = load_manifest(settings2, manifest2)
        engine2 = EventEngine(settings2, judge=ScriptedJudge())
        ingested2 = engine2.ingest(batch2, stream_id="phone-02", device_id="phone-02")
        outcome2 = engine2.run("phone-02")
        store2 = EventStore(settings2)
        with store2.transaction() as conn:
            conn.execute("UPDATE events SET status = 'closed', end_seq = 99 WHERE run_id = ?",
                         (outcome2.run_id,))
        report2 = verify_run(settings2, "phone-02", outcome2.run_id)
        self.assertFalse(report2.ok)
        codes2 = {error["code"] for error in report2["errors"]}
        self.assertIn("event_end", codes2)

    def test_verify_detects_missing_fact_evidence(self):
        settings, engine, judge, ingested = self.engine_and_ingest(2)
        outcome = engine.run("phone-01")
        store = EventStore(settings)
        with store.transaction() as conn:
            conn.execute("DELETE FROM fact_evidence WHERE run_id = ?", (outcome.run_id,))
        report = verify_run(settings, "phone-01", outcome.run_id)
        self.assertFalse(report.ok)
        self.assertTrue(any(error["code"] == "fact_without_evidence" for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
