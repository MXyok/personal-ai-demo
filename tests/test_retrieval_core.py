"""确定性测试：时间、最近一次、待定、增量、分页、会话/SSE/删除、引用、媒体、调度。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from retrieval.answer import AnswerBuilder, EvidenceContext
from retrieval.config import RetrievalConfig
from retrieval.index import RetrievalIndex
from retrieval.query import QueryEngine, interpret_time, parse_plan
from retrieval.source import SourceReader
from retrieval.store import RetrievalStore
from tests.retrieval_fixture import CST, FakeEmbedder, build_fixture, make_config, make_image


def dt(hour: int, minute: int = 0, second: int = 0) -> str:
    return datetime(2026, 11, 10, hour, minute, second, tzinfo=CST).isoformat(timespec="seconds")


def make_engine(cfg: RetrievalConfig, embedder=None):
    source = SourceReader(
        cfg.source_db,
        evidence_root=cfg.source_db.parent / "evidence",
        configured_device_id=cfg.default_device_id,
        configured_run_id=cfg.source_run_id,
    )
    index = RetrievalIndex(cfg, source, embedder=embedder or FakeEmbedder())
    return source, index, QueryEngine(cfg, source, index)


def simple_event(event_id: str, time: str, summary: str, *, action="查看", obj="微信聊天界面",
                 app="微信", last_seen=None, status="closed", pending=False):
    return {
        "event_id": event_id,
        "summary": summary,
        "app": app,
        "object": obj,
        "status": status,
        "last_seen": last_seen,
        "frames": [{"time": time, "desc": summary, "ocr": summary, "pending": pending}],
        "facts": [{
            "fact_id": f"{event_id}-f1", "subject": "机主", "action": action,
            "object": obj, "result": "", "evidence_index": 0,
        }],
    }


class RetrievalTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="retrieval-test-")
        self.root = Path(self._tmp.name)
        self.now = datetime(2026, 11, 10, 12, 0, tzinfo=CST)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------ 时间
    def test_time_interpretation(self) -> None:
        cfg = make_config(self.root, self.root / "events.sqlite3")
        now = datetime(2026, 11, 11, 0, 10, tzinfo=CST)
        just_now = interpret_time("刚才看了什么", now=now, config=cfg)
        self.assertEqual(just_now.start, "2026-11-10T23:40:00+08:00")
        self.assertEqual(just_now.end, "2026-11-11T00:10:00+08:00")
        today = interpret_time("今天做了什么", now=now, config=cfg)
        self.assertEqual(today.start, "2026-11-11T00:00:00+08:00")
        recent = interpret_time("最近做了什么", now=now, config=cfg)
        self.assertEqual(recent.start, "2026-11-10T00:10:00+08:00")
        explicit = interpret_time(
            "", now=now, config=cfg,
            explicit={"start": "2026-11-10T09:00:00+08:00", "end": "2026-11-10T10:00:00+08:00"},
        )
        self.assertEqual(explicit.preset, "custom")
        self.assertEqual(explicit.start, "2026-11-10T09:00:00+08:00")

    # ------------------------------------------------------------------ 最近一次
    def test_latest_uses_fact_observation_not_event_update(self) -> None:
        events = [
            simple_event("eA", dt(10), "机主查看微信聊天列表", last_seen=dt(12, 30)),
            simple_event("eB", dt(11), "机主查看微信聊天界面"),
            simple_event("eC", dt(11, 30), "机主查看抖音视频详情页", app="抖音", obj="短视频详情页"),
        ]
        db = build_fixture(self.root, events)
        cfg = make_config(self.root, db)
        _, index, engine = make_engine(cfg)
        index.sync()
        plan = parse_plan("最近一次查看微信是什么时候", now=self.now, config=cfg)
        self.assertEqual(plan.intent, "latest_matching")
        result = engine.retrieve(plan)
        self.assertEqual(result.cards[0]["event_id"], "eB")
        self.assertEqual(result.cards[0]["matched_observed_time"], dt(11))
        self.assertEqual(result.cards[0]["last_seen"], dt(11))
        self.assertNotIn("eC", [card["event_id"] for card in result.cards[:2]])

    def test_pending_fact_not_retrievable(self) -> None:
        events = [
            simple_event("eA", dt(10), "机主查看微信聊天列表"),
            simple_event("eD", dt(11, 40), "机主查看微信聊天界面", pending=True),
        ]
        db = build_fixture(self.root, events)
        cfg = make_config(self.root, db)
        _, index, engine = make_engine(cfg)
        index.sync()
        plan = parse_plan("最近一次查看微信是什么时候", now=self.now, config=cfg)
        result = engine.retrieve(plan)
        self.assertEqual([card["event_id"] for card in result.cards], ["eA"])

    # ------------------------------------------------------------------ 增量
    def test_new_confirmed_fact_visible_next_query(self) -> None:
        db = build_fixture(self.root, [simple_event("eA", dt(10), "机主查看微信聊天列表")])
        cfg = make_config(self.root, db)
        source, index, engine = make_engine(cfg)
        index.sync()
        plan = parse_plan("最近一次发送会议安排是什么时候", now=self.now, config=cfg)
        self.assertEqual(engine.retrieve(plan).total_hits, 0)

        append_event(self.root, db, "run-test-1", "eB", dt(11, 50),
                     "机主在微信中发送了会议安排", action="发送", obj="会议安排")
        sync = index.sync(force=True)
        self.assertGreaterEqual(sync.new_units, 1)
        result = engine.retrieve(plan)
        self.assertEqual(result.cards[0]["event_id"], "eB")
        self.assertEqual(result.cards[0]["matched_observed_time"], dt(11, 50))

    # ------------------------------------------------------------------ 分页/快照
    def test_pagination_stable_across_index_changes(self) -> None:
        events = [simple_event(f"e{index:02d}", dt(10, index), "机主查看微信聊天列表")
                  for index in range(1, 14)]
        db = build_fixture(self.root, events)
        cfg = make_config(self.root, db)
        _, index, engine = make_engine(cfg)
        index.sync()
        store = RetrievalStore(cfg)
        conv = store.create_conversation("分页")
        request = store.create_request(conv["conversation_id"], "找微信记录",
                                       client_request_id="page-1", timezone="Asia/Shanghai",
                                       explicit_filters={"preset": "all"})
        plan = parse_plan("找微信记录", now=self.now, config=cfg)
        result = engine.retrieve(plan)
        result.request_id = request["request_id"]
        snapshot_id, cards = store.save_snapshot(result)
        self.assertEqual(len(cards), 13)
        page1 = store.card_page(snapshot_id, 0)
        page2 = store.card_page(snapshot_id, 10)
        self.assertEqual(len(page1["cards"]), 10)
        self.assertEqual(len(page2["cards"]), 3)
        first_ids = [card["event_id"] for card in page1["cards"]]

        append_event(self.root, db, "run-test-1", "e99", dt(11, 59), "机主查看微信聊天列表")
        index.sync(force=True)
        page1_again = store.card_page(snapshot_id, 0)
        self.assertEqual([card["event_id"] for card in page1_again["cards"]], first_ids)
        self.assertEqual(page1_again["total_hits"], 13)

    # ------------------------------------------------------------------ 会话/SSE/删除
    def test_store_idempotency_sse_and_delete_keeps_source(self) -> None:
        db = build_fixture(self.root, [simple_event("eA", dt(10), "机主查看微信")])
        cfg = make_config(self.root, db)
        store = RetrievalStore(cfg)
        before = hashlib.sha256(db.read_bytes()).hexdigest()
        conv = store.create_conversation("测试会话")
        first = store.create_request(conv["conversation_id"], "最近看了什么", client_request_id="same",
                                     timezone="Asia/Shanghai")
        second = store.create_request(conv["conversation_id"], "最近看了什么", client_request_id="same",
                                      timezone="Asia/Shanghai")
        self.assertEqual(first["request_id"], second["request_id"])
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(len(store.list_messages(conv["conversation_id"])), 1)
        for index in range(1, 4):
            store.append_event(first["request_id"], "status", {"n": index})
        events = store.events_after(first["request_id"], 1)
        self.assertEqual([event["seq"] for event in events], [2, 3])
        feedback = store.add_feedback(
            conversation_id=conv["conversation_id"], request_id=first["request_id"],
            message_id=None, target_type="answer", target_id="x", kind="correction", comment="标错",
        )
        store.delete_conversation(conv["conversation_id"])
        self.assertIsNone(store.get_conversation(conv["conversation_id"]))
        kept = store.get_feedback(feedback["feedback_id"])
        self.assertIsNotNone(kept)
        self.assertIsNone(kept["request_id"])
        after = hashlib.sha256(db.read_bytes()).hexdigest()
        self.assertEqual(before, after)

    # ------------------------------------------------------------------ 版本
    def test_event_version_not_drift_after_summary_change(self) -> None:
        db = build_fixture(self.root, [simple_event("eA", dt(10), "旧摘要：机主查看微信")])
        cfg = make_config(self.root, db)
        _, index, engine = make_engine(cfg)
        index.sync()
        store = RetrievalStore(cfg)
        conv = store.create_conversation("版本")
        req1 = store.create_request(conv["conversation_id"], "查看微信", client_request_id="v1",
                                    timezone="Asia/Shanghai", explicit_filters={"preset": "all"})
        result = engine.retrieve(parse_plan("查看微信", now=self.now, config=cfg))
        result.request_id = req1["request_id"]
        snapshot1, cards1 = store.save_snapshot(result)
        store.persist_event_versions(result)
        old_id = cards1[0]["event_version_id"]
        old_payload = store.get_event_version(old_id)
        self.assertIn("旧摘要", old_payload["event"]["summary"])

        conn = sqlite3.connect(db)
        conn.execute("UPDATE events SET summary='新摘要：完全不同' WHERE event_id='eA'")
        conn.execute("UPDATE checkpoints SET state_version=state_version+1")
        conn.commit()
        conn.close()
        index.sync(force=True)
        req2 = store.create_request(conv["conversation_id"], "查看微信", client_request_id="v2",
                                    timezone="Asia/Shanghai", explicit_filters={"preset": "all"})
        result2 = engine.retrieve(parse_plan("查看微信", now=self.now, config=cfg))
        result2.request_id = req2["request_id"]
        _, cards2 = store.save_snapshot(result2)
        store.persist_event_versions(result2)
        self.assertNotEqual(old_id, cards2[0]["event_version_id"])
        self.assertIn("旧摘要", store.get_event_version(old_id)["event"]["summary"])
        self.assertIn("新摘要", store.get_event_version(cards2[0]["event_version_id"])["event"]["summary"])

    # ------------------------------------------------------------------ 引用
    def test_citation_normalization_and_invalid_marker(self) -> None:
        db = build_fixture(self.root, [simple_event("eA", dt(10), "机主查看微信")])
        cfg = make_config(self.root, db)
        source, _, _ = make_engine(cfg)
        builder = AnswerBuilder(cfg, source)
        ctx = EvidenceContext(intent="latest_matching")
        ctx.markers = {
            "E1": {"type": "event", "event_version_id": "ev1", "event_id": "e000438"},
            "F1": {"type": "fact", "fact_id": "f000438-0001", "event_id": "e000438"},
            "V1": {"type": "frame", "evidence_version_id": "evd1", "frame_id": "frame-1",
                   "sha256": "a" * 64, "event_id": "e000438"},
        }
        text = "机主查看了微信 [E000438]/[F000438-0001]/[V1]。[V9]"
        normalized = __import__("retrieval.answer", fromlist=["_normalize_citation_markers"])._normalize_citation_markers(text, ctx)
        self.assertIn("[E1]", normalized)
        self.assertIn("[F1]", normalized)
        claims, citations = builder.parse_claims(normalized, ctx)
        self.assertEqual(len(claims), 2)
        types = {item["type"] for item in claims[0]["citations"]}
        self.assertEqual(types, {"event", "fact", "frame"})
        self.assertTrue(any(item["verification_status"] == "system_note" for item in claims))

    def test_answer_cleans_prose_without_losing_citations(self) -> None:
        from retrieval.answer import AnswerOutcome, _clean_answer

        db = build_fixture(self.root, [simple_event("eA", dt(10), "机主查看微信")])
        cfg = make_config(self.root, db)
        source, _, _ = make_engine(cfg)
        ctx = EvidenceContext(markers={
            "E1": {"type": "event", "event_version_id": "ev1"},
            "F1": {"type": "fact", "fact_id": "f1"},
            "V1": {"type": "frame", "evidence_version_id": "frame1"},
            "P1": {"type": "profile", "assertion_version_id": "profile1"},
        })
        raw = ("你在2026-11-20T14:42:41+08:00查看了微信 e000002@14:42，"
               "成熟度为 supported [E1][F1][V1][P1][F99]。")
        text = _clean_answer(raw)
        self.assertIn("2026年11月20日 14:42", text)
        self.assertNotRegex(text, r"supported|candidate|e000002|\+08:00|成熟度")
        claims, citations = AnswerBuilder(cfg, source).parse_claims(text, ctx)
        self.assertEqual([ref["marker"] for ref in citations], ["E1", "F1", "V1", "P1"])
        self.assertEqual(claims[-1]["verification_status"], "system_note")
        self.assertEqual(AnswerOutcome("", [], [], "no_hit", "no_hit").public()["reasoning_notes"], [])

        ctx.other_side_phrases = ["那我买完了"]
        guarded = AnswerBuilder(cfg, source)._apply_attribution_guard("你买完了鸡蛋饼 [E1]。", ctx)
        self.assertIn("是对方说的", guarded)
        self.assertNotIn("你买完了", guarded)

    # ------------------------------------------------------------------ 媒体
    def test_media_path_and_thumbnail(self) -> None:
        db = build_fixture(self.root, [simple_event("eA", dt(10), "机主查看微信")])
        cfg = make_config(self.root, db)
        source, index, _ = make_engine(cfg)
        index.sync()
        conn = sqlite3.connect(db)
        sha = conn.execute("SELECT sha256 FROM blobs LIMIT 1").fetchone()[0]
        conn.close()
        path = source.evidence_path(sha)
        self.assertIsNotNone(path)
        self.assertIsNone(source.evidence_path("../../etc/passwd"))
        self.assertIsNone(source.evidence_path("a" * 64, "/etc/passwd"))
        from retrieval.media import ensure_thumbnail

        thumb = ensure_thumbnail(cfg, source, sha, 160)
        self.assertTrue(thumb.is_file())
        self.assertGreater(thumb.stat().st_size, 0)

    # ------------------------------------------------------------------ 语义降级
    def test_embedding_unavailable_is_lexical_only(self) -> None:
        db = build_fixture(self.root, [simple_event("eA", dt(10), "机主查看微信聊天列表")])
        cfg = make_config(self.root, db)
        embedder = FakeEmbedder()
        embedder.available = False
        embedder.error = "test unavailable"

        def fail():
            raise RuntimeError("test unavailable")

        embedder.ensure_loaded = fail
        _, index, engine = make_engine(cfg, embedder)
        index.sync()
        result = engine.retrieve(parse_plan("最近一次查看微信", now=self.now, config=cfg))
        self.assertEqual(result.coverage["retrieval_mode"], "lexical_only")
        self.assertEqual(index.state()["vector_count"], 0)
        self.assertGreaterEqual(result.total_hits, 1)


class SchedulerQueueTest(unittest.TestCase):
    def test_priority_and_fifo(self) -> None:
        try:
            from tools.model_scheduler import JobStore
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"需要 fastapi 环境：{exc}")
        with tempfile.TemporaryDirectory(prefix="scheduler-test-") as tmp:
            store = JobStore(Path(tmp) / "scheduler.sqlite3", concurrency=1)
            payload = {"model": "test", "messages": [], "stream": False}

            def enqueue(name, priority):
                return store.enqueue(kind="test", priority=priority, payload=payload, request_id=name, model="test")

            low1 = enqueue("low1", "background")
            low2 = enqueue("low2", "background")
            high = enqueue("high", "interactive")
            self.assertEqual(store.try_acquire(low1), "pending")
            self.assertEqual(store.try_acquire(high), "running")
            store.finish(high, "done", result={"message": {"content": "ok"}})
            self.assertEqual(store.try_acquire(low1), "running")
            store.finish(low1, "done", result={"message": {"content": "ok"}})
            self.assertEqual(store.try_acquire(low2), "running")
            store.finish(low2, "done", result={"message": {"content": "ok"}})


def append_event(root: Path, db: Path, run_id: str, event_id: str, capture: str, summary: str,
                 *, action="查看", obj="微信聊天界面") -> None:
    conn = sqlite3.connect(db)
    try:
        seq = int(conn.execute("SELECT MAX(seq) FROM run_frames WHERE run_id=?", (run_id,)).fetchone()[0] or 0) + 1
        frame_id = f"frame-{event_id}-0"
        capture_dt = datetime.fromisoformat(capture)
        temp_path = root / "evidence" / "sha256" / "_tmp" / f"{event_id}.jpg"
        sha = make_image(temp_path, seq + 1000)
        sha_path = root / "evidence" / "sha256" / sha[:2] / f"{sha}.jpg"
        sha_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.replace(sha_path)
        conn.execute(
            "INSERT OR IGNORE INTO blobs(sha256,evidence_path,size_bytes,media_type,created_at) VALUES (?,?,?,?,?)",
            (sha, str(sha_path), sha_path.stat().st_size, "image/jpeg", capture),
        )
        conn.execute(
            "INSERT INTO frames(frame_id,stream_id,source_key,first_capture_time,created_at) VALUES (?,?,?,?,?)",
            (frame_id, "phone-01", f"{event_id}.jpg", capture, capture),
        )
        conn.execute(
            "INSERT INTO run_frames(run_id,frame_id,stream_id,seq,capture_time,capture_utc,order_key,source_path,"
            "sha256,ocr_text,description_text,input_metadata_json,input_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, frame_id, "phone-01", seq, capture,
             capture_dt.astimezone().isoformat(timespec="seconds"), capture, f"{event_id}.jpg", sha,
             summary, summary, "{}", sha),
        )
        subject = json.dumps({"app": "微信", "object": obj, "owner_action": ""}, ensure_ascii=False)
        conn.execute(
            "INSERT INTO events(run_id,event_id,status,start_frame_id,end_frame_id,start_seq,end_seq,first_seen,"
            "last_seen,subject_json,summary,summary_state,summary_revision) VALUES (?,?,?,?,?,?,?,?,?,?,?,'ready',0)",
            (run_id, event_id, "closed", frame_id, frame_id, seq, seq, capture, capture, subject, summary),
        )
        fact_id = f"{event_id}-f1"
        fact_json = json.dumps({
            "subject": "机主", "action": action, "object": obj, "result": "", "op": "add",
            "scope": "new", "evidence_frame_ids": [frame_id],
        }, ensure_ascii=False)
        conn.execute(
            "INSERT INTO facts(run_id,fact_id,event_id,status,fact_json,observed_frame_id,created_at) "
            "VALUES (?,?,?,'active',?,?,?)",
            (run_id, fact_id, event_id, fact_json, frame_id, capture),
        )
        conn.execute("INSERT INTO fact_evidence(run_id,fact_id,frame_id) VALUES (?,?,?)",
                     (run_id, fact_id, frame_id))
        conn.execute(
            "INSERT INTO frame_assignments(run_id,frame_id,status,event_id) VALUES (?,?,'confirmed',?)",
            (run_id, frame_id, event_id),
        )
        conn.execute(
            "UPDATE checkpoints SET state_version=state_version+1, observed_seq=?, stable_seq=?, current_event_id=? "
            "WHERE run_id=?",
            (seq, seq, event_id, run_id),
        )
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    unittest.main()
