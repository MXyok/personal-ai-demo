"""Integration tests for formal-to-episodic provenance and layered refresh."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

from episodic_memory.storage import connect, init_db
from memory_core.bridge import MemoryBridge, scope_id
from memory_core.service import LayeredMemory
from retrieval.source import SourceReader
from tests.retrieval_fixture import build_fixture


class LayeredBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.now = datetime(2026, 11, 10, 10, tzinfo=timezone.utc)
        owner = {"action": "搜索", "object": "在淘宝搜索机械键盘", "result": "比较购物选项"}
        self.source_db = build_fixture(self.root / "formal", [
            {"event_id": "search", "frames": [{"time": (self.now - timedelta(minutes=3)).isoformat(), "desc": "淘宝购物搜索页"}],
             "facts": [owner]},
            {"event_id": "read", "frames": [{"time": (self.now - timedelta(minutes=1)).isoformat()}],
             "facts": [{**owner, "object": "在京东搜索机械键盘"}]},
            {"event_id": "other", "frames": [{"time": self.now.isoformat()}],
             "facts": [{**owner, "subject": "对方"}]},
        ])
        self.reader = SourceReader(self.source_db, configured_device_id="phone-01",
                                   evidence_root=self.source_db.parent / "evidence")
        self.episodic = self.root / "episodic.sqlite3"

    def test_provenance_scope_and_revision_cursor(self):
        source = self.reader.load_current()
        one = source.frames["frame-search-0"]["sha256"]
        two = source.frames["frame-read-0"]["sha256"]
        with closing(connect(self.episodic)) as conn, conn:
            init_db(conn)
            for sid, sha, device in (("shot-1", one, "phone-01"), ("shot-2", two, "other-phone")):
                conn.execute(
                    "INSERT INTO screenshots(screenshot_id,sha256,image_path,rel_path,captured_at,"
                    "captured_epoch,device_id,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (sid, sha, "x", "x", self.now.isoformat(), self.now.timestamp(),
                     device, self.now.isoformat(), self.now.isoformat()),
                )
            for episode, kind in (("episode-1", "query"), ("persistent-1", "persistent")):
                conn.execute(
                    "INSERT INTO events(event_id,kind,title,summary,start_time,end_time,start_epoch,"
                    "end_epoch,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (episode, kind, "title", "", self.now.isoformat(), self.now.isoformat(),
                     self.now.timestamp(), self.now.timestamp(), self.now.isoformat(), self.now.isoformat()),
                )
                conn.execute("INSERT INTO event_screenshots(event_id,screenshot_id) VALUES(?,?)",
                             (episode, "shot-1"))
        bridge = MemoryBridge(self.root / "bridge.sqlite3")
        bridge.sync(source, self.episodic, "first", self.now)
        item = bridge.lookup("frame-search-0")
        self.assertEqual(item["fact_ids"], ["search-f1"])
        self.assertEqual(item["screenshot_id"], "shot-1")
        self.assertEqual(item["episode_ids"], ["episode-1"])
        self.assertEqual(item["persistent_event_ids"], ["persistent-1"])
        self.assertIsNone(bridge.lookup("frame-read-0")["screenshot_id"])
        first_cursor = max(row["cursor"] for row in bridge.events())
        first_id = scope_id(source.snapshot)
        with closing(sqlite3.connect(self.source_db)) as conn, conn:
            conn.execute("UPDATE checkpoints SET state_version=11")
            conn.execute("DELETE FROM frame_assignments WHERE frame_id='frame-read-0'")
            conn.execute("UPDATE run_frames SET input_metadata_json=? WHERE frame_id='frame-search-0'",
                         (json.dumps({"device_state": {"locked": False, "foreground_app": "淘宝"}}),))
        modified = self.reader.load_current(force=True)
        self.assertEqual(first_id, scope_id(modified.snapshot))
        bridge.sync(modified, self.episodic, "second", self.now)
        changes = bridge.events(after=first_cursor)
        self.assertEqual(len(changes), 2)
        self.assertTrue(any(row.get("deleted") for row in changes))
        self.assertEqual(bridge.lookup("frame-read-0"), {})
        search, = [row for row in changes if not row.get("deleted")]
        self.assertEqual(search["owner_evidence"][0]["frame_ids"], ["frame-search-0"])
        self.assertEqual(search["device_state"]["device_id"], "phone-01")
        self.assertIs(search["device_state"]["locked"], False)
        bridge.sync(modified, self.episodic, "second", self.now)
        self.assertEqual(bridge.events(after=first_cursor), changes)

    def test_refresh_uses_current_source_and_expires_session(self):
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump({
            "retrieval": {"source_db": str(self.source_db), "state_db": str(self.root / "state.db"),
                          "thumbnails_dir": str(self.root / "thumbs"), "default_device_id": "phone-01"},
            "episodic": {"db": str(self.episodic)},
            "layered": {"enabled": True, "sync_episodic": True, "data_dir": str(self.root / "layered")},
        }), encoding="utf-8")
        memory = LayeredMemory(config, source=self.reader)
        self.addCleanup(memory.close)
        result = memory.refresh(as_of=self.now)
        self.assertEqual(result["events"], 3)
        self.assertEqual(memory.refresh(as_of=self.now), result)
        self.assertTrue(memory.bridge().lookup("frame-search-0")["screenshot_id"])
        with closing(connect(self.episodic)) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM screenshots").fetchone()[0], 3)
            self.assertEqual(conn.execute("SELECT count(*) FROM screenshot_fts").fetchone()[0], 1)
        context = memory.context(as_of=self.now)
        self.assertEqual(context["device_id"], "phone-01")
        self.assertIsNotNone(context["short"]["dominant_short_term_intent"])
        self.assertNotIn("other", context["short"]["event_ids"])
        self.assertIsNone(memory.context(as_of=self.now + timedelta(hours=1))["short"]["session_id"])

    def test_draft_use_learns_only_from_verified_current_owner_evidence(self):
        snapshot = self.reader.snapshot()
        service = SimpleNamespace(verified_outcomes=lambda **scope: [
            {"id": "approved", "kind": "compare", "resolved": self.now.timestamp(),
             "event_ids": ["search"], "frame_ids": ["frame-search-0", "arbitrary"]},
            {"id": "removed", "kind": "compare", "resolved": self.now.timestamp(),
             "event_ids": ["search"], "frame_ids": ["removed"]},
        ])
        bridge = MemoryBridge(self.root / "draft-bridge.sqlite3")
        bridge.sync(self.reader.load_current(), self.episodic, "first", self.now)
        outcomes = LayeredMemory._draft_interactions(service, snapshot, bridge.events(), self.now)
        self.assertEqual([outcome["id"] for outcome in outcomes], ["proactive:approved"])
        self.assertEqual(outcomes[0]["concepts"], ["使用比较草稿"])
        self.assertEqual(outcomes[0]["frame_ids"], ["frame-search-0"])
