"""Live upload, durable processing and formal manifest integration."""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from memory_core.live_ingest import LiveInputError
from memory_core.service import LayeredMemory
from tests.event_helpers import ScriptedJudge, make_settings
from tools.event_engine import EventEngine
from tools.event_ingest import load_manifest
from web_app.layered import register_layered_routes


def png(red=20):
    buffer = io.BytesIO()
    Image.new("RGB", (80, 120), (red, 40, 50)).save(buffer, format="PNG")
    return buffer.getvalue()


class MockOCR:
    def extract(self, record):
        return "输入机械键盘"

    def render_markdown(self, record, result):
        return "# OCR\n\n## Complete OCR Text\n\n" + result + "\n\n## Text Blocks\n\n"


class MockVLM:
    def analyze(self, record, text, **kwargs):
        if record.name == "broken.png":
            raise TimeoutError
        return SimpleNamespace(text="打开淘宝搜索机械键盘")

    def render(self, record, result, ocr_rel):
        return result.text


class SearchJudge(ScriptedJudge):
    def initialize(self, *args, verify=None, **kwargs):
        output = super().initialize(*args, verify=None, **kwargs)
        output["answer"]["fact_changes"][0]["fact"]["action"] = "搜索"
        if verify:
            verify(output["answer"])
        return output


def live_fixture(root):
    data = make_settings(root, database={"journal_mode": "WAL"}).as_dict()
    data.update({
        "retrieval": {"source_db": data["events"]["store"], "default_device_id": "phone",
                      "state_db": str(root / "retrieval.sqlite3"), "thumbnails_dir": str(root / "thumbs")},
        "episodic": {"db": str(root / "episodic.sqlite3")},
        "profile": {"enabled": False},
        "layered": {"enabled": True, "use_model": False, "poll_seconds": 40, "data_dir": str(root / "layered"),
                    "formal_watch": {"enabled": True, "manifest_dir": str(root / "manifests"),
                                     "input_root": str(root / "input"), "stream_id": "phone", "device_id": "phone"},
                    "live_ingest": {"enabled": True, "incoming_dir": str(root / "incoming"), "max_upload_mb": 1,
                                    "poll_seconds": 0.12}},
    })
    config = root / "config.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    memory = LayeredMemory(config)
    memory.live.ocr = MockOCR()
    memory.live.vlm = MockVLM()
    memory.live.lock_check = lambda path: False
    memory.microbatch.engine = EventEngine(memory.settings, judge=SearchJudge())
    return memory


class LiveIngestTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.memory = live_fixture(Path(workspace.name))
        self.addCleanup(self.memory.close)
        self.live = self.memory.live
        app = FastAPI()
        ctx = SimpleNamespace(layered=self.memory, source=self.memory.source)
        register_layered_routes(app, ctx)
        self.addCleanup(ctx.phone.close)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def upload(self, name, data, **headers):
        return self.client.post("/api/live/screenshots/" + name, content=data,
                                headers={"Content-Type": "image/png", **headers})

    def test_http_upload_validation_and_dedupe(self):
        self.assertEqual(self.upload("frame.txt", png()).status_code, 400)
        self.assertIn(self.upload("..%2Fframe.png", png()).status_code, {400, 404})
        self.assertEqual(self.upload("frame.png", b"x" * (1024**2 + 1)).status_code, 413)
        self.assertEqual(self.upload("frame.png", b"not an image").status_code, 415)
        self.assertEqual(self.upload("frame.png", png(), Origin="https://different.invalid").status_code, 403)
        self.assertEqual(self.upload("frame.png", png(), **{"X-Device-Id": "other"}).status_code, 409)
        first = self.upload("one.png", png(), **{"X-Device-State": '{"focused":true,"secret":"excluded"}'})
        self.assertEqual(first.status_code, 202)
        second = self.upload("two.png", png())
        self.assertEqual(second.json()["stage"], "filtered_duplicate")
        image = self.client.get(first.json()["image_url"])
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.content, png())
        self.assertEqual(image.headers["Cache-Control"], "no-store")
        with self.assertRaises(LiveInputError):
            self.live.receive("../frame.png", png())

    def test_stability_lock_isolation_and_atomic_formal_manifest(self):
        incoming = self.live.incoming / "incoming.png"
        incoming.write_bytes(png())
        self.assertEqual(self.live.poll_incoming(), 0)
        incoming.write_bytes(png(22) + b"some additional bytes")
        self.assertEqual(self.live.poll_incoming(), 0)
        self.assertEqual(self.live.poll_incoming(), 0)
        self.assertEqual(self.live.poll_incoming(), 1)
        self.assertFalse(incoming.exists())
        self.assertTrue(self.live.step())
        manifests = list(self.live.manifests.glob("*.jsonl"))
        self.assertEqual(len(manifests), 1)
        self.assertFalse(list(self.live.manifests.glob(".tmp_*")))
        batch = load_manifest(self.memory.settings, manifests[0], input_root=self.live.input_root)
        self.assertEqual(len(batch.rows), 1)
        self.assertTrue(batch.rows[0].ocr_text)
        locked = self.live.receive("lock.png", png(23), device_state={"locked": True})
        broken = self.live.receive("broken.png", png(24))
        valid = self.live.receive("good.png", png(25), device_state={"foreground_app": "淘宝", "private": "ignore"})
        for _ in range(3):
            self.assertTrue(self.live.step())
        self.assertEqual(self.live.get(locked["ingest_id"])["stage"], "filtered_lock")
        self.assertEqual(self.live.get(broken["ingest_id"])["stage"], "failed")
        self.assertEqual(self.live.get(valid["ingest_id"])["stage"], "manifest_written")
        cleaned = [json.loads(item.read_text(encoding="utf-8"))["device_state"]
                   for item in self.live.manifests.glob("*.jsonl")]
        self.assertIn({"foreground_app": "淘宝"}, cleaned)

    def test_formal_step_advances_registered_frames(self):
        row = self.live.receive("one.png", png(), captured_at=datetime.now(timezone.utc).isoformat())
        self.assertTrue(self.live.step())
        self.assertEqual(self.memory.microbatch.step(), 1)
        self.memory.refresh(observe=False)
        self.live.reconcile(self.memory.microbatch)
        self.assertEqual(self.live.get(row["ingest_id"])["stage"], "ingested")


    def test_phone_analysis_tracks_new_completed_frames_and_disconnect_resets_status(self):
        path = "/api/live/phone"
        self.assertEqual(self.client.post(path + "/connect", json={"mode": "bridge", "interval_seconds": 2}).status_code, 200)
        first = self.upload("one.png", png(31)).json()
        self.assertTrue(self.live.step())
        self._wait_for_analysis(first["image_url"])
        second = self.upload("two.png", png(32)).json()
        self.assertTrue(self.live.step())
        status = self._wait_for_analysis(second["image_url"])
        self.assertEqual(status["latest_intent"]["frame_count"], 2)
        self.assertIsNone(status["latest_intent"]["confidence"])
        self.assertEqual(status["status"], "capturing")
        state = self.client.post(path + "/disconnect").json()
        self.assertFalse(state["connected"])
        self.assertEqual(state["status"], "disconnected")
        self.assertIsNone(state["latest_intent"])
        self.upload("late.png", png(33))
        self.assertEqual(self.client.get(path + "/status").json()["status"], "disconnected")
        self.assertIsNone(self.client.post(path + "/analyze").json()["live_intent"])

    def _wait_for_analysis(self, image_url):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            status = self.client.get("/api/live/phone/status").json()
            if (status["latest_intent"] or {}).get("latest_frame_url") == image_url:
                return status
            time.sleep(.02)
        self.fail("background analysis did not publish the most recently processed screenshot")

    def test_download_uses_configured_device_and_accepts_only_http_origins(self):
        path = "/api/live/phone/script"
        script = self.client.get(path, params={"interval": 10, "base_url": "http://127.0.0.1:18768/"},
                                 headers={"Host": "127.0.0.1:18768"})
        self.assertEqual(script.status_code, 200)
        self.assertIn("[string]$DeviceId = 'phone'", script.text)
        self.assertIn("[switch]$FollowPhoneSession = $true", script.text)
        self.assertIn("[int]$IntervalSeconds = 10", script.text)
        self.assertIn("[string]$ApiBaseUrl = 'http://127.0.0.1:18768'", script.text)
        self.assertEqual(self.client.get(path, params={"base_url": "https://different.invalid"}).status_code, 400)
        self.assertEqual(self.client.get(path, params={"base_url": "http://127.0.0.1/path"}).status_code, 400)
        self.assertEqual(self.client.get(path, params={"base_url": "ftp://127.0.0.1"}).status_code, 400)
        self.assertEqual(self.client.post("/api/live/phone/interval", json={"interval_seconds": 3}).status_code, 422)
