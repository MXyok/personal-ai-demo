"""结构化 VLM 契约：JSON Schema、截断/非法响应修复、调用审计和无效引用暂停。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests._fake import FakeServer, vlm_payload
from tests.event_helpers import make_deterministic_data, make_settings
from tools.event_engine import EventEngine, ModelFailure
from tools.event_ingest import load_manifest
from tools.event_store import EventStore


def _context(body: bytes) -> dict:
    payload = json.loads(body)
    return json.loads(payload["messages"][-1]["content"])


def _tags(name: str = "fake-model", digest: str = "fake-digest-v1"):
    return {"models": [{"name": name, "model": name, "digest": digest,
                        "size": 123, "modified_at": "2026-11-10T00:00:00Z",
                        "details": {"family": "fake"}}]}


class JudgeHTTPTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.manifest = make_deterministic_data(self.root, [
            {"name": f"h{i}.jpg", "capture_time": f"2026-11-10T09:00:0{i}+08:00",
             "description": f"页面{i}"} for i in range(1, 3)
        ])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _settings(self, base_url: str):
        settings = make_settings(self.root)
        settings.set("vlm.endpoint", base_url)
        settings.set("vlm.model", "fake-model")
        settings.set("events.inference.transport_retries", 0)
        settings.set("events.inference.format_repair_retries", 2)
        settings.set("events.inference.total_calls_per_step", 4)
        return settings

    def test_truncated_pair_is_recorded_and_repaired(self):
        pair_count = {"n": 0}

        def route(body, headers):
            context = _context(body)
            task = context.get("task")
            if task == "initialize_event":
                frame = context["frame"]["frame_id"]
                answer = {
                    "basis": "首帧可见内容", "previous_app": "", "previous_page": "unknown",
                    "previous_object": "", "current_app": "应用A", "current_page": "content",
                    "current_object": "页面1", "content_subject": "", "owner_action": "查看",
                    "fact_changes": [{"op": "add", "scope": "current", "target_fact_id": "",
                                      "fact": {"subject": "机主", "action": "查看",
                                               "object": "页面1", "result": "显示"},
                                      "evidence_frame_ids": [frame]}],
                    "ocr_query": "",
                }
                return vlm_payload(json.dumps(answer, ensure_ascii=False)), 200
            if task == "decide_pair":
                pair_count["n"] += 1
                if pair_count["n"] == 1:
                    return vlm_payload('{"action":"same"', done_reason="length", eval_count=40), 200
                frame = context["current"]["frame_id"]
                answer = {
                    "action": "same", "basis": "同一对象继续显示",
                    "previous_app": "应用A", "previous_page": "content", "previous_object": "页面1",
                    "current_app": "应用A", "current_page": "content", "current_object": "页面2",
                    "content_subject": "", "owner_action": "查看",
                    "new_event_start_frame_id": "", "continues_from": "",
                    "fact_changes": [{"op": "add", "scope": "current", "target_fact_id": "",
                                      "fact": {"subject": "机主", "action": "查看",
                                               "object": "页面2", "result": "显示"},
                                      "evidence_frame_ids": [frame]}],
                    "uncertainty_reason": "", "ocr_query": "",
                }
                return vlm_payload(json.dumps(answer, ensure_ascii=False)), 200
            if task == "render_summary":
                return vlm_payload('{"summary":"查看页面1和页面2。"}'), 200
            return vlm_payload('{"error":"unknown task"}'), 200

        with FakeServer({("GET", "/api/tags"): lambda body, headers: (_tags(), 200),
                         ("POST", "/api/chat"): route}) as server:
            settings = self._settings(server.base_url)
            engine = EventEngine(settings)
            batch = load_manifest(settings, self.manifest)
            ingested = engine.ingest(batch, stream_id="http", device_id="http")
            outcome = engine.run("http", run_id=ingested.run_id)
            store = EventStore(settings)
            calls = [dict(row) for row in store.query(
                "SELECT stage, status, response_raw, request_json, input_tokens, output_tokens"
                " FROM call_attempts WHERE run_id = ? ORDER BY started_at", (outcome.run_id,)
            )]
            pair_calls = [call for call in calls if call["stage"] == "pair"]
            self.assertEqual(len(pair_calls), 2)
            self.assertEqual(pair_calls[0]["status"], "invalid")
            self.assertEqual(pair_calls[1]["status"], "ok")
            self.assertIn("action", pair_calls[1]["response_raw"])
            request = json.loads(pair_calls[1]["request_json"])
            self.assertEqual(len(request["images"]), 2)
            self.assertIn("context", request)
            self.assertTrue(pair_calls[1]["output_tokens"])
            self.assertTrue(pair_calls[1]["input_tokens"])
            report = __import__("tools.event_verify", fromlist=["verify_run"]).verify_run(
                settings, "http", outcome.run_id
            )
            self.assertTrue(report.ok, report["errors"])

    def test_invalid_history_reference_exhausts_repairs_and_pauses(self):
        def route(body, headers):
            context = _context(body)
            task = context.get("task")
            if task == "initialize_event":
                frame = context["frame"]["frame_id"]
                answer = {
                    "basis": "首帧", "previous_app": "", "previous_page": "unknown",
                    "previous_object": "", "current_app": "应用A", "current_page": "content",
                    "current_object": "页面1", "content_subject": "", "owner_action": "查看",
                    "fact_changes": [{"op": "add", "scope": "current", "target_fact_id": "",
                                      "fact": {"subject": "机主", "action": "查看",
                                               "object": "页面1", "result": ""},
                                      "evidence_frame_ids": [frame]}],
                    "ocr_query": "",
                }
                return vlm_payload(json.dumps(answer, ensure_ascii=False)), 200
            if task == "decide_pair":
                frame = context["current"]["frame_id"]
                answer = {
                    "action": "new", "basis": "进入新目标",
                    "previous_app": "应用A", "previous_page": "content", "previous_object": "页面1",
                    "current_app": "应用A", "current_page": "content", "current_object": "页面2",
                    "content_subject": "", "owner_action": "查看",
                    "new_event_start_frame_id": frame, "continues_from": "e999999",
                    "fact_changes": [{"op": "add", "scope": "new", "target_fact_id": "",
                                      "fact": {"subject": "机主", "action": "查看",
                                               "object": "页面2", "result": ""},
                                      "evidence_frame_ids": [frame]}],
                    "uncertainty_reason": "", "ocr_query": "",
                }
                return vlm_payload(json.dumps(answer, ensure_ascii=False)), 200
            return vlm_payload('{"summary":"查看页面。"}'), 200

        with FakeServer({("GET", "/api/tags"): lambda body, headers: (_tags(), 200),
                         ("POST", "/api/chat"): route}) as server:
            settings = self._settings(server.base_url)
            settings.set("events.inference.format_repair_retries", 1)
            engine = EventEngine(settings)
            batch = load_manifest(settings, self.manifest)
            ingested = engine.ingest(batch, stream_id="http2", device_id="http2")
            with self.assertRaises(ModelFailure):
                engine.run("http2", run_id=ingested.run_id)
            store = EventStore(settings)
            run = store.active_run("http2")
            stream = store.get_stream("http2")
            self.assertEqual(stream["status"], "paused")
            self.assertEqual(stream["pause_reason"], "model_failure")
            failures = [dict(row) for row in store.query(
                "SELECT * FROM failures WHERE run_id = ? AND status='open'", (run["run_id"],)
            )]
            self.assertEqual(len(failures), 1)
            invalid = store.query(
                "SELECT COUNT(*) AS n FROM call_attempts WHERE run_id = ? AND status='invalid'",
                (run["run_id"],)
            )[0]["n"]
            self.assertGreaterEqual(int(invalid), 2)


if __name__ == "__main__":
    unittest.main()
