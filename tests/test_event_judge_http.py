"""结构化 VLM 契约：JSON Schema、截断/非法响应修复、调用审计和无效引用暂停。"""
from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from tests._fake import FakeServer
from tests.event_helpers import make_deterministic_data, make_settings
from tools.event_engine import EventEngine, ModelFailure
from tools.event_ingest import load_manifest
from tools.event_store import EventStore


def _context(body: bytes) -> dict:
    payload = json.loads(body)
    content = payload["messages"][-1]["content"]
    if isinstance(content, list):
        content = next(item["text"] for item in content if item["type"] == "text")
    return json.loads(content)


def _models(name: str = "fake-model", digest: str = "fake-digest-v1"):
    return {"object": "list", "data": [
        {"id": name, "object": "model", "root": name, "digest": digest}
    ]}


def vlm_payload(content: str, *, done_reason: str = "stop", eval_count: int = 150,
                prompt_eval_count: int = 1200) -> dict:
    return {
        "model": "fake-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": done_reason}],
        "usage": {"prompt_tokens": prompt_eval_count, "completion_tokens": eval_count,
                  "total_tokens": prompt_eval_count + eval_count},
    }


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

        with FakeServer({("GET", "/v1/models"): lambda body, headers: (_models(), 200),
                         ("POST", "/v1/chat/completions"): route}) as server:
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

    def test_entry_conflict_defers_then_next_frame_resolves(self):
        manifest = make_deterministic_data(self.root, [
            {"name": f"d{i}.jpg", "capture_time": f"2026-11-10T10:00:0{i}+08:00",
             "description": f"页面{i}"} for i in range(1, 4)
        ])
        from tools.event_context import build_pair_context

        def with_hint(*args, **kwargs):
            context, trim = build_pair_context(*args, **kwargs)
            if int(kwargs["current"]["seq"]) == 2:
                context["entry_correspondence"] = {"previous_contains_current_terms": True}
            return context, trim

        def route(body, headers):
            context = _context(body)
            if context["task"] == "render_summary":
                return vlm_payload('{"summary":"查看页面内容。"}'), 200
            initial = context["task"] == "initialize_event"
            current = context["frame"] if initial else context["current"]
            seq = int(current["seq"])
            answer = {
                "basis": "进入详情页面" if seq == 2 else "同一页面继续查看",
                "previous_app": "应用A", "previous_page": "content", "previous_object": "页面",
                "current_app": "应用A", "current_page": "content", "current_object": "页面",
                "content_subject": "", "owner_action": "查看", "ocr_query": "",
                "fact_changes": [{"op": "add", "scope": "new" if seq == 2 else "current",
                                  "target_fact_id": "",
                                  "fact": {"subject": "机主", "action": "查看",
                                           "object": "页面", "result": "显示"},
                                  "evidence_frame_ids": [current["frame_id"]]}],
            }
            if not initial:
                answer.update(action="new" if seq == 2 else "same",
                              new_event_start_frame_id=current["frame_id"] if seq == 2 else "",
                              continues_from="", uncertainty_reason="")
            return vlm_payload(json.dumps(answer, ensure_ascii=False)), 200

        with FakeServer({("GET", "/v1/models"): lambda b, h: (_models(), 200),
                         ("POST", "/v1/chat/completions"): route}) as server:
            settings = self._settings(server.base_url)
            engine = EventEngine(settings)
            ingested = engine.ingest(load_manifest(settings, manifest), stream_id="defer", device_id="defer")
            with patch("tools.event_engine.build_pair_context", side_effect=with_hint):
                outcome = engine.run("defer", run_id=ingested.run_id, limit=2)
                store = EventStore(settings)
                checkpoint = store.checkpoint(outcome.run_id)
                self.assertEqual(checkpoint["observed_seq"], 2)
                self.assertEqual(checkpoint["stable_seq"], 1)
                pending = store.query_one("SELECT * FROM pending_intervals WHERE status='open'")
                observation = json.loads(pending["observations_json"])[0]
                self.assertEqual(observation["fact_changes"], [])
                self.assertIn("自动待定", observation["uncertainty_reason"])
                calls = store.query("SELECT * FROM call_attempts WHERE stage='pair'")
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(call["status"] == "invalid" for call in calls))
                self.assertTrue(all(call["response_raw"] for call in calls))
                self.assertEqual(store.query_one("SELECT COUNT(*) n FROM failures")["n"], 0)
                self.assertEqual(store.query_one("SELECT status FROM frame_assignments WHERE frame_id=?",
                                                (observation["frame_id"],))["status"], "pending")
                outcome = engine.run("defer", run_id=outcome.run_id)
                checkpoint = store.checkpoint(outcome.run_id)
                self.assertEqual(checkpoint["observed_seq"], 3)
                self.assertEqual(checkpoint["stable_seq"], 3)
                self.assertFalse(store.query("SELECT * FROM pending_intervals WHERE status='open'"))
                self.assertEqual(store.get_stream("defer")["status"], "active")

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

        with FakeServer({("GET", "/v1/models"): lambda body, headers: (_models(), 200),
                         ("POST", "/v1/chat/completions"): route}) as server:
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
