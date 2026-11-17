"""v2 API 客户端：JSON 修复、schema 校验、审计与 Embedding 降级。"""

from __future__ import annotations

import json
import unittest

from episodic_memory.api import (EmbeddingClient, LLMClient, SchemaError, extract_json,
                                 validate_json)
from tests._fake import FakeServer


class LLMClientTest(unittest.TestCase):
    def test_invalid_json_then_repair(self) -> None:
        state = {"calls": 0}

        def route(body: bytes, headers: dict):
            state["calls"] += 1
            if state["calls"] == 1:
                return {"message": {"content": "这不是 JSON"}, "eval_count": 10}, 200
            return {"message": {"content": json.dumps({"ok": True, "items": ["a"]})},
                    "eval_count": 12}, 200

        audits: list[dict] = []
        with FakeServer({("POST", "/api/chat"): route}) as server:
            client = LLMClient({
                "base_url": server.base_url, "model": "fake-model",
                "max_retries": 0, "format_repair_retries": 2,
            }, audit=lambda **payload: audits.append(payload))
            value, meta = client.complete_json(
                "system", "user", stage="test",
                schema={"type": "object", "required": ["ok"],
                        "properties": {"ok": {"type": "boolean"},
                                       "items": {"type": "array",
                                                 "items": {"type": "string"}}}},
            )
        self.assertEqual(value, {"ok": True, "items": ["a"]})
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(state["calls"], 2)
        self.assertEqual(len(audits), 2)
        self.assertFalse(audits[0]["parsed_ok"])
        self.assertTrue(audits[1]["parsed_ok"])

    def test_schema_mismatch_raises_after_repair(self) -> None:
        def route(body: bytes, headers: dict):
            return {"message": {"content": json.dumps({"ok": "not-bool"})}}, 200

        with FakeServer({("POST", "/api/chat"): route}) as server:
            client = LLMClient({"base_url": server.base_url, "model": "fake",
                                "max_retries": 0, "format_repair_retries": 1})
            with self.assertRaises(SchemaError):
                client.complete_json("s", "u", stage="test",
                                     schema={"type": "object",
                                             "required": ["ok"],
                                             "properties": {"ok": {"type": "boolean"}}})


class JsonHelpersTest(unittest.TestCase):
    def test_extract_fenced_json(self) -> None:
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('说明文字 {"a": [1, 2]} 结尾'), {"a": [1, 2]})

    def test_validate_nested(self) -> None:
        schema = {"type": "object", "required": ["items"],
                  "properties": {"items": {"type": "array",
                                           "items": {"type": "object",
                                                     "required": ["name"],
                                                     "properties": {"name": {"type": "string"}}}}}}
        self.assertEqual(validate_json({"items": [{"name": "x"}]}, schema), [])
        errors = validate_json({"items": [{"name": 1}]}, schema)
        self.assertTrue(errors)


class EmbeddingDisabledTest(unittest.TestCase):
    def test_disabled_returns_none_and_unavailable(self) -> None:
        client = EmbeddingClient({"mode": "disabled"})
        self.assertFalse(client.available)
        self.assertIsNone(client.encode_documents(["a"]))
        self.assertIsNone(client.encode_query("a"))

    def test_http_requires_config(self) -> None:
        client = EmbeddingClient({"mode": "http"})
        self.assertFalse(client.available)
        self.assertIn("base_url", client.error)


if __name__ == "__main__":
    unittest.main()
