import json
import types
import unittest
from unittest.mock import Mock

from user_profile.vlm import ProfileVLM
from user_profile.store import ProfileStore


class VerificationProtocolTests(unittest.TestCase):
    def test_legacy_parse_failure_is_not_reused(self):
        store = object.__new__(ProfileStore)
        conn = Mock()
        conn.execute.return_value.fetchone.return_value = {
            "verdict": "unclear", "result_json": json.dumps(
                {"reason": "核验输出无法解析"}, ensure_ascii=False),
        }
        store._conn = Mock(return_value=conn)
        self.assertIsNone(store.get_verification("legacy"))
        conn.commit.assert_not_called()
        conn.close.assert_called_once()

    def test_technical_failure_is_not_cached(self):
        store = object.__new__(ProfileStore)
        store._write = Mock(side_effect=AssertionError("must not write"))
        store.put_verification(key="error", verdict="error", result={"reason": "invalid JSON"},
                               sha256="sha", fact_hash="fact", conclusion_hash="claim", model="test")
        store._write.assert_not_called()

    def make_vlm(self, style="openai"):
        vlm = object.__new__(ProfileVLM)
        vlm.config = types.SimpleNamespace(
            verification_enabled=True, verify_max_images=2,
            raw={"vlm": {"api_style": style}}, vlm_temperature=0,
            vlm_num_ctx=8192, vlm_num_predict=700,
        )
        vlm.retrieval = types.SimpleNamespace(vlm_model="test")
        vlm.verify_prompt = "{{assertion}} {{fact}} {{frames}}"
        vlm.scheduler = Mock()
        return vlm

    def test_openai_and_ollama_responses_and_schema(self):
        for style, response in [
            ("openai", {"choices": [{"message": {"content": "answer"}}]}),
            ("ollama", {"message": {"content": "answer"}}),
        ]:
            vlm = self.make_vlm(style)
            vlm.scheduler.chat.return_value = response
            self.assertEqual(vlm._chat("prompt", ["abc"], kind="profile_verify"), "answer")
            payload = vlm.scheduler.chat.call_args.args[0]
            if style == "openai":
                self.assertEqual(payload["response_format"]["type"], "json_schema")
                self.assertEqual(payload["messages"][0]["content"][1]["image_url"]["url"],
                                 "data:image/jpeg;base64,abc")
                self.assertNotIn("options", payload)
            else:
                self.assertIn("verdict", payload["format"]["required"])

    def test_invalid_output_retries_and_preserves_raw_error(self):
        vlm = self.make_vlm()
        vlm._chat = Mock(return_value="broken")
        result = vlm.verify(assertion_text="claim", fact_text="fact", frames=[])
        self.assertEqual(result["verdict"], "error")
        self.assertEqual(result["raw_response"], "broken")
        self.assertEqual(vlm._chat.call_count, 2)

    def test_retry_accepts_valid_unclear_without_promoting(self):
        vlm = self.make_vlm()
        vlm._chat = Mock(side_effect=[json.dumps({"verdict": "supports"}), json.dumps({
            "verdict": "unclear", "reason": "insufficient evidence", "key_observation": "page",
        })])
        result = vlm.verify(assertion_text="claim", fact_text="fact", frames=[])
        self.assertEqual(result["verdict"], "unclear")
        self.assertEqual(vlm._chat.call_count, 2)

