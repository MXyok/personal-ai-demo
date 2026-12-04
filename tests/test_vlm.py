"""Test 3：VLM 调用接口测试（图片 + OCR 同时传递、单段输出、长度上限、压缩、异常）。"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tests._fake import FakeServer, openai_vlm_payload
from tools.ocr import OCRLine, OCRResult
from tools.vlm import MAX_OUTPUT_TOKENS, VLMError, VLMService, sanitize_system_ui

PARAGRAPH = (
    "这是一张微信朋友圈截图。习嘉琪分享了一篇中国计算机学会发布的"
    "《第三批CCF科普教育场所（合作伙伴）名单发布》公众号文章；"
    "王晓庆@第一服务发布了单位周报，提到供暖运行、落叶清运和设施巡检三项工作；"
    "漫野Flora花花发布了花艺相关内容并提示可提前预定。"
)


class VLMServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.image = Path(self._tmp.name) / "shot.jpg"
        Image.new("RGB", (200, 400), (10, 20, 30)).save(self.image)
        self.prompt = Path(self._tmp.name) / "prompt.md"
        self.prompt.write_text(
            "{{OCR_TEXT}}\n行数={{OCR_LINES}}", encoding="utf-8"
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _service(self, server: FakeServer, **kwargs) -> VLMService:
        return VLMService(
            server.base_url,
            "qwen3-vl-8b-local:latest",
            max_retries=0,
            scale=kwargs.pop("scale", 0.5),
            prompt_path=self.prompt,
            **kwargs,
        )

    def test_analyze_sends_image_and_full_ocr(self) -> None:
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: (openai_vlm_payload(PARAGRAPH), 200)}) as server:
            service = self._service(server)
            ocr = OCRResult(
                text="习嘉琪\n第三批CCF科普教育场所（合作伙伴）名单发布\n13分钟前",
                lines=[
                    OCRLine("习嘉琪", 0.99),
                    OCRLine("第三批CCF科普教育场所（合作伙伴）名单发布", 0.97),
                    OCRLine("13分钟前", 0.95),
                ],
            )
            result = service.analyze(self.image, ocr, image_id="shot", image_name="shot.jpg")

            self.assertEqual(result.text, PARAGRAPH)
            self.assertNotIn("\n", result.text, "输出必须是单段文本")
            self.assertTrue(result.within_limit())
            self.assertEqual(result.output_tokens, 150)
            self.assertFalse(result.repaired)

            body = json.loads(server.calls_to("/v1/chat/completions")[0]["body"])
            self.assertEqual(body["model"], "qwen3-vl-8b-local:latest")
            self.assertEqual(body["stream"], False)
            self.assertEqual(body["max_tokens"], MAX_OUTPUT_TOKENS)

            user_message = body["messages"][-1]["content"]
            prompt = user_message[0]["text"]
            self.assertIn("习嘉琪", prompt)
            self.assertIn("第三批CCF科普教育场所", prompt)
            self.assertIn("行数=3", prompt)
            self.assertNotIn("{{", prompt, "所有占位符都必须被替换")
            self.assertNotIn("{{OCR_TEXT}}", prompt)

            raw = base64.b64decode(user_message[1]["image_url"]["url"].split(",", 1)[1])
            sent = Image.open(io.BytesIO(raw))
            self.assertEqual(sent.size, (100, 200), "VLM 收到的图片必须是分辨率减半后的")

    def test_plain_text_ocr_accepted(self) -> None:
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: (openai_vlm_payload(PARAGRAPH), 200)}) as server:
            result = self._service(server).analyze(self.image, "纯文本 OCR 结果")
            content = json.loads(server.calls_to("/v1/chat/completions")[0]["body"])["messages"][-1]["content"][0]["text"]
            self.assertIn("纯文本 OCR 结果", content)
            self.assertTrue(result.text)

    def test_markdown_and_preamble_are_cleaned(self) -> None:
        messy = (
            "好的，以下是分析结果：\n"
            "# 图片语义描述\n"
            "- **场景**：微信聊天界面\n"
            "- **内容**：张三询问李四明天是否开会，李四回复下午三点可以参加。\n"
            "2. 双方确认了会议地点。\n"
        )
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: (openai_vlm_payload(messy), 200)}) as server:
            result = self._service(server).analyze(self.image, "")
            self.assertNotIn("#", result.text)
            self.assertNotIn("- ", result.text)
            self.assertNotIn("\n", result.text)
            self.assertFalse(result.text.startswith("以下是"))
            self.assertIn("张三询问李四", result.text)
            self.assertIn("双方确认了会议地点", result.text)

    def test_overlong_output_triggers_compression(self) -> None:
        calls = {"count": 0}

        def route(body, headers):
            calls["count"] += 1
            if calls["count"] == 1:
                return openai_vlm_payload("很长的描述。" * 60, done_reason="length", eval_count=300), 200
            return openai_vlm_payload(PARAGRAPH, eval_count=160), 200

        with FakeServer({("POST", "/v1/chat/completions"): route}) as server:
            result = self._service(server).analyze(self.image, "一些 OCR 文字")
            self.assertEqual(calls["count"], 2, "超长时必须追加一次压缩调用")
            self.assertTrue(result.repaired)
            self.assertEqual(result.text, PARAGRAPH)
            self.assertTrue(result.within_limit())

            second = json.loads(server.calls_to("/v1/chat/completions")[1]["body"])
            roles = [msg["role"] for msg in second["messages"]]
            self.assertEqual(roles, ["system", "user", "assistant", "user"])
            self.assertIn("压缩", second["messages"][-1]["content"])

    def test_compression_can_be_disabled(self) -> None:
        long_text = "很长的描述。" * 60
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: (openai_vlm_payload(long_text, done_reason="length", eval_count=340), 200)}) as server:
            result = self._service(server, repair_overlong=False).analyze(self.image, "")
            self.assertFalse(result.repaired)
            self.assertFalse(result.within_limit())

    def test_empty_content_raises(self) -> None:
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: (openai_vlm_payload("   "), 200)}) as server:
            with self.assertRaises(VLMError):
                self._service(server).analyze(self.image, "")

    def test_http_error_raises(self) -> None:
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: ({"error": "model not found"}, 404)}) as server:
            with self.assertRaises(VLMError):
                self._service(server).analyze(self.image, "")

    def test_ensure_model(self) -> None:
        tags = {"data": [{"id": "qwen3-vl-8b-local:latest"}, {"id": "other:latest"}]}
        with FakeServer({("GET", "/v1/models"): lambda body, headers: (tags, 200)}) as server:
            service = self._service(server)
            service.ensure_model()
            self.assertIn("qwen3-vl-8b-local:latest", service.list_models())

        tags = {"data": [{"id": "other:latest"}]}
        with FakeServer({("GET", "/v1/models"): lambda body, headers: (tags, 200)}) as server:
            with self.assertRaises(VLMError):
                self._service(server).ensure_model()

    def test_single_paragraph_helper(self) -> None:
        with FakeServer({("POST", "/v1/chat/completions"): lambda body, headers: (openai_vlm_payload(PARAGRAPH), 200)}) as server:
            result = self._service(server).analyze(self.image, "")
            self.assertTrue(result.is_single_paragraph())

    def test_lock_screen_status_bar_is_removed(self) -> None:
        text = (
            "这是一张手机锁屏界面截图，显示时间为 07:21，日期为 10 月 27 日星期二，"
            "电量为 98%，免打扰模式已开启，来电和通知已静音。"
        )
        self.assertEqual(sanitize_system_ui(text), "这是一张手机锁屏界面截图。")

    def test_lock_screen_keeps_notification_content(self) -> None:
        text = "这是一张手机锁屏界面截图。收到 3 条微信消息，最新一条来自张三，内容是“晚上一起吃饭吗”。"
        self.assertEqual(sanitize_system_ui(text), text)

    def test_non_system_description_is_untouched(self) -> None:
        text = "这是一张微信聊天截图，张三询问李四明天是否有时间开会。"
        self.assertEqual(sanitize_system_ui(text), text)


if __name__ == "__main__":
    unittest.main()
