"""Test 2：OCR 调用接口测试（请求格式、缩放、解析、重试、异常）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tests._fake import FakeServer, ocr_payload
from tools.ocr import OCRError, OCRService


class OCRServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.image = Path(self._tmp.name) / "shot.jpg"
        Image.new("RGB", (200, 400), (30, 60, 90)).save(self.image)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_recognize_parses_payload_and_halves_resolution(self) -> None:
        payload = ocr_payload("第一行文字\n第二行 123", width=100, height=200)
        with FakeServer({("POST", "/ocr"): lambda body, headers: (payload, 200)}) as server:
            service = OCRService(server.base_url, scale=0.5, max_retries=0)
            result = service.recognize(self.image)

            self.assertEqual(result.text, "第一行文字\n第二行 123")
            self.assertEqual(result.line_count, 2)
            self.assertEqual(result.lines[0].text, "第一行文字")
            self.assertAlmostEqual(result.lines[0].score or 0, 0.95, places=3)
            self.assertEqual(result.lines[0].bbox, [10, 10, 90, 26])
            self.assertEqual(result.sent.size, (100, 200), "发送前必须把 200×400 缩到 100×200")
            self.assertEqual(result.sent.original_size, (200, 400))
            self.assertLess(result.sent.scale, 1.0)

            calls = server.calls_to("/ocr")
            self.assertEqual(len(calls), 1)
            self.assertIn(b'filename="shot.jpg"', calls[0]["body"])
            self.assertIn(b"include_polygons", calls[0]["body"])
            self.assertIn("multipart/form-data", calls[0]["headers"].get("Content-Type", ""))

    def test_recognize_text_helper(self) -> None:
        payload = ocr_payload("只有一行")
        with FakeServer({("POST", "/ocr"): lambda body, headers: (payload, 200)}) as server:
            service = OCRService(server.base_url, scale=1.0, max_retries=0)
            self.assertEqual(service.recognize_text(self.image), "只有一行")
            self.assertEqual(service.recognize(self.image).sent.size, (200, 400))

    def test_retry_then_success(self) -> None:
        attempts = {"count": 0}
        payload = ocr_payload("重试成功")

        def route(body, headers):
            attempts["count"] += 1
            if attempts["count"] < 3:
                return {"detail": "temporary"}, 500
            return payload, 200

        with FakeServer({("POST", "/ocr"): route}) as server:
            service = OCRService(server.base_url, max_retries=2, backoff=0.01)
            result = service.recognize(self.image)
            self.assertEqual(result.text, "重试成功")
            self.assertEqual(attempts["count"], 3)

    def test_raises_after_retries_exhausted(self) -> None:
        with FakeServer({("POST", "/ocr"): lambda body, headers: ({"detail": "boom"}, 500)}) as server:
            service = OCRService(server.base_url, max_retries=1, backoff=0.01)
            with self.assertRaises(OCRError):
                service.recognize(self.image)

    def test_raises_on_success_false(self) -> None:
        with FakeServer({("POST", "/ocr"): lambda body, headers: ({"success": False, "detail": "bad"}, 200)}) as server:
            service = OCRService(server.base_url, max_retries=0)
            with self.assertRaises(OCRError):
                service.recognize(self.image)

    def test_missing_file_raises_ocr_error(self) -> None:
        service = OCRService("http://127.0.0.1:1", max_retries=0)
        with self.assertRaises(OCRError):
            service.recognize(Path(self._tmp.name) / "missing.jpg")

    def test_health(self) -> None:
        health = {"status": "ok", "ready": True, "model": {"rec": "PP-OCRv5_server_rec"}}
        with FakeServer({("GET", "/health"): lambda body, headers: (health, 200)}) as server:
            service = OCRService(server.base_url, max_retries=0)
            self.assertTrue(service.health()["ready"])


if __name__ == "__main__":
    unittest.main()
