"""v2 网页端：页面、状态、提问任务与图片接口测试。"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from episodic_memory.orchestration import AskResult
from episodic_memory.web import create_app
from tests.episodic_helpers import make_config


class _FakeEmbedding:
    available = False


class _FakeRepo:
    def __init__(self, image: Path) -> None:
        self.image = image

    def get_screenshot(self, screenshot_id: str):
        return {"screenshot_id": screenshot_id, "image_path": str(self.image),
                "captured_at": "2026-11-10T10:00:00+08:00"}

    def get_understanding(self, screenshot_id: str):
        return {"app_name": "WeChat", "content_summary": "测试截图"}

    def event_screenshots(self, event_id: str):
        return []


class _FakeOrchestrator:
    def __init__(self, image: Path) -> None:
        self.embedding = _FakeEmbedding()
        self.repo = _FakeRepo(image)
        self.closed = False

    def status(self):
        return {"screenshots": {"COMPLETED": 2},
                "index": {"fts_documents": 2, "vectors": 2}, "db": "test"}

    def ask(self, question: str, max_rounds: int | None = None) -> AskResult:
        return AskResult(query_id="q-test", question=question,
                         answer="2026-11-10 上午查看了微信 [S:abc123]。",
                         sufficient=True, gaps=[], events=[], rounds=[], hits=[],
                         elapsed_s=0.2, calls={"calls": 1})

    def close(self) -> None:
        self.closed = True


class WebAppTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        self.image = self.root / "shot.jpg"
        Image.new("RGB", (90, 180), (10, 20, 30)).save(self.image)
        self.app = create_app(self.config, orchestrator=_FakeOrchestrator(self.image),
                              warmup=False)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        self._tmp.cleanup()

    def test_index_and_status(self) -> None:
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("情景记忆", page.text)
        status = self.client.get("/api/status").json()
        self.assertEqual(status["screenshots"]["COMPLETED"], 2)
        self.assertEqual(status["index"]["fts_documents"], 2)
        self.assertEqual(status["warmup"], "pending")

    def test_ask_job_and_poll(self) -> None:
        response = self.client.post("/api/ask", json={"question": "我上午做了什么？",
                                                      "max_rounds": 2})
        self.assertEqual(response.status_code, 200)
        job_id = response.json()["job_id"]
        payload = None
        for _ in range(100):
            payload = self.client.get(f"/api/jobs/{job_id}").json()
            if payload["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        self.assertEqual(payload["status"], "done")
        self.assertIn("[S:abc123]", payload["result"]["answer"])
        self.assertEqual(payload["result"]["question"], "我上午做了什么？")

    def test_shot_image_and_thumb(self) -> None:
        image = self.client.get("/api/shot/s-1/image")
        self.assertEqual(image.status_code, 200)
        self.assertTrue(image.headers["content-type"].startswith("image/jpeg"))
        thumb = self.client.get("/api/shot/s-1/thumb")
        self.assertEqual(thumb.status_code, 200)
        self.assertTrue(thumb.content)

    def test_unknown_job_and_bad_question(self) -> None:
        self.assertEqual(self.client.get("/api/jobs/nope").status_code, 404)
        self.assertEqual(self.client.post("/api/ask", json={"question": "x"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
