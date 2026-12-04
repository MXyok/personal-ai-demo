"""多进程并发 OCR / VLM：同一服务地址、进程池并发、父进程统一落盘。"""

from __future__ import annotations

import io
import tempfile
import threading
import time
import unittest
from pathlib import Path

import yaml
from PIL import Image

from src.config import Settings
from src.pipeline import Pipeline
from tests._fake import FakeServer, ocr_payload, openai_vlm_payload

PARAGRAPH = (
    "这是一张测试截图，画面展示了聊天列表与一篇公众号文章。"
    "用户先查看了未读消息，随后打开了关于社区供暖运行与落叶清运的通知，"
    "并在文章底部停留了较长时间，最后返回主屏幕。"
)


class _Probe:
    """记录同一时刻的并发请求数，证明请求确实并发发出且只打一个地址。"""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.total = 0

    def _enter(self) -> None:
        with self.lock:
            self.total += 1
            self.active += 1
            self.peak = max(self.peak, self.active)

    def _leave(self) -> None:
        with self.lock:
            self.active -= 1

    def handle(self, payload: dict):
        def route(body: bytes, headers: dict):
            self._enter()
            try:
                time.sleep(self.delay)
                return payload, 200
            finally:
                self._leave()

        return route


class ParallelPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        raw = self.root / "raw_img"
        raw.mkdir(parents=True)
        self.names = []
        for index in range(6):
            name = f"shot_{index}.jpg"
            Image.new("RGB", (90, 180), (index * 10, 20, 30)).save(raw / name)
            self.names.append(name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _settings(self, base_url: str, jobs: int) -> Settings:
        config = {
            "paths": {
                "raw_img": "raw_img",
                "ocr_result": "ocr_result",
                "vlm_result": "vlm_result",
                "manifest": "manifest.jsonl",
                "log": "logs/process.log",
                "prompt": "prompt.md",
            },
            "ocr": {
                "endpoint": base_url,
                "scale": 1.0,
                "max_retries": 0,
                "timeout": 10,
                "max_concurrency": jobs,
            },
            "vlm": {
                "endpoint": base_url,
                "model": "qwen3-vl-8b-local:latest",
                "scale": 0.5,
                "max_retries": 0,
                "timeout": 10,
                "num_predict": 300,
                "max_concurrency": jobs,
            },
            "pipeline": {"progress": "log", "resume": True},
            "output": {"language": "zh-CN", "format": "plain_text", "comment_footer": False},
        }
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        (self.root / "prompt.md").write_text("{{OCR_TEXT}}", encoding="utf-8")
        return Settings.load(config_path, root=self.root)

    def test_ocr_and_vlm_run_in_parallel_against_one_endpoint(self) -> None:
        ocr_probe = _Probe(0.2)
        vlm_probe = _Probe(0.2)
        routes = {
            ("POST", "/ocr"): ocr_probe.handle(ocr_payload("测试文字")),
            ("POST", "/v1/chat/completions"): vlm_probe.handle(openai_vlm_payload(PARAGRAPH)),
        }
        with FakeServer(routes) as server:
            settings = self._settings(server.base_url, jobs=3)
            pipeline = Pipeline(settings, stream=io.StringIO())
            pipeline.scan()

            ocr_report = pipeline.run_ocr_stage()
            self.assertEqual(ocr_report.total, 6)
            self.assertEqual(ocr_report.ok, 6, ocr_report.problems)
            self.assertEqual(ocr_report.failed, 0)
            self.assertGreaterEqual(ocr_probe.peak, 2, "OCR 请求没有并发执行")
            self.assertEqual(len(server.calls_to("/ocr")), 6)
            for name in self.names:
                self.assertTrue((self.root / "ocr_result" / name.replace(".jpg", ".md")).is_file())

            vlm_report = pipeline.run_vlm_stage()
            self.assertEqual(vlm_report.total, 6)
            self.assertEqual(vlm_report.ok, 6, vlm_report.problems)
            self.assertEqual(vlm_report.failed, 0)
            self.assertGreaterEqual(vlm_probe.peak, 2, "VLM 请求没有并发执行")
            self.assertEqual(len(server.calls_to("/v1/chat/completions")), 6)
            for name in self.names:
                result = self.root / "vlm_result" / name.replace(".jpg", ".md")
                self.assertTrue(result.is_file())
                self.assertEqual(result.read_text(encoding="utf-8").strip(), PARAGRAPH)

            # 所有并发请求都发往同一个地址（FakeServer 只有一个监听地址）。
            self.assertTrue(server.base_url.startswith("http://127.0.0.1:"))
            self.assertEqual(
                settings.get("ocr.endpoint"), server.base_url, "OCR 进程池不得改用其它服务地址"
            )
            self.assertEqual(
                settings.get("vlm.endpoint"), server.base_url, "VLM 进程池不得改用其它服务地址"
            )

    def test_injected_engine_keeps_serial_path(self) -> None:
        """注入的引擎可能不可序列化（测试/自定义实现），必须退回串行而不报错。"""
        from tests.test_pipeline import FakeOCREngine, FakeVLMEngine

        with FakeServer({}) as server:
            settings = self._settings(server.base_url, jobs=4)
            pipeline = Pipeline(settings, stream=io.StringIO())
            pipeline.scan()
            ocr = FakeOCREngine()
            vlm = FakeVLMEngine(pipeline)
            pipeline.ocr_engine = ocr
            pipeline.vlm_engine = vlm

            pipeline.run_ocr_stage()
            pipeline.run_vlm_stage()

            self.assertEqual(len(ocr.calls), 6)
            self.assertEqual(len(vlm.calls), 6)
            self.assertEqual(server.calls, [], "串行假引擎不应发起 HTTP 请求")


if __name__ == "__main__":
    unittest.main()
