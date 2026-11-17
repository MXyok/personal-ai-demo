"""Test 4/5/6：两阶段调度、阶段隔离、断点续跑、异常处理。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from src.config import Settings
from src.pipeline import Pipeline
from tools.ocr import OCRError, OCRLine, OCRResult
from tools.vlm import VLMError, VLMResult


class FakeOCREngine:
    """假的 OCR 适配器（不访问网络），记录调用顺序。"""

    def __init__(self, fail_names: tuple[str, ...] = ()) -> None:
        self.calls: list[str] = []
        self.fail_names = set(fail_names)

    def extract(self, record) -> OCRResult:
        self.calls.append(record.rel_path)
        if record.name in self.fail_names:
            raise OCRError("模拟 OCR 服务失败")
        return OCRResult(
            text=f"文字-{record.stem}",
            lines=[OCRLine(f"文字-{record.stem}", 0.99)],
            source=str(record.path),
        )

    def render_markdown(self, record, result: OCRResult) -> str:
        return (
            "# OCR Extraction Result\n\n"
            "## Image Information\n\n"
            f"- Image ID: `{record.stem}`\n\n"
            "## Complete OCR Text\n\n"
            f"{result.text}\n\n"
            "## Text Blocks\n\n"
            f"0001 | {result.text}\n\n"
            "## OCR Issues\n\n"
            "- 无\n"
        )


class FakeVLMEngine:
    """假的 VLM 适配器，同时校验“进入 VLM 阶段时全部 OCR 已完成”。"""

    def __init__(self, pipeline: Pipeline, fail_names: tuple[str, ...] = ()) -> None:
        self.pipeline = pipeline
        self.calls: list[str] = []
        self.fail_names = set(fail_names)
        self.ocr_missing_at_call: list[str] = []

    def analyze(self, record, ocr_text: str, **kwargs) -> VLMResult:
        self.calls.append(record.rel_path)
        if not self.pipeline.ocr_path(record).is_file():
            self.ocr_missing_at_call.append(record.rel_path)
        if record.name in self.fail_names:
            raise VLMError("模拟 VLM 服务失败")
        return VLMResult(
            text=(
                f"这是一张测试截图。{record.stem} 展示了一段可检索的语义内容，"
                f"OCR 关键文字为：{ocr_text}。"
            ),
            model="fake-vlm",
            output_tokens=42,
            done_reason="stop",
        )

    def render(self, record, result: VLMResult, ocr_rel: str = "") -> str:
        return result.text + f"\n<!-- ocr: {ocr_rel} -->\n"

    def quality_notes(self, result: VLMResult) -> list[str]:
        return []


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        raw = self.root / "raw_img"
        raw.mkdir(parents=True)
        for name, size in (("s1.jpg", (120, 240)), ("s2.jpg", (130, 260)), ("s3.jpg", (140, 280))):
            Image.new("RGB", size, (5, 10, 15)).save(raw / name)

        config = {
            "paths": {
                "raw_img": "raw_img",
                "ocr_result": "ocr_result",
                "vlm_result": "vlm_result",
                "manifest": "manifest.jsonl",
                "log": "logs/process.log",
                "prompt": "prompt.md",
            },
            "ocr": {"endpoint": "http://127.0.0.1:1", "scale": 1.0, "max_retries": 0, "timeout": 5},
            "vlm": {"endpoint": "http://127.0.0.1:1", "scale": 0.5, "max_retries": 0, "timeout": 5},
            "pipeline": {"progress": "log", "resume": True},
        }
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        self.settings = Settings.load(self.config_path, root=self.root)
        (self.root / "prompt.md").write_text("{{OCR_TEXT}}", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _pipeline(self) -> tuple[Pipeline, FakeOCREngine, FakeVLMEngine]:
        pipeline = Pipeline(self.settings, stream=io.StringIO())
        pipeline.scan()
        ocr = FakeOCREngine()
        vlm = FakeVLMEngine(pipeline)
        pipeline.ocr_engine = ocr
        pipeline.vlm_engine = vlm
        return pipeline, ocr, vlm

    def test_all_stage_runs_ocr_before_vlm_and_writes_files(self) -> None:
        pipeline, ocr, vlm = self._pipeline()
        results = pipeline.run(stage="all")

        self.assertEqual(ocr.calls, ["s1.jpg", "s2.jpg", "s3.jpg"])
        self.assertEqual(vlm.calls, ["s1.jpg", "s2.jpg", "s3.jpg"])
        self.assertEqual(vlm.ocr_missing_at_call, [], "VLM 阶段启动时所有 OCR 结果必须已存在")
        self.assertEqual(results["ocr"].ok, 3)
        self.assertEqual(results["vlm"].ok, 3)

        for name in ("s1", "s2", "s3"):
            ocr_file = self.root / "ocr_result" / f"{name}.md"
            vlm_file = self.root / "vlm_result" / f"{name}.md"
            self.assertTrue(ocr_file.is_file())
            self.assertTrue(vlm_file.is_file())
            self.assertIn("Complete OCR Text", ocr_file.read_text(encoding="utf-8"))
            self.assertIn("语义内容", vlm_file.read_text(encoding="utf-8"))

        manifest_lines = (self.root / "manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [json.loads(line) for line in manifest_lines]
        self.assertEqual(len(entries), 3, "compact 后每张图片一行状态记录")
        self.assertTrue(all(entry["ocr_status"] == "ok" and entry["vlm_status"] == "ok" for entry in entries))

    def test_resume_skips_finished_images(self) -> None:
        pipeline, _, _ = self._pipeline()
        pipeline.run(stage="all")

        pipeline2, ocr2, vlm2 = self._pipeline()
        results = pipeline2.run(stage="all")
        self.assertEqual(ocr2.calls, [], "已完成 OCR 的图片不应重复处理")
        self.assertEqual(vlm2.calls, [], "已完成 VLM 的图片不应重复处理")
        self.assertEqual(results["ocr"].skipped, 3)
        self.assertEqual(results["vlm"].skipped, 3)
        self.assertEqual(results["final_validate"].ok, 3)

    def test_changed_image_is_reprocessed(self) -> None:
        pipeline, _, _ = self._pipeline()
        pipeline.run(stage="all")

        Image.new("RGB", (150, 300), (200, 1, 1)).save(self.root / "raw_img" / "s2.jpg")
        pipeline2, ocr2, vlm2 = self._pipeline()
        results = pipeline2.run(stage="all")
        self.assertEqual(ocr2.calls, ["s2.jpg"], "原图变化的图片必须重新 OCR")
        self.assertEqual(vlm2.calls, ["s2.jpg"], "原图变化的图片必须重新 VLM")
        self.assertEqual(results["ocr"].skipped, 2)
        self.assertEqual(results["vlm"].skipped, 2)

    def test_ocr_failure_does_not_stop_batch_and_vlm_skips_it(self) -> None:
        pipeline = Pipeline(self.settings, stream=io.StringIO())
        pipeline.scan()
        ocr = FakeOCREngine(fail_names=("s2.jpg",))
        vlm = FakeVLMEngine(pipeline)
        pipeline.ocr_engine = ocr
        pipeline.vlm_engine = vlm

        results = pipeline.run(stage="all")
        self.assertEqual(results["ocr"].ok, 2)
        self.assertEqual(results["ocr"].failed, 1)
        self.assertNotIn("s2.jpg", vlm.calls, "OCR 失败的图片必须跳过 VLM")
        self.assertEqual(results["vlm"].skipped, 1)

        entries = {json.loads(line)["rel_path"]: json.loads(line)
                   for line in (self.root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()}
        self.assertEqual(entries["s2.jpg"]["ocr_status"], "failed")
        self.assertTrue(entries["s2.jpg"]["ocr_error"])

    def test_vlm_failure_is_recorded_and_batch_continues(self) -> None:
        pipeline = Pipeline(self.settings, stream=io.StringIO())
        pipeline.scan()
        pipeline.ocr_engine = FakeOCREngine()
        pipeline.vlm_engine = FakeVLMEngine(pipeline, fail_names=("s1.jpg",))
        results = pipeline.run(stage="all")

        self.assertEqual(results["vlm"].ok, 2)
        self.assertEqual(results["vlm"].failed, 1)
        entries = {json.loads(line)["rel_path"]: json.loads(line)
                   for line in (self.root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()}
        self.assertEqual(entries["s1.jpg"]["vlm_status"], "failed")
        self.assertTrue(entries["s1.jpg"]["vlm_error"])
        self.assertFalse((self.root / "vlm_result" / "s1.md").exists())

    def test_vlm_stage_refuses_to_start_without_complete_ocr(self) -> None:
        pipeline, _, _ = self._pipeline()
        with self.assertRaises(SystemExit):
            pipeline.run(stage="vlm")

    def test_vlm_stage_runs_after_ocr_stage_in_separate_invocations(self) -> None:
        pipeline, ocr, _ = self._pipeline()
        pipeline.run(stage="ocr")
        self.assertEqual(len(ocr.calls), 3)

        pipeline2, ocr2, vlm2 = self._pipeline()
        results = pipeline2.run(stage="vlm")
        self.assertEqual(ocr2.calls, [])
        self.assertEqual(len(vlm2.calls), 3)
        self.assertEqual(results["vlm"].ok, 3)

    def test_force_backs_up_existing_results(self) -> None:
        pipeline, _, _ = self._pipeline()
        pipeline.run(stage="all")

        pipeline2, ocr2, _ = self._pipeline()
        pipeline2.run(stage="all", force=True)
        self.assertEqual(len(ocr2.calls), 3, "--force 时全部重新 OCR")
        backups = list((self.root / "data").glob("backup_*"))
        self.assertTrue(backups, "强制重跑前必须有备份")

    def test_validate_reports_missing_results(self) -> None:
        pipeline, _, _ = self._pipeline()
        pipeline.run(stage="ocr")
        (self.root / "vlm_result").mkdir(exist_ok=True)
        report = pipeline.validate_final()
        self.assertEqual(report.total, 3)
        self.assertEqual(report.ok, 0)
        self.assertTrue(any("缺 VLM 结果" in item for item in report.problems))


if __name__ == "__main__":
    unittest.main()
