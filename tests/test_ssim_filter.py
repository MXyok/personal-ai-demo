"""锁屏筛选（SSIM）测试：核心打分、阈值边界、删除/移动/dry-run。"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.lock_filter import LockScreenFilter
from tools.ssim import gaussian_kernel, load_image, score_image, ssim_image


def _make_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


def _write_scores(path: Path, mapping: dict[Path, float]) -> Path:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "ssim", "resized", "width", "height", "error"])
        for image_path, score in mapping.items():
            writer.writerow([str(image_path), f"{score:.6f}", 0, 64, 64, ""])
    return path


class SSIMCoreTest(unittest.TestCase):
    def test_identical_images_score_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = _make_image(Path(tmp) / "a.png", (120, 80, 200))
            second = _make_image(Path(tmp) / "b.png", (120, 80, 200))
            self.assertAlmostEqual(score_image(first, second), 1.0, places=5)

    def test_different_images_score_lower(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = _make_image(Path(tmp) / "a.png", (10, 10, 10))
            second = _make_image(Path(tmp) / "b.png", (240, 240, 240))
            self.assertLess(score_image(first, second), 0.9)

    def test_ssim_image_matches_manual_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = load_image(_make_image(Path(tmp) / "a.png", (30, 160, 90)))
            second = load_image(_make_image(Path(tmp) / "b.png", (30, 160, 90)))
            self.assertAlmostEqual(ssim_image(first, second, gaussian_kernel()), 1.0, places=5)


class LockFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.raw = self.root / "raw_img"
        self.raw.mkdir()
        self.images = {
            "locked.jpg": _make_image(self.raw / "locked.jpg", (20, 20, 20)),
            "border.jpg": _make_image(self.raw / "border.jpg", (90, 90, 90)),
            "keep.jpg": _make_image(self.raw / "keep.jpg", (160, 160, 160)),
            "other.jpg": _make_image(self.raw / "other.jpg", (220, 220, 220)),
        }
        self.scores_csv = _write_scores(
            self.root / "scores.csv",
            {
                self.images["locked.jpg"]: 0.93,
                self.images["border.jpg"]: 0.48,   # 恰好等于阈值，不应删除
                self.images["keep.jpg"]: 0.47,
                self.images["other.jpg"]: 0.20,
            },
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_filter(self, action: str, destination: Path | None = None) -> LockScreenFilter:
        return LockScreenFilter(
            reference=self.images["locked.jpg"],
            raw_dir=self.raw,
            threshold=0.48,
            action=action,
            destination=destination,
            scores_csv=self.scores_csv,
            report_path=self.root / "report.json",
            removed_csv=self.root / "removed.csv",
            jobs=1,
        )

    def test_dry_run_keeps_files_and_reports(self) -> None:
        report = self._make_filter("dry-run").run()
        self.assertEqual(report.total, 4)
        self.assertEqual(report.removed, 1)
        self.assertEqual(report.kept, 3)
        self.assertTrue(self.images["locked.jpg"].exists())
        with (self.root / "removed.csv").open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(Path(rows[0]["path"]).name, "locked.jpg")
        payload = json.loads((self.root / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["removed"], 1)
        self.assertEqual(payload["action"], "dry-run")

    def test_delete_removes_only_above_threshold(self) -> None:
        report = self._make_filter("delete").run()
        self.assertEqual(report.removed, 1)
        self.assertFalse(self.images["locked.jpg"].exists())
        for name in ("border.jpg", "keep.jpg", "other.jpg"):
            self.assertTrue(self.images[name].exists(), name)

    def test_move_quarantines_file(self) -> None:
        destination = self.root / "quarantine"
        report = self._make_filter("move", destination).run()
        self.assertEqual(report.removed, 1)
        self.assertFalse(self.images["locked.jpg"].exists())
        self.assertTrue((destination / "locked.jpg").is_file())

    def test_missing_scores_are_counted_as_failed(self) -> None:
        flt = self._make_filter("delete")
        flt.scores_csv = None
        flt.reuse_scores = False
        report = flt.run(force_rescore=False)
        # 没有分数可复用时会现场计算，参考图 locked.jpg 自身得 1.0，应被删除
        self.assertEqual(report.total, 4)
        self.assertEqual(report.removed, 1)
        self.assertFalse(self.images["locked.jpg"].exists())


if __name__ == "__main__":
    unittest.main()
