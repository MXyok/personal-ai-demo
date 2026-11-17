"""Test 1：目录扫描测试（递归、排序、字段、损坏文件容错）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.scanner import scan_images, summarize
from src.utils import parse_capture_time


def _make_image(path: Path, size=(120, 240), color=(20, 40, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class ScannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "raw_img"
        _make_image(self.root / "b.jpg", (100, 200))
        _make_image(self.root / "a.png", (110, 210))
        _make_image(self.root / "sub" / "c.webp", (120, 220))
        _make_image(self.root / "sub" / "deep" / "d.bmp", (130, 230))
        (self.root / "note.txt").write_text("not an image", encoding="utf-8")
        (self.root / "broken.jpg").write_bytes(b"not a real jpeg")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_recursive_scan(self) -> None:
        records = scan_images(self.root, recursive=True)
        names = [record.rel_path for record in records]
        self.assertEqual(names, sorted(names), "清单必须按相对路径稳定排序")
        self.assertIn("a.png", names)
        self.assertIn("sub/c.webp", names)
        self.assertIn("sub/deep/d.bmp", names)
        self.assertEqual(len(records), 5, "4 张正常图片 + 1 张损坏图片，txt 应被忽略")

    def test_non_recursive_scan(self) -> None:
        records = scan_images(self.root, recursive=False)
        self.assertEqual({record.rel_path for record in records}, {"a.png", "b.jpg", "broken.jpg"})

    def test_metadata_fields(self) -> None:
        records = {record.rel_path: record for record in scan_images(self.root)}
        png = records["a.png"]
        self.assertEqual((png.width, png.height), (110, 210))
        self.assertEqual(png.image_format, "png")
        self.assertGreater(png.size_bytes, 0)
        self.assertTrue(png.sha256)
        self.assertTrue(png.readable)
        self.assertEqual(png.size_text, "110×210")

    def test_broken_image_is_reported_not_fatal(self) -> None:
        records = {record.rel_path: record for record in scan_images(self.root)}
        broken = records["broken.jpg"]
        self.assertFalse(broken.readable)
        self.assertTrue(broken.error)
        self.assertIsNone(broken.width)
        self.assertIn("损坏", summarize(list(records.values())))

    def test_hash_is_stable_and_content_based(self) -> None:
        first = {record.rel_path: record for record in scan_images(self.root)}
        second = {record.rel_path: record for record in scan_images(self.root)}
        self.assertEqual(first["a.png"].sha256, second["a.png"].sha256)

    def test_parse_capture_time(self) -> None:
        self.assertEqual(parse_capture_time("20261027_1714_10.jpg"), "2026-10-27 17:14:10")
        self.assertEqual(parse_capture_time("20261027_1707.jpg"), "2026-10-27 17:07:00")
        self.assertEqual(parse_capture_time("screenshot_20261109_200001.png"), "2026-11-09 20:00:01")
        self.assertEqual(parse_capture_time("random.jpg"), "未提供")


if __name__ == "__main__":
    unittest.main()
