"""上下文证据：列表入口、返回列表、内容续接和已发气泡。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from src.config import Settings
from tools.event_context import (
    _enforce_budget,
    content_resumption,
    entry_correspondence,
    frame_brief,
    outgoing_message_evidence,
    return_to_list,
)


def row(**kwargs):
    base = {
        "frame_id": "f1", "seq": 1, "capture_time": "2026-11-10T09:00:00+00:00",
        "description_text": "", "ocr_text": "", "sha256": "a" * 64,
        "input_metadata_json": json.dumps({"capture_time_original": "2026-11-10T09:00:00+08:00"}),
        "source_path": "shots/f1.jpg",
    }
    base.update(kwargs)
    return base


class ContextEvidenceTests(unittest.TestCase):
    def test_entry_correspondence_only_for_list_to_detail(self):
        prev = row(ocr_text="发现\n推荐\n小狗行为纠正\nAlisa\n多条动态",
                   description_text="发现页，多条用户动态")
        cur = row(seq=2, osc_text="", ocr_text="Alisa（养狗版）\n小狗行为纠正\n关注",
                  description_text="用户 Alisa 的动态详情")
        hint = entry_correspondence(prev, cur)
        self.assertIsNotNone(hint)
        self.assertIn("小狗行为纠正", hint["matched_terms"])
        # 当前帧仍是列表时不提示入口→详情。
        cur_list = row(seq=2, ocr_text="发现\n多条动态\n推荐", description_text="发现页多条")
        self.assertIsNone(entry_correspondence(prev, cur_list))

    def test_return_to_list_requires_strong_list_evidence(self):
        prev = row(ocr_text="详情页\n正文", description_text="文章详情")
        cur = row(seq=2, ocr_text="发现\n多条用户动态\n推荐", description_text="发现页，多条")
        hint = return_to_list(prev, cur)
        self.assertIsNotNone(hint)
        self.assertEqual(hint["suggested_start_frame_id"], "f1")
        # 普通底部“发现”导航不等于列表。
        cur_nav = row(seq=2, ocr_text="图文详情\n发现", description_text="图文动态")
        self.assertIsNone(return_to_list(prev, cur_nav))

    def test_frame_brief_includes_bounded_ocr_lines(self):
        text = "\n".join(f"第{i}行" for i in range(30))
        brief = frame_brief(row(ocr_text=text))
        self.assertEqual(len(brief["ocr_lines"]), 12)
        self.assertEqual(brief["ocr_lines"][0], "第0行")

    def test_outgoing_bubble_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ocr").mkdir()
            prev_img = root / "prev.jpg"
            cur_img = root / "cur.jpg"
            Image.new("RGB", (200, 400), (235, 235, 235)).save(prev_img)
            im = Image.new("RGB", (200, 400), (235, 235, 235))
            ImageDraw.Draw(im).rectangle((85, 145, 185, 175), fill=(149, 236, 105))
            im.save(cur_img)
            prev_ocr = root / "ocr/prev.md"
            cur_ocr = root / "ocr/cur.md"
            prev_ocr.write_text(
                "## Complete OCR Text\n\n发送\nOKOK\n\n## Text Blocks\n\n"
                "0001 | [x=20,y=300,75×20] | score=0.999 发送\n"
                "0002 | [x=20,y=300,75×20] | score=0.999 OKOK\n", encoding="utf-8")
            cur_ocr.write_text(
                "## Complete OCR Text\n\n发送\nOKOK\n\n## Text Blocks\n\n"
                "0001 | [x=20,y=300,75×20] | score=0.999 发送\n"
                "0002 | [x=90,y=150,75×20] | score=0.999 OKOK\n", encoding="utf-8")
            settings = Settings({
                "paths": {"ocr_result": str(root / "ocr")},
                "events": {"evidence": {"outgoing_bubbles": True}},
            }, root=root)

            class FakeStore:
                def query_one(self, sql, params):
                    sha = params[0]
                    return {"evidence_path": str(cur_img if sha == "c" * 64 else prev_img)}

            prev = row(ocr_text="OKOK", sha256="b" * 64,
                       input_metadata_json=json.dumps({"ocr_ref": str(prev_ocr)}))
            cur = row(seq=2, ocr_text="OKOK", sha256="c" * 64,
                      input_metadata_json=json.dumps({"ocr_ref": str(cur_ocr)}))
            evidence = outgoing_message_evidence(settings, FakeStore(), prev, cur)
            self.assertIsNotNone(evidence)
            self.assertEqual(evidence["new_outgoing_phrase"], "OKOK")

    def test_budget_trim_handles_no_pending_and_large_facts(self):
        context = {
            "pending": None,
            "current_event": {"facts": [{"text": "x" * 200} for _ in range(30)]},
            "history_candidates": [{"summary": "h" * 300} for _ in range(10)],
            "previous": {"description": "p" * 500, "ocr_lines": ["p"] * 10},
            "current": {"description": "c" * 500, "ocr_lines": ["c"] * 10},
        }
        changes = _enforce_budget(context, 1200)
        self.assertIsNone(context["pending"])
        self.assertLessEqual(len(context["current_event"]["facts"]), 30)
        self.assertTrue(changes["estimated_chars"] <= 1200)


    def test_content_resumption_compares_recent_frames(self):
        class FakeStore:
            def query(self, sql, params):
                return [row(seq=5, frame_id="old", ocr_text="华为新品定档 12月1日 开售",
                            description_text="文章详情")]

            def query_one(self, sql, params):
                return None

        current = row(seq=6, frame_id="new", ocr_text="华为新品定档 12月1日 开售\n原创",
                      description_text="文章详情")
        hint = content_resumption(FakeStore(), "run", "event", current)
        self.assertIsNotNone(hint)
        self.assertEqual(hint["prior_frame_id"], "old")


if __name__ == "__main__":
    unittest.main()
