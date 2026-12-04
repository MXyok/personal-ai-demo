"""入口来源、目标范围与原图核验回归。"""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from tests.profile_fixture import build_profile, event
from user_profile.features import build_observations
from user_profile.scope import AnalysisScope


class EntryIntentTests(unittest.TestCase):
    def analyze(self, marker, *, delay=20, same_title=True, subject="机主"):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        title = "电池续航测量方法"
        start = "2026-11-10T09:00:00+08:00"
        end = f"2026-11-10T09:{delay // 60:02}:{delay % 60:02}+08:00"
        frames = [
            {"time": start, "desc": marker, "ocr": marker + "\n" + (title if same_title else "其他文章")},
            {"time": end, "desc": "文章详情", "ocr": title},
        ]
        item = event("e1", start, "打开文章详情", obj=title, frames=frames)
        item["facts"][0].update(subject=subject, evidence_index=1, observed_index=1)
        cfg, source, store, service, model = build_profile(Path(root.name), [item])
        scope = AnalysisScope.from_filters({"preset": "all"}, now=datetime.fromisoformat(end), config=cfg)
        observations = build_observations(source.load_current(), scope)
        service.analyze_scope(scope)
        rows = [r for r in store.scope_rows(scope.scope_key) if r["assertion_type"] == "intent"]
        return observations[0], rows, model

    def test_search_to_detail(self):
        obs, rows, model = self.analyze("搜索结果页")
        self.assertEqual(obs.entry["frame_id"], "frame-e1-0")
        self.assertIn("电池续航测量方法", obs.intent["label"])
        self.assertEqual(rows[0]["maturity"], "supported")
        self.assertTrue(model.frames_per_call)
        self.assertTrue(all(count == 1 for count in model.frames_per_call))

    def test_passive_and_missing(self):
        for marker, source in [("聊天界面", "shared"), ("推荐流", "recommendation"),
                               ("订阅列表", "subscription"), ("首页", None)]:
            with self.subTest(marker=marker):
                obs, rows, _ = self.analyze(marker)
                self.assertEqual((obs.entry or {}).get("source"), source)
                self.assertFalse(rows)

    def test_uncertain_entries(self):
        for options in [dict(delay=80), dict(same_title=False), dict(subject="作者")]:
            with self.subTest(options=options):
                obs, rows, _ = self.analyze("搜索结果页", **options)
                self.assertIsNone(obs.entry)
                self.assertFalse(rows)
