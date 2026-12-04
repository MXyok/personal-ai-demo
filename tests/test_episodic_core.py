"""v2 情景记忆：接入、理解、索引、规划与多轮检索测试。"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from episodic_memory.indexing import IndexManager
from episodic_memory.ingestion import ScreenshotIngestor
from episodic_memory.orchestration import Orchestrator, TemporalFirstExplorer
from episodic_memory.retrieval import (IterativeRetriever, MultiIndexRetriever, Plan,
                                       QuerySpec, parse_time_phrase,
                                       topic_fallback_query)
from episodic_memory.storage import Repository, connect, init_db
from episodic_memory.understanding import UnderstandingService
from episodic_memory.util import iso_at, to_epoch
from tests.episodic_helpers import (FakeEmbedding, FakeLLM, make_config, seed_shot)


class IngestAndUnderstandTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        self.raw = self.config.screenshots_root
        self.raw.mkdir(parents=True, exist_ok=True)
        self.conn = connect(self.config.db_path)
        init_db(self.conn)
        self.repo = Repository(self.conn)
        self.llm = FakeLLM()
        self.understanding = UnderstandingService(self.repo, self.config, llm=self.llm)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _write_shot(self, name: str, text: str) -> None:
        color = (len(name) * 7 % 255, len(text) % 255, 30)
        Image.new("RGB", (60, 120), color).save(self.raw / name)
        stem = name.replace(".jpg", "")
        desc = self.config.description_root / f"{stem}.md"
        desc.parent.mkdir(parents=True, exist_ok=True)
        desc.write_text(text, encoding="utf-8")
        ocr = self.config.ocr_root / f"{stem}.md"
        ocr.parent.mkdir(parents=True, exist_ok=True)
        ocr.write_text(
            "# OCR Extraction Result\n\n## Complete OCR Text\n\n"
            f"EmboMiX 具身智能平台\n西北工业大学\n\n## Text Blocks\n\n0001 | x\n",
            encoding="utf-8",
        )

    def test_ingest_uses_archive_and_heuristic_structure(self) -> None:
        self._write_shot(
            "20261110_1000_00.jpg",
            "这是一张微信朋友圈截图。西北工业大学赵凯星团队发布了 EmboMiX 具身智能平台。",
        )
        self._write_shot(
            "20261110_1000_05.jpg",
            "这是一张抖音短视频截图。视频介绍了 EmboMiX 机器人平台。",
        )
        ingestor = ScreenshotIngestor(self.repo, self.config)
        stats = ingestor.ingest(understanding=self.understanding)
        self.assertEqual(stats["inserted"], 2)
        self.assertEqual(stats["completed"], 2)
        shots = self.repo.iter_screenshots()
        self.assertEqual(len(shots), 2)
        first = self.repo.get_understanding(shots[0]["screenshot_id"])
        self.assertTrue(first)
        self.assertEqual(first["app_name"], "WeChat")
        names = [item["name"] for item in first["entities"]]
        self.assertTrue(any("EmboMiX" in name for name in names), names)
        self.assertTrue(any("西北工业大学" in name for name in names), names)
        self.assertEqual(shots[0]["captured_at"], "2026-11-10T10:00:00+08:00")

        again = ingestor.ingest(understanding=self.understanding)
        self.assertEqual(again["inserted"], 0)
        self.assertEqual(again["duplicate"], 2)

    def test_llm_structure_overrides_heuristic(self) -> None:
        self._write_shot("20261110_1000_10.jpg", "这是一张微信截图。")
        ingestor = ScreenshotIngestor(self.repo, self.config)
        ingestor.ingest(understanding=self.understanding)
        sid = self.repo.iter_screenshots()[0]["screenshot_id"]
        self.llm.responses["structure"] = {
            "app": {"name": "WeChat", "page": "Chats"},
            "activity": {"type": "messaging", "description": "回复消息"},
            "entities": [{"name": "刘思聪", "type": "person"},
                         {"name": "EmboMiX", "type": "product"}],
            "topics": ["社交"],
            "content_summary": "用户回复了刘思聪关于 EmboMiX 的消息。",
            "visible_text": "EmboMiX",
            "visual_description": "",
            "confidence": 0.92,
        }
        item = self.understanding.ensure(sid, force=True, use_llm=True)
        self.assertEqual(item["source"], "existing+llm")
        self.assertEqual(item["activity_type"], "messaging")
        self.assertEqual(item["confidence"], 0.92)
        self.assertEqual(len(item["entities"]), 2)


class IndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        self.conn = connect(self.config.db_path)
        init_db(self.conn)
        self.repo = Repository(self.conn)
        self.base = to_epoch("2026-11-10T10:00:00+08:00")
        self.sid_robot = seed_shot(
            self.repo, epoch=self.base, summary="浏览朋友圈 EmboMiX 机器人平台发布信息",
            app="WeChat", activity="browsing", entities=("EmboMiX",), topics=("社交", "科技"))
        self.sid_return = seed_shot(
            self.repo, epoch=self.base + 5, summary="查看 EmboMiX 产品介绍与技术资料",
            app="Browser", activity="reading", entities=("EmboMiX",), topics=("科技",))
        self.sid_douyin = seed_shot(
            self.repo, epoch=self.base + 600, summary="刷抖音短视频看机器人跳舞",
            app="Douyin", activity="watching", entities=(), topics=("短视频",))
        self.sid_chat = seed_shot(
            self.repo, epoch=self.base + 1200, summary="微信回复刘思聪关于华为的消息",
            app="WeChat", activity="messaging", entities=("刘思聪", "华为"), topics=("社交",))
        self.index = IndexManager(self.repo, self.config, FakeEmbedding())
        self.stats = self.index.rebuild(include_vectors=True)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def test_all_channels(self) -> None:
        self.assertEqual(self.stats["screenshots"], 4)
        self.assertEqual(self.stats["vectors"], 4)
        keyword = self.index.ssearch_keyword("EmboMiX 产品")
        self.assertIn(self.sid_return, [hit.screenshot_id for hit in keyword])
        entity = self.index.search_entity(["EmboMiX"])
        self.assertEqual({hit.screenshot_id for hit in entity},
                         {self.sid_robot, self.sid_return})
        app = self.index.search_app(["Douyin"])
        self.assertEqual([hit.screenshot_id for hit in app], [self.sid_douyin])
        activity = self.index.search_activity(["messaging"])
        self.assertEqual([hit.screenshot_id for hit in activity], [self.sid_chat])
        temporal = self.index.search_temporal(
            iso_at(self.base + 500), iso_at(self.base + 700))
        self.assertEqual([hit.screenshot_id for hit in temporal], [self.sid_douyin])
        semantic = self.index.search_semantic("EmboMiX 机器人", top_k=4)
        self.assertTrue(semantic)
        self.assertTrue(all(hit.channel == "semantic" for hit in semantic))

    def test_rrf_fusion_keeps_provenance(self) -> None:
        first = self.index.ssearch_keyword("EmboMiX")
        second = self.index.search_entity(["EmboMiX"])
        fused = self.index.fuse([first, second])
        top = fused[0]
        self.assertIn(top["screenshot_id"], {self.sid_robot, self.sid_return})
        self.assertTrue({"keyword", "entity"} & set(top["channels"]))


class RetrievalTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        self.conn = connect(self.config.db_path)
        init_db(self.conn)
        self.repo = Repository(self.conn)
        self.base = to_epoch("2026-11-10T10:00:00+08:00")
        self.robot_one = seed_shot(
            self.repo, epoch=self.base,
            summary="浏览朋友圈 EmboMiX 机器人公司发布信息",
            app="WeChat", activity="browsing", entities=("EmboMiX", "机器人"))
        self.robot_two = seed_shot(
            self.repo, epoch=self.base + 8,
            summary="打开 EmboMiX 官网查看机器人产品",
            app="Browser", activity="reading", entities=("EmboMiX", "机器人"))
        self.robot_three = seed_shot(
            self.repo, epoch=self.base + 20,
            summary="阅读 EmboMiX 技术资料与创始人介绍",
            app="Browser", activity="reading", entities=("EmboMiX",))
        self.douyin = seed_shot(
            self.repo, epoch=self.base + 900,
            summary="刷抖音看短视频",
            app="Douyin", activity="watching")
        self.index = IndexManager(self.repo, self.config, FakeEmbedding())
        self.index.rebuild(include_vectors=True)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def test_sufficiency_respects_threshold_and_requires_hits(self) -> None:
        for query, score, expected in [("EmboMiX", 0.60, False),
                                        ("EmboMiX", 0.75, True),
                                        ("zzzznomatch991", 1.0, False)]:
            with self.subTest(query=query, score=score):
                llm = FakeLLM({"analysis_round1": {
                    "evidence_summary": "", "discovered_entities": [],
                    "information_gaps": [], "next_queries": [],
                    "sufficiency": {"sufficient": True, "score": score}}})
                retriever = IterativeRetriever(self.config, self.repo, self.index, llm)
                plan = Plan("topic_based", [QuerySpec(query, ["keyword"])])
                result = retriever.run(query, plan=plan, max_rounds=1)
                self.assertEqual(result.sufficient, expected)

    def test_without_llm_stops_without_claiming_sufficient(self) -> None:
        retriever = IterativeRetriever(self.config, self.repo, self.index, None)
        plan = Plan("topic_based", [QuerySpec("EmboMiX", ["keyword"])])
        result = retriever.run("EmboMiX", plan=plan, max_rounds=3)
        self.assertTrue(result.hits)
        self.assertFalse(result.sufficient)
        self.assertEqual(result.stop_reason, "llm_stop")
        self.assertTrue(result.gaps)

    def test_planner_and_two_rounds(self) -> None:
        llm = FakeLLM({
            "plan": {"query_type": "topic_based", "queries": [
                {"query": "EmboMiX", "indexes": ["keyword", "entity"],
                 "purpose": "定位产品"}], "time_range": None, "stop": False},
            "analysis_round1": {
                "evidence_summary": "找到 EmboMiX 相关截图。",
                "discovered_entities": ["EmboMiX"],
                "information_gaps": ["产品技术资料"],
                "next_queries": [{"query": "机器人 产品 技术",
                                  "indexes": ["semantic", "keyword"],
                                  "purpose": "补充技术资料"}],
                "sufficiency": {"sufficient": False, "score": 0.4, "reason": "资料不足"},
            },
            "analysis_round2": {
                "evidence_summary": "已找到发布、官网和技术资料。",
                "discovered_entities": [],
                "information_gaps": [],
                "next_queries": [],
                "sufficiency": {"sufficient": True, "score": 1.0, "reason": "证据充分"},
            },
        })
        query_id = self.repo.create_query("我之前对机器人公司的调研过程是什么？")
        retriever = IterativeRetriever(self.config, self.repo, self.index, llm)
        outcome = retriever.run("我之前对机器人公司的调研过程是什么？",
                                query_id=query_id, max_rounds=3)
        self.assertEqual(len(outcome.rounds), 2)
        self.assertTrue(outcome.sufficient)
        self.assertEqual(outcome.stop_reason, "sufficient")
        self.assertEqual(outcome.rounds[1].queries[0].query, "机器人 产品 技术")
        hit_ids = {hit.screenshot_id for hit in outcome.hits}
        self.assertIn(self.robot_two, hit_ids)
        self.assertIn("产品技术资料", outcome.gaps)
        stored = self.repo.get_hits(query_id)
        self.assertTrue(stored)

    def test_repeated_queries_stop(self) -> None:
        llm = FakeLLM({
            "plan": {"query_type": "topic_based",
                     "queries": [{"query": "EmboMiX", "indexes": ["keyword"]}],
                     "time_range": None, "stop": False},
            "analysis_round1": {
                "evidence_summary": "", "discovered_entities": [],
                "information_gaps": [],
                "next_queries": [{"query": "EmboMiX", "indexes": ["keyword"]}],
                "sufficiency": {"sufficient": False, "score": 0.2, "reason": "继续"},
            },
        })
        retriever = IterativeRetriever(self.config, self.repo, self.index, llm)
        outcome = retriever.run("EmboMiX 调研", max_rounds=4)
        self.assertIn(outcome.stop_reason, {"all_queries_repeated", "repeated_queries"})
        self.assertLessEqual(len(outcome.rounds), 2)

    def test_stalled_rounds_stop(self) -> None:
        self.config = make_config(self.root, overrides={"retrieval": {"max_stalled_rounds": 1}})
        llm = FakeLLM({
            "plan": {"query_type": "topic_based",
                     "queries": [{"query": "EmboMiX", "indexes": ["keyword"]}],
                     "time_range": None, "stop": False},
            "analysis_round1": {
                "evidence_summary": "", "discovered_entities": [],
                "information_gaps": [],
                "next_queries": [{"query": "不存在的词zzzz", "indexes": ["keyword"]}],
                "sufficiency": {"sufficient": False, "score": 0.2, "reason": "继续"},
            },
        })
        retriever = IterativeRetriever(self.config, self.repo, self.index, llm)
        outcome = retriever.run("EmboMiX 调研", max_rounds=4)
        self.assertEqual(outcome.stop_reason, "no_new_evidence")
        self.assertEqual(len(outcome.rounds), 2)

    def test_temporal_first_windows_and_gaps(self) -> None:
        llm = FakeLLM({
            "temporal_overview": {
                "windows": [
                    {"window": "08:00–10:00", "activities": ["浏览朋友圈"],
                     "entities": ["EmboMiX"]},
                ],
                "queries": [{"query": "EmboMiX 官网",
                             "indexes": ["semantic", "keyword"],
                             "purpose": "补充官网"}],
                "time_gaps": ["12:00 以后没有截图"],
            },
        })
        explorer = TemporalFirstExplorer(self.config, self.repo, self.index, llm)
        # 请求 30 天，实际只有 11-10 有数据：只按有数据时段分析，并明确说明覆盖范围。
        result = explorer.explore({"start": "2026-10-18T00:00:00+08:00",
                                   "end": "2026-11-17T23:59:59+08:00"})
        self.assertTrue(result["windows"])
        self.assertTrue(result["seed_hits"])
        self.assertTrue(any("实际只有" in gap for gap in result["gaps"]))
        self.assertIn("EmboMiX 官网", [query.query for query in result["queries"]])
        self.assertEqual(result["coverage"]["ratio"], 1.0)
        self.assertEqual(result["effective_range"]["start"][:10], "2026-11-10")

    def test_parse_relative_time_ranges(self) -> None:
        now = datetime.now(self.config.tz)
        month = parse_time_phrase("近三十天会议日程")
        self.assertIsNotNone(month)
        start = datetime.fromisoformat(month["start"])
        end = datetime.fromisoformat(month["end"])
        self.assertEqual(start.date(), (now.date() - timedelta(days=29)))
        self.assertEqual(end.date(), now.date())
        week = parse_time_phrase("近一周")
        self.assertEqual((datetime.fromisoformat(week["end"]).date()
                          - datetime.fromisoformat(week["start"]).date()).days, 6)
        recent = parse_time_phrase("最近有什么兴趣爱好？")
        self.assertIsNotNone(recent)
        self.assertEqual(datetime.fromisoformat(recent["start"]).date(), now.date())

    def test_topic_fallback_query(self) -> None:
        month = topic_fallback_query("近三十天会议日程")
        self.assertIsNotNone(month)
        self.assertEqual(month.query, "会议日程")
        recent = topic_fallback_query("最近有什么兴趣爱好？")
        self.assertIsNotNone(recent)
        self.assertEqual(recent.query, "兴趣爱好")
        self.assertIsNone(topic_fallback_query("2026-11-10 上午我做了什么？"))

    def test_relative_range_rebases_to_latest_data(self) -> None:
        # 当前日期（11-17）没有数据时，“最近”回退到最近有数据的一天。
        plan = Plan(query_type="temporal_global", queries=[],
                    time_range={"start": "2026-11-17T00:00:00+08:00",
                                "end": "2026-11-17T23:59:59+08:00"})
        gaps: list[str] = []
        stub = SimpleNamespace(repo=self.repo, config=self.config)
        Orchestrator._rebase_relative_range(stub, plan, gaps)
        self.assertEqual(plan.time_range["end"][:10], "2026-11-10")
        self.assertTrue(any("回退" in gap for gap in gaps))

    def test_multi_index_retriever_records_channels(self) -> None:
        retriever = MultiIndexRetriever(self.config, self.index)
        fused = retriever.execute([
            QuerySpec("EmboMiX", ["semantic", "keyword", "entity"]),
        ])
        self.assertTrue(fused)
        self.assertTrue(any(len(item["channels"]) >= 2 for item in fused))


if __name__ == "__main__":
    unittest.main()
