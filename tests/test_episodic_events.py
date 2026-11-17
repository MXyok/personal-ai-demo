"""v2 情景记忆：事件重建与端到端问答测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from episodic_memory.events import (EventBuilder, EventMemory, EventSegmenter,
                                    EventValidator)
from episodic_memory.indexing import IndexManager
from episodic_memory.orchestration import Orchestrator
from episodic_memory.storage import Repository, connect, init_db
from episodic_memory.util import to_epoch
from tests.episodic_helpers import (FakeEmbedding, FakeLLM, answer_from_prompt,
                                    make_config, seed_shot)


class EventReconstructionTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        self.conn = connect(self.config.db_path)
        init_db(self.conn)
        self.repo = Repository(self.conn)
        self.base = to_epoch("2026-11-10T10:00:00+08:00")
        self.shots = [
            seed_shot(self.repo, epoch=self.base, summary="浏览 EmboMiX 机器人平台发布信息",
                      app="WeChat", activity="browsing", entities=("EmboMiX",)),
            seed_shot(self.repo, epoch=self.base + 5, summary="查看 EmboMiX 产品介绍",
                      app="Browser", activity="reading", entities=("EmboMiX",)),
            seed_shot(self.repo, epoch=self.base + 600, summary="刷抖音看短视频",
                      app="Douyin", activity="watching"),
            seed_shot(self.repo, epoch=self.base + 605, summary="继续刷抖音短视频",
                      app="Douyin", activity="watching"),
        ]
        self.index = IndexManager(self.repo, self.config, FakeEmbedding())
        self.index.rebuild(include_vectors=True)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _entities(self, shot_id: str) -> dict:
        return self.repo.get_understanding(shot_id) or {}

    def test_segment_build_validate_and_persist(self) -> None:
        llm = FakeLLM({
            "event_boundary": {"boundaries": []},
            "event_summary": [
                {"title": "调研 EmboMiX 平台", "summary": "用户浏览了发布信息并查看了产品介绍。",
                 "activities": ["浏览朋友圈", "阅读产品"], "confidence": 0.9},
                {"title": "刷抖音短视频", "summary": "用户连续观看抖音短视频。",
                 "activities": ["观看视频"], "confidence": 0.9},
            ],
            "event_group": {"groups": []},
        })
        shots = [self.repo.get_screenshot(sid) for sid in self.shots]
        understandings = {sid: self._entities(sid) for sid in self.shots}
        segmenter = EventSegmenter(self.config, self.repo, FakeEmbedding(), llm)
        segments = segmenter.segment(shots, understandings)
        self.assertEqual(len(segments), 2)
        self.assertEqual([len(segment.shots) for segment in segments], [2, 2])

        builder = EventBuilder(self.config, self.repo, self.index, llm, FakeEmbedding())
        events = builder.build(query_id="q-test", question="我调研机器人公司的过程",
                               segments=segments, understandings=understandings)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["title"], "调研 EmboMiX 平台")
        self.assertEqual(events[0]["screenshots"], self.shots[:2])
        self.assertTrue(events[0]["start_epoch"] < events[0]["end_epoch"])
        validator = EventValidator(self.repo)
        for event in events:
            report = validator.validate(event)
            self.assertTrue(report["ok"], report)

        relations = {row["relation"] for row in self.repo.conn.execute(
            "SELECT relation FROM event_relations")}
        self.assertIn("BEFORE", relations, "时间上先后的事件应有 BEFORE 关系")

        persistent = self.repo.persistent_events()
        self.assertEqual(len(persistent), 2)
        fts_count = self.repo.conn.execute(
            "SELECT COUNT(*) FROM event_fts").fetchone()[0]
        self.assertEqual(fts_count, 4)

        memory = EventMemory(self.repo, self.index)
        found = memory.search("EmboMiX")
        self.assertTrue(found, "长期事件应可被检索")
        self.assertEqual(found[0]["kind"], "persistent")
        revised = memory.revise(persistent[0]["event_id"], summary="修订后的摘要",
                                confidence=0.8, reason="新增证据")
        self.assertEqual(revised["summary"], "修订后的摘要")
        self.assertEqual(len(revised["meta"]["revisions"]), 1)
        self.assertEqual(revised["meta"]["revisions"][0]["summary"],
                         persistent[0]["summary"])

    def test_ambiguous_boundary_uses_llm(self) -> None:
        # 同实体、不同活动、间隔 60 秒：连续性落在歧义区间。
        left = seed_shot(self.repo, epoch=self.base + 2000, summary="查看 EmboMiX 资料",
                         app="WeChat", activity="messaging", entities=("EmboMiX",))
        right = seed_shot(self.repo, epoch=self.base + 2060, summary="打开设置页面",
                          app="Settings", activity="configuring", entities=("EmboMiX",))
        self.index.rebuild(include_vectors=True)
        llm = FakeLLM({"event_boundary": {"boundaries": [
            {"pair": 0, "boundary": True, "reason": "切换到系统设置"}]}})
        shots = [self.repo.get_screenshot(left), self.repo.get_screenshot(right)]
        understandings = {left: self._entities(left), right: self._entities(right)}
        segmenter = EventSegmenter(self.config, self.repo, None, llm)
        segments = segmenter.segment(shots, understandings)
        self.assertEqual(len(segments), 2)
        self.assertIn("event_boundary", llm.stages())


class EndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        raw = self.config.screenshots_root
        raw.mkdir(parents=True, exist_ok=True)
        for index, (name, text) in enumerate((
            ("20261110_1011_36.jpg",
             "这是一张微信朋友圈截图。西北工业大学赵凯星团队发布了 EmboMiX 具身智能机器人平台。"),
            ("20261110_1011_41.jpg",
             "这是一张微信朋友圈截图。EmboMiX 平台由易博思智公司进行成果转化。"),
            ("20261110_1013_00.jpg",
             "这是一张浏览器截图。用户查看了 EmboMiX 官网的产品与技术资料。"),
            ("20261110_1100_00.jpg",
             "这是一张抖音短视频截图。视频展示了机器人跳舞。"),
        )):
            Image.new("RGB", (60, 120), (5 + index * 11, 6, 7)).save(raw / name)
            stem = name.replace(".jpg", "")
            desc = self.config.description_root / f"{stem}.md"
            desc.parent.mkdir(parents=True, exist_ok=True)
            desc.write_text(text, encoding="utf-8")
            ocr = self.config.ocr_root / f"{stem}.md"
            ocr.parent.mkdir(parents=True, exist_ok=True)
            ocr.write_text("# OCR\n\n## Complete OCR Text\n\nEmboMiX\n\n## Text Blocks\n\nx\n",
                           encoding="utf-8")
        self.llm = FakeLLM({
            "plan": {"query_type": "topic_based", "queries": [
                {"query": "EmboMiX", "indexes": ["keyword", "entity", "semantic"]}],
                "time_range": None, "stop": False},
            "analysis_round1": {
                "evidence_summary": "找到 EmboMiX 发布与官网内容。",
                "discovered_entities": ["EmboMiX", "易博思智"],
                "information_gaps": ["产品技术细节"],
                "next_queries": [{"query": "EmboMiX 技术资料",
                                  "indexes": ["semantic", "keyword"]}],
                "sufficiency": {"sufficient": False, "score": 0.5, "reason": "资料不足"},
            },
            "analysis_round2": {
                "evidence_summary": "发布、转化公司和技术资料均已找到。",
                "discovered_entities": [],
                "information_gaps": [],
                "next_queries": [],
                "sufficiency": {"sufficient": True, "score": 0.95, "reason": "证据充分"},
            },
            "event_boundary": {"boundaries": []},
            "event_summary": [
                {"title": "调研 EmboMiX 机器人平台",
                 "summary": "用户通过朋友圈与官网了解 EmboMiX 具身智能平台及其成果转化公司。",
                 "activities": ["浏览朋友圈", "阅读产品资料"], "confidence": 0.9},
                {"title": "观看机器人短视频",
                 "summary": "用户观看了一段机器人跳舞的短视频。",
                 "activities": ["观看视频"], "confidence": 0.85},
            ],
            "event_group": {"groups": []},
            "answer": answer_from_prompt,
        })
        self.orchestrator = Orchestrator(self.config, llm=self.llm,
                                         vision=object(), embedding=FakeEmbedding())

    def tearDown(self) -> None:
        self.orchestrator.close()
        self._tmp.cleanup()

    def test_full_flow(self) -> None:
        status = self.orchestrator.ensure_ready()
        self.assertEqual(status["screenshots"].get("COMPLETED"), 4)
        result = self.orchestrator.ask("我之前对 EmboMiX 机器人公司的调研过程是什么？")
        self.assertTrue(result.events)
        self.assertGreaterEqual(len(result.rounds), 2)
        self.assertTrue(result.sufficient)
        self.assertIn("[S:", result.answer)
        self.assertTrue(any("EmboMiX" in event["title"] or "EmboMiX" in event["summary"]
                            for event in result.events))
        stored = self.orchestrator.repo.get_query(result.query_id)
        self.assertEqual(stored["status"], "done")
        self.assertTrue(stored["answer"])
        self.assertGreater(self.orchestrator.repo.call_summary()["calls"], 0)

        paths = self.orchestrator.write_reports([result])
        for path in paths.values():
            self.assertTrue(Path(path).is_file())
        html = Path(paths["html"]).read_text(encoding="utf-8")
        self.assertIn("EmboMiX", html)
        payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
        self.assertEqual(len(payload["results"]), 1)




class MixedTemporalQuestionTest(unittest.TestCase):
    """“近三十天会议日程”：时间范围无数据时回退 + 主题词必须进入检索。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = make_config(self.root)
        self.llm = FakeLLM({
            "plan": {"query_type": "temporal_global", "queries": [],
                     "time_range": {"start": "2026-11-17T00:00:00+08:00",
                                    "end": "2026-11-17T23:59:59+08:00"},
                     "stop": False},
            "analysis_round1": {
                "evidence_summary": "找到会议安排相关截图。",
                "discovered_entities": ["项目会议"],
                "information_gaps": [],
                "next_queries": [],
                "key_evidence": [],
                "sufficiency": {"sufficient": True, "score": 0.95, "reason": "已找到"},
            },
            "event_boundary": {"boundaries": []},
            "event_summary": [
                {"title": "查看会议安排", "summary": "用户查看了项目会议安排。",
                 "activities": ["查看消息"], "confidence": 0.9},
                {"title": "查看会议安排", "summary": "用户继续查看会议相关消息。",
                 "activities": ["查看消息"], "confidence": 0.9},
                {"title": "查看会议安排", "summary": "用户查看了会议信息。",
                 "activities": ["查看消息"], "confidence": 0.9},
            ],
            "event_group": {"groups": []},
            "answer": answer_from_prompt,
        })
        self.orchestrator = Orchestrator(self.config, llm=self.llm, vision=object(),
                                         embedding=FakeEmbedding())
        base = to_epoch("2026-11-10T10:00:00+08:00")
        self.meeting = seed_shot(self.orchestrator.repo, epoch=base,
                                 summary="微信聊天：项目会议安排在周五上午十点",
                                 app="WeChat", activity="messaging",
                                 entities=("项目会议",))
        seed_shot(self.orchestrator.repo, epoch=base + 300,
                  summary="刷抖音看短视频", app="Douyin", activity="watching")
        self.orchestrator.index.rebuild(include_vectors=True)

    def tearDown(self) -> None:
        self.orchestrator.close()
        self._tmp.cleanup()

    def test_topic_and_time_are_both_used(self) -> None:
        from datetime import datetime

        result = self.orchestrator.ask("近三十天会议日程", max_rounds=1)
        start = datetime.fromisoformat(result.plan.time_range["start"])
        today = datetime.now(self.config.tz).date()
        self.assertEqual(start.date(), today - __import__("datetime").timedelta(days=29))
        self.assertTrue(result.rounds)
        queries = [item.query for item in result.rounds[0].queries]
        self.assertIn("会议日程", queries)
        hit_ids = {hit.screenshot_id for hit in result.hits}
        self.assertIn(self.meeting, hit_ids)
        self.assertTrue(any("实际只有" in gap for gap in result.gaps))
        self.assertIn("[S:", result.answer)


if __name__ == "__main__":
    unittest.main()
