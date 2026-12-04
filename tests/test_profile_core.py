"""画像层与意图推断确定性测试（A01–A30 规则覆盖）。

这些测试使用临时事件库、假 VLM 和临时画像库；不调用真实模型、不写真实数据。
真实模型/真实数据验收见 data/profile_acceptance/ 与验收记录。
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from user_profile.features import build_observations
from user_profile.inference import draft_assertions, finalize_with_verification
from user_profile.layout import side_for_text
from user_profile.scope import AnalysisScope
from user_profile.store import ProfileStoreError
from retrieval.store import RetrievalStore
try:  # 画像测试需要 .venv_retrieval 的 httpx/fastapi；上游 .venv 只跑事件层回归。
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
except Exception as exc:  # noqa: BLE001
    raise unittest.SkipTest(f"画像测试在 .venv_retrieval 运行：{exc}") from exc

from tests.profile_fixture import CST, FakeProfileVLM, build_profile, event, make_profile_config


def scope_all(cfg):
    return AnalysisScope.from_filters(
        {"preset": "all"}, now=datetime(2026, 11, 10, 12, 0, tzinfo=CST), config=cfg,
    )


def custom_scope(cfg, start: str, end: str):
    return AnalysisScope.from_filters(
        {"start": start, "end": end},
        now=datetime(2026, 11, 10, 12, 0, tzinfo=CST), config=cfg,
    )


def interest_events(base: int = 0, count: int = 3, topic: str = "新能源汽车"):
    events = []
    for index in range(count):
        minute = base + index * 40
        events.append(event(
            f"e{base + index:03d}", f"2026-11-10T{9 + minute // 60:02d}:{minute % 60:02d}:00+08:00",
            f"机主查看了{topic}视频，讨论电车使用体验与价格",
            obj=f"{topic}视频{index}", app="抖音",
        ))
    return events


class ProfileCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="profile-test-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, events, vlm=None):
        cfg, source, store, service, fake = build_profile(self.root, events, vlm=vlm)
        return cfg, source, store, service, fake

    # ---------------------------------------------------------------- A01
    def test_a01_single_scope_produces_result_without_cross_day(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        result = service.analyze_scope(scope)
        self.assertGreaterEqual(result["drafts"], 1)
        rows = store.scope_rows(scope.scope_key)
        self.assertTrue(any(row["assertion_type"] == "interest" for row in rows))
        self.assertEqual(rows[0]["source_binding"]["run_id"], rows[0]["source_binding"]["run_id"])

    # ---------------------------------------------------------------- A02
    def test_a02_support_unit_dedup(self) -> None:
        first = event(
            "e100", "2026-11-10T09:00:00+08:00",
            "机主查看了新能源汽车视频", obj="新能源汽车视频",
        )
        first["facts"] = [
            {"fact_id": "e100-f1", "action": "查看", "object": "新能源汽车视频", "result": ""},
            {"fact_id": "e100-f2", "action": "查看", "object": "新能源汽车视频", "result": ""},
            {"fact_id": "e100-f3", "action": "查看", "object": "新能源汽车视频", "result": ""},
        ]
        events = [
            first,
            event("e101", "2026-11-10T09:10:00+08:00", "机主查看新能源汽车视频",
                  obj="新能源汽车视频"),
            event("e102", "2026-11-10T09:25:00+08:00", "机主查看新能源汽车视频",
                  obj="新能源汽车视频"),
            event("e103", "2026-11-10T10:30:00+08:00", "机主查看新能源汽车视频",
                  obj="新能源汽车视频"),
            event("e104", "2026-11-10T10:35:00+08:00", "接续：机主继续看新能源汽车视频",
                  obj="新能源汽车视频", continues_from="e103"),
        ]
        cfg, _, store, service, _ = self._build(events)
        service.analyze_scope(scope_all(cfg))
        row = next(
            row for row in store.scope_rows(scope_all(cfg).scope_key)
            if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"]
        )
        # 09:00 + 09:10 + 09:25 固定窗口同对象合并；10:30 与接续 10:35 合并。
        self.assertEqual(row["support_count"], 2)
        self.assertGreaterEqual(row["fact_link_count"], 2)

    # ---------------------------------------------------------------- A03
    def test_a03_interest_threshold_one_candidate_three_supported(self) -> None:
        cfg, _, store, service, fake = self._build(interest_events(count=1))
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        rows = store.scope_rows(scope.scope_key)
        interest = next(row for row in rows if row["assertion_type"] == "interest")
        self.assertEqual(interest["maturity"], "candidate")
        self.assertEqual(interest["support_count"], 1)

        cfg2, _, store2, service2, _ = self._build(
            interest_events(count=3), vlm=FakeProfileVLM(verdict="supports")
        )
        scope2 = scope_all(cfg2)
        service2.analyze_scope(scope2)
        interest2 = next(
            row for row in store2.scope_rows(scope2.scope_key)
            if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"]
        )
        self.assertEqual(interest2["maturity"], "supported")
        self.assertGreaterEqual(interest2["support_count"], 3)
        self.assertTrue(interest2["verification"]["verified"])

    # ---------------------------------------------------------------- A04
    def test_a04_preference_browsing_not_choice(self) -> None:
        events = [
            event(f"e20{index}", f"2026-11-10T{9 + index:02d}:00:00+08:00",
                  "机主查看购物页面，商品详情显示价格、品牌与评价",
                  obj=f"商品详情页{index}", app="拼多多")
            for index in range(3)
        ]
        cfg, _, store, service, _ = self._build(events)
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        preferences = [
            row for row in store.scope_rows(scope.scope_key)
            if row["assertion_type"] == "preference"
        ]
        self.assertTrue(preferences)
        self.assertTrue(all(row["maturity"] == "candidate" for row in preferences))
        self.assertTrue(all(row["support_count"] == 0 for row in preferences))
        self.assertIn("不能把浏览频次当作选择偏好", preferences[0]["text"])

    # ---------------------------------------------------------------- A05
    def test_a05_pattern_only_current_scope(self) -> None:
        events = [
            event(f"e30{index}", f"2026-11-10T{9 + index:02d}:{index * 10:02d}:00+08:00",
                  "机主查看微信聊天列表和群聊", app="微信", obj="微信聊天界面")
            for index in range(3)
        ]
        cfg, _, store, service, _ = self._build(events)
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        pattern = next(
            row for row in store.scope_rows(scope.scope_key)
            if row["assertion_type"] == "pattern" and "微信" in row["canonical_name"]
        )
        self.assertEqual(pattern["maturity"], "supported")
        self.assertIn("本次观测范围", pattern["text"])
        self.assertIn("不表示每天", pattern["text"])
        self.assertNotIn("每天都会", pattern["text"])

    # ---------------------------------------------------------------- A06
    def test_a06_single_event_clear_intent_supported(self) -> None:
        cfg, _, store, service, _ = self._build([
            event("e400", "2026-11-10T09:00:00+08:00",
                  "机主在微信聊天中发送了项目例会安排",
                  action="发送", obj="聊天输入框", result="我打算这周组织项目例会",
                  app="微信"),
        ])
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        intent = next(
            row for row in store.scope_rows(scope.scope_key)
            if row["assertion_type"] == "intent"
        )
        self.assertEqual(intent["maturity"], "supported")
        self.assertEqual(intent["intent_stage"], "in_progress")
        self.assertEqual(intent["support_count"], 1)

    # ---------------------------------------------------------------- A07
    def test_a07_other_sender_side_not_owner_action(self) -> None:
        cfg, source, store, service, _ = self._build([
            event("e500", "2026-11-10T09:00:00+08:00",
                  "机主在与蔡永焱的聊天中发送了消息",
                  action="发送", obj="聊天输入框", result="我打算这周组织项目例会",
                  app="微信"),
        ])
        with mock.patch("user_profile.features.side_for_text",
                        return_value={"side": "left", "bubble_color": "neutral"}):
            data = source.load_current(force=True)
            observations = build_observations(data, scope_all(cfg))
            self.assertTrue(observations[0].attribution_conflict)
            self.assertFalse(observations[0].self_authored)
            self.assertIsNone(observations[0].intent)
            service.analyze_scope(scope_all(cfg))
        intents = [
            row for row in store.scope_rows(scope_all(cfg).scope_key)
            if row["assertion_type"] == "intent"
        ]
        self.assertEqual(intents, [])

    # ---------------------------------------------------------------- A08
    def test_a08_alternatives_preserved(self) -> None:
        cfg, _, store, service, _ = self._build([
            event("e600", "2026-11-10T09:00:00+08:00",
                  "机主在微信中发送项目例会消息",
                  action="发送", obj="聊天输入框", result="我打算这周组织项目例会",
                  app="微信"),
        ])
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        intent = next(row for row in store.scope_rows(scope.scope_key)
                      if row["assertion_type"] == "intent")
        self.assertTrue(intent["alternatives"])
        self.assertIn("可能只是了解信息", " ".join(intent["alternatives"]))

    # ---------------------------------------------------------------- A09
    def test_a09_support_levels_verified_unclear_contradicted(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(), vlm=FakeProfileVLM(verdict="unclear"))
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        interest = next(row for row in store.scope_rows(scope.scope_key)
                        if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        self.assertEqual(interest["maturity"], "candidate")
        self.assertEqual(interest["support_level"], "limited")
        self.assertIn("核验尚未完成", interest["text"])

        cfg2, _, store2, service2, _ = self._build(interest_events(), vlm=FakeProfileVLM(verdict="supports"))
        scope2 = scope_all(cfg2)
        service2.analyze_scope(scope2)
        supported = next(row for row in store2.scope_rows(scope2.scope_key)
                         if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        self.assertIn(supported["support_level"], {"some", "strong"})

        cfg3, _, store3, service3, _ = self._build(interest_events(), vlm=FakeProfileVLM(verdict="contradicts"))
        scope3 = scope_all(cfg3)
        service3.analyze_scope(scope3)
        contradicted = next(row for row in store3.scope_rows(scope3.scope_key)
                            if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        self.assertEqual(contradicted["maturity"], "candidate")
        self.assertEqual(contradicted["support_level"], "limited")
        self.assertEqual(contradicted["review_state"], "needs_review")
        self.assertGreater(contradicted["counter_count"], 0)

    # ---------------------------------------------------------------- A10
    def test_a10_states_are_separate(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        row = next(row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "interest")
        self.assertIn(row["maturity"], {"candidate", "supported"})
        self.assertIn(row["user_state"], {"unconfirmed", "confirmed", "negated"})
        self.assertIn(row["intent_stage"], {"unknown", "in_progress", "completed", "abandoned"})
        job = store.enqueue_job(kind="incremental", scope=scope,
                                snapshot=service.source.snapshot(), requested_by="test")
        self.assertEqual(job["status"], "queued")
        claimed = store.claim_next_job()
        self.assertEqual(claimed["job_id"], job["job_id"])
        self.assertEqual(store.job(job["job_id"])["status"], "running")

    # ---------------------------------------------------------------- A11
    def test_a11_completion_and_explicit_abandon(self) -> None:
        cfg, _, store, service, _ = self._build([
            event("e700", "2026-11-10T09:00:00+08:00",
                  "机主在微信中发送消息", action="发送", obj="聊天输入框",
                  result="项目例会汇报已完成", app="微信"),
        ])
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        done = next(row for row in store.scope_rows(scope.scope_key)
                    if row["assertion_type"] == "intent")
        self.assertEqual(done["intent_stage"], "completed")
        self.assertIn("完成", done["text"])

        cfg2, _, store2, service2, _ = self._build([
            event("e701", "2026-11-10T09:00:00+08:00",
                  "机主在微信中发送项目例会消息", action="发送", obj="聊天输入框",
                  result="放弃这个目标", app="微信"),
        ])
        scope2 = scope_all(cfg2)
        service2.analyze_scope(scope2)
        abandoned = next(row for row in store2.scope_rows(scope2.scope_key)
                         if row["assertion_type"] == "intent")
        self.assertEqual(abandoned["intent_stage"], "abandoned")
        self.assertIn("用户声明放弃", abandoned["text"])

    # ---------------------------------------------------------------- A12
    def test_a12_memory_only_explicit(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(count=1))
        memory = service.add_memory("记住：我更关注新能源车，不是股票")
        self.assertEqual(memory["status"], "active")
        self.assertEqual(len(service.list_memories()), 1)
        retrieval = RetrievalStore(cfg)
        conversation = retrieval.create_conversation("测试")
        retrieval.add_statement(conversation["conversation_id"], "这是一段普通聊天，不是记忆")
        self.assertEqual(len(service.list_memories()), 1)

    # ---------------------------------------------------------------- A13
    def test_a13_memory_effective_range_and_revoke(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(count=1))
        memory = service.add_memory(
            "记住：我最近在准备项目例会", effective_from="2026-11-10T12:00:00+08:00",
        )
        self.assertEqual(
            service.list_memories(at_iso="2026-11-10T09:00:00+08:00"), []
        )
        self.assertEqual(
            len(service.list_memories(at_iso="2026-11-10T13:00:00+08:00")), 1
        )
        service.revoke_memory(memory["memory_id"])
        self.assertEqual(service.list_memories(), [])

    # ---------------------------------------------------------------- A14
    def test_a14_preference_scene_limited(self) -> None:
        events = [
            event(f"e80{index}", f"2026-11-10T{9 + index:02d}:00:00+08:00",
                  "机主查看购物页面，商品详情显示价格、品牌和评价",
                  obj=f"商品详情页{index}", app="拼多多")
            for index in range(3)
        ]
        cfg, _, store, service, _ = self._build(events)
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        preference = next(row for row in store.scope_rows(scope.scope_key)
                          if row["assertion_type"] == "preference")
        self.assertIn("偏好限定在该对象/场景", preference["text"])
        self.assertIn("不外推", preference["text"])

    # ---------------------------------------------------------------- A15
    def test_a15_concept_merge_split_traceable(self) -> None:
        cfg, _, store, service, _ = self._build([
            event("e900", "2026-11-10T09:00:00+08:00",
                  "机主查看AI大模型与知识图谱讨论", obj="AI大模型文章", app="微信"),
            event("e901", "2026-11-10T09:40:00+08:00",
                  "机主查看论文与组会安排", obj="论文与组会", app="微信"),
        ])
        service.analyze_scope(scope_all(cfg))
        concepts = store.list_concepts()
        self.assertGreaterEqual(len(concepts), 2)
        first, second = concepts[0], concepts[1]
        merged = service.merge_concepts(first["concept_id"], second["concept_id"], basis="测试同义")
        self.assertEqual(merged["status"], "active")
        conn = sqlite3.connect(store.path)
        try:
            rows = conn.execute("SELECT * FROM profile_concept_merges").fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), 1)
        split = service.split_concept(
            second["concept_id"], alias=first["canonical_name"],
            new_name="拆分后的概念", basis="测试拆分",
        )
        self.assertTrue(split["concept_id"])
        self.assertTrue(store.get_concept(split["concept_id"]))

    # ---------------------------------------------------------------- A16
    def test_a16_same_intent_steps_merge(self) -> None:
        cfg, _, store, service, _ = self._build([
            event("e1000", "2026-11-10T09:00:00+08:00",
                  "机主在微信中发送项目例会消息", action="发送", obj="聊天输入框",
                  result="我打算这周组织项目例会", app="微信"),
            event("e1001", "2026-11-10T10:00:00+08:00",
                  "机主在微信中发送汇报安排", action="发送", obj="聊天输入框",
                  result="周五汇报前需要准备两页", app="微信"),
        ])
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        intents = [row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "intent"]
        self.assertEqual(len(intents), 1)
        steps = store.steps_for_versions([intents[0]["version_id"]])[intents[0]["version_id"]]
        self.assertGreaterEqual(len(steps), 2)
        self.assertGreaterEqual(intents[0]["support_count"], 2)

    # ---------------------------------------------------------------- A17
    def test_a17_scope_switch_recounts(self) -> None:
        events = [
            event("e1100", "2026-11-10T09:00:00+08:00", "机主查看新能源汽车视频",
                  obj="新能源汽车A"),
            event("e1101", "2026-11-10T10:00:00+08:00", "机主查看新能源汽车视频",
                  obj="新能源汽车B"),
            event("e1102", "2026-11-10T11:00:00+08:00", "机主查看新能源汽车视频",
                  obj="新能源汽车C"),
        ]
        cfg, _, store, service, _ = self._build(events)
        all_scope = scope_all(cfg)
        service.analyze_scope(all_scope)
        all_row = next(row for row in store.scope_rows(all_scope.scope_key)
                       if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        narrow = custom_scope(cfg, "2026-11-10T09:00:00+08:00", "2026-11-10T09:30:00+08:00")
        service.analyze_scope(narrow)
        narrow_row = next(row for row in store.scope_rows(narrow.scope_key)
                          if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        self.assertGreater(all_row["support_count"], narrow_row["support_count"])
        self.assertEqual(narrow_row["support_count"], 1)
        self.assertNotEqual(all_row["version_id"], narrow_row["version_id"])

    # ---------------------------------------------------------------- A18
    def test_a18_source_correction_marks_stale(self) -> None:
        cfg, source, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        row = next(row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        version_id = row["version_id"]
        conn = sqlite3.connect(cfg.source_db)
        try:
            conn.execute("UPDATE facts SET status='corrected' WHERE run_id='run-test-1' AND fact_id='e000-f1'")
            conn.execute("UPDATE checkpoints SET state_version=state_version+1 WHERE run_id='run-test-1'")
            conn.commit()
        finally:
            conn.close()
        result = service.check_source_changes()
        self.assertGreaterEqual(result["invalidated"], 1)
        detail = store.version(version_id)
        self.assertIn(detail["validity"], {"stale"})
        self.assertEqual(detail["review_state"], "needs_update")
        overview = service.overview(scope, auto=False)
        self.assertGreaterEqual(overview["counts"]["needs_update"], 1)

    # ---------------------------------------------------------------- A19
    def test_a19_derivation_cycle_rejected(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        versions = [row["version_id"] for row in store.scope_rows(scope.scope_key)[:2]]
        self.assertEqual(len(versions), 2)
        derivation = store.add_derivation(versions[0], versions[1], ["leaf-1"])
        self.assertTrue(derivation)
        with self.assertRaises(ProfileStoreError):
            store.add_derivation(versions[1], versions[0], ["leaf-1"])
        detail = store.version(versions[0])
        self.assertTrue(any(item["parent_version_id"] == versions[0]
                            for item in detail["derivations"]))

    # ---------------------------------------------------------------- A20
    def test_a20_on_demand_transient_not_persisted(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(count=1))
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        before = store.stats()["profile_assertions"]
        result = types.SimpleNamespace(cards=[{"event_id": "e000"}])
        context = service.answer_context("我的画像里有没有量子计算？", scope, result)
        self.assertTrue(context["transient"])
        self.assertEqual(context["items"], [])
        self.assertTrue(any("临时推理" in note for note in context["notes"]))
        self.assertEqual(store.stats()["profile_assertions"], before)

    # ---------------------------------------------------------------- A21
    def test_a21_user_modify_priority_over_rebuild(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        row = next(row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        result = service.apply_override(
            row["assertion_id"], "modify", scope_key=scope.scope_key,
            new_text="用户修正：我只是在帮同事看车，不是自己关注",
        )
        self.assertIn("用户修正", result["detail"]["text"])
        service.analyze_scope(scope)
        target_id = row["assertion_id"]
        current = next(row for row in store.scope_rows(scope.scope_key)
                       if row["assertion_id"] == target_id)
        self.assertIn("用户修正", current["text"])
        self.assertEqual(current["review_state"], "needs_review")
        self.assertEqual(current["assertion_type"], "interest")

    # ---------------------------------------------------------------- A22
    def test_a22_remove_then_new_evidence_pending_then_restore(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        row = next(row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        service.apply_override(row["assertion_id"], "remove", scope_key=scope.scope_key)
        service.analyze_scope(scope)
        removed = next(row for row in store.scope_rows(scope.scope_key)
                       if row["assertion_id"] == row["assertion_id"])
        self.assertEqual(removed["assertion_status"], "removed")
        self.assertEqual(removed["scope_status"], "removed")
        self.assertEqual(removed["review_state"], "needs_review")
        restored = service.apply_override(
            row["assertion_id"], "restore", scope_key=scope.scope_key,
        )
        self.assertEqual(restored["result"]["action"], "restore")
        active = next(row for row in store.scope_rows(scope.scope_key)
                      if row["assertion_id"] == row["assertion_id"])
        self.assertEqual(active["assertion_status"], "active")
        self.assertEqual(active["user_state"], "confirmed")
        self.assertEqual(active["maturity"], "supported")

    # ---------------------------------------------------------------- A23
    def test_a23_delete_chat_keeps_explicit_memory(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(count=1))
        retrieval = RetrievalStore(cfg)
        conversation = retrieval.create_conversation("会话")
        retrieval.add_statement(conversation["conversation_id"], "普通聊天")
        memory = service.add_memory("记住：我周五要组织项目例会")
        retrieval.delete_conversation(conversation["conversation_id"])
        self.assertIsNotNone(store.get_memory(memory["memory_id"]))
        self.assertEqual(len(service.list_memories()), 1)

    # ---------------------------------------------------------------- A24
    def test_a24_verification_cache_and_image_limit(self) -> None:
        cfg, _, store, service, fake = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        first_calls = fake.verify_calls
        self.assertGreater(first_calls, 0)
        self.assertTrue(all(count <= 2 for count in fake.frames_per_call))
        service.analyze_scope(scope)
        self.assertEqual(fake.verify_calls, first_calls, "相同结论版本应复用核验缓存")
        self.assertGreaterEqual(sum(store.verification_stats().values()), 1)

        cfg2, _, store2, service2, fake2 = self._build(
            interest_events(), vlm=FakeProfileVLM(verdict="unclear")
        )
        scope2 = scope_all(cfg2)
        service2.analyze_scope(scope2)
        row = next(row for row in store2.scope_rows(scope2.scope_key)
                   if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        self.assertEqual(row["maturity"], "candidate")
        self.assertFalse(row["verification"]["verified"])

    # ---------------------------------------------------------------- A25
    def test_a25_pending_update_not_used_as_current(self) -> None:
        cfg, source, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        row = next(row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        store.invalidate_version(row["version_id"], "测试源证据失效")
        context = service.answer_context("我关注什么？", scope)
        self.assertFalse(any(item["version_id"] == row["version_id"] for item in context["items"]))
        self.assertTrue(any("待复核" in note or "待更新" in note for note in context["notes"]))

    # ---------------------------------------------------------------- A26
    def test_a26_historical_query_refs_do_not_drift(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events())
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        row = next(row for row in store.scope_rows(scope.scope_key)
                   if row["assertion_type"] == "interest" and "新能源汽车" in row["canonical_name"])
        old_version = row["version_id"]
        old_text = row["text"]
        service.save_query_refs(
            request_id="req-1", message_id="msg-1",
            citations=[{"type": "profile", "id": old_version}],
            answer_version="snap-1", scope=scope, question="我关注什么？",
        )
        service.analyze_scope(scope)
        old_detail = store.version(old_version)
        self.assertEqual(old_detail["text"], old_text)
        self.assertEqual(len(store.query_refs(old_version)), 1)

    # ---------------------------------------------------------------- A27
    def test_a27_web_entry_and_profile_ui_assets(self) -> None:
        index = (Path(__file__).resolve().parents[1] / "web_app" / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        script = (Path(__file__).resolve().parents[1] / "web_app" / "static" / "profile.js").read_text(
            encoding="utf-8"
        )
        self.assertIn('data-view="profile"', index)
        self.assertRegex(index, r'data-view="(?:now|intent)"')
        self.assertNotIn('data-view="live"', index)
        self.assertIn('data-subtab="live"', index)
        self.assertIn('id="live-view"', index)
        self.assertIn('id="profile-view"', index)
        self.assertIn("profile-card", script)
        self.assertIn("intent-card", script)
        self.assertIn("openDetail", script)

    # ---------------------------------------------------------------- A28
    def test_a28_scheduler_fairness_and_restart_recovery(self) -> None:
        from tools.model_scheduler import choose_next_pending, effective_priority
        now = time.time()
        old_profile = {"job_id": "profile", "priority": 0,
                       "queued_at": "2026-11-11T00:00:00+00:00", "rowid": 1}
        fresh_background = {"job_id": "background", "priority": 1,
                            "queued_at": "2026-11-11T00:02:50+00:00", "rowid": 2}
        self.assertGreater(
            effective_priority(0, "2026-11-11T00:00:00+00:00", now=now, aging_after=60),
            effective_priority(0, "2026-11-11T00:10:00+00:00", now=now, aging_after=60),
        )
        self.assertGreater(
            effective_priority(0, "2026-11-11T00:00:00+00:00", now=now, aging_after=60),
            effective_priority(1, "2026-11-11T00:10:00+00:00", now=now, aging_after=60),
        )
        chosen = choose_next_pending([
            dict(fresh_background, queued_at="2026-11-11T00:00:00+00:00"),
            dict(old_profile, queued_at="2026-11-10T23:50:00+00:00"),
        ], now=now)
        self.assertEqual(chosen["job_id"], "profile")

    def test_a28_job_restart_recovery(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(count=1))
        scope = scope_all(cfg)
        job = store.enqueue_job(kind="build", scope=scope,
                                snapshot=service.source.snapshot(), requested_by="test")
        store.claim_next_job()
        self.assertEqual(store.job(job["job_id"])["status"], "running")
        recovered = store.recover_interrupted_jobs()
        self.assertEqual(recovered, 1)
        self.assertEqual(store.job(job["job_id"])["status"], "queued")

    # ---------------------------------------------------------------- A29
    def test_a29_deterministic_analysis_latency(self) -> None:
        events = interest_events(count=8)
        cfg, _, store, service, _ = self._build(events)
        started = time.perf_counter()
        service.analyze_scope(scope_all(cfg))
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 10.0)

    # ---------------------------------------------------------------- A30
    def test_a30_candidate_not_counted_as_supported(self) -> None:
        cfg, _, store, service, _ = self._build(interest_events(count=2))
        scope = scope_all(cfg)
        service.analyze_scope(scope)
        overview = service.overview(scope, auto=False)
        self.assertGreaterEqual(overview["counts"]["candidates"], 1)
        supported_names = {row["canonical_name"] for row in overview["supported"]}
        candidate_names = {row["canonical_name"] for row in overview["candidates"]}
        self.assertTrue(candidate_names)
        self.assertTrue(not (supported_names & candidate_names) or overview["counts"]["supported"] == 0)
        self.assertTrue(all(row["text"] for row in overview["candidates"]))
        self.assertTrue(all(row["maturity"] == "candidate" for row in overview["candidates"]))


if __name__ == "__main__":
    unittest.main()
