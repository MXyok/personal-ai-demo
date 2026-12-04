"""Exercise live query wiring, device isolation and durable suggestion decisions."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from proactive.context_assembler import context_applies, rerank_candidates, resolve_recent_reference
from proactive.service import DecisionError, ProactiveService, evaluate
from retrieval.answer import AnswerBuilder
from retrieval.query import RetrievalResult, parse_plan
from retrieval.service import QueryProcessor
from retrieval.store import RetrievalStore
from tests.retrieval_fixture import build_fixture, make_config
from tests.test_retrieval_core import make_engine, simple_event
from web_app.layered import register_layered_routes


class OnlineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.now = datetime.now(timezone.utc)
        recent = (self.now - timedelta(minutes=2)).isoformat()
        self.context = {
            "device_id": "phone-01",
            "run_id": "run-test-1",
            "short": {
                "session_id": "session-1",
                "sessions": [{"session_id": "session-1", "end": recent,
                              "domain": "shopping_research", "apps": ["京东", "淘宝"]}],
                "dominant_short_term_intent": {
                    "summary": "对比相机续航", "entities": ["索尼 A6700"], "confidence": 0.9,
                    "event_ids": ["e1", "e2"], "evidence_frame_ids": ["frame-e1-0"],
                },
            },
            "long": {"text": "喜欢简明对比表 [F999]", "version": 4, "assertions": [
                {"label": "轻便", "dimension": "stable", "status": "active"},
                {"label": "过重", "dimension": "avoid", "status": "active"},
                {"label": "简明对比", "text": "喜欢简明对比表 [F999]", "dimension": "style", "status": "active"},
            ]},
        }
        self.event = {
            "device_id": "phone-01", "run_id": "run-test-1", "event_id": "e1",
            "end": recent, "status": "closed", "subject": "机主", "summary": "private-device-content",
        }
        self.state = {
            "device_id": "phone-01", "observed_at": self.now.isoformat(), "locked": False,
            "do_not_disturb": False, "in_call": False, "full_screen_video": False, "gaming": False,
        }
        self.proactive = ProactiveService(self.root / "proactive.sqlite3", cooldown_seconds=60)

    def test_recent_query_reaches_real_cards_and_keeps_evidence_markers(self) -> None:
        db = build_fixture(self.root, [
            simple_event("e1", self.event["end"], "查看索尼 A6700 电池续航", obj="索尼 A6700 电池"),
        ])
        config = make_config(self.root, db)
        source, index, engine = make_engine(config)
        store = RetrievalStore(config)
        scheduler = Mock()
        scheduler.health.return_value = {"ok": True}
        scheduler.stream_chat.return_value = {"message": {"content": "查阅了相机电池规格 [F1]。"}}
        answer = AnswerBuilder(config, source, scheduler)
        processor = QueryProcessor(config, store, index, engine, answer,
                                   layered=SimpleNamespace(context=lambda: self.context))
        self.addCleanup(processor.shutdown)
        conversation = store.create_conversation()
        question = "刚才那个相机电池怎么样？"
        request = store.create_request(
            conversation["conversation_id"], question, client_request_id=None, timezone=config.timezone,
        )
        processor.process(request["request_id"])
        plan = store.get_request(request["request_id"])["plan"]
        self.assertEqual(plan["original_question"], question)
        self.assertIn("索尼 A6700", plan["semantic_query"])
        payload = scheduler.stream_chat.call_args.args[0]
        prompt = payload["messages"][-1]["content"]
        self.assertIn("辅助偏好数据", prompt)
        self.assertIn("喜欢简明对比表 ［F999］", prompt)
        self.assertIn("[V1] 记录", prompt)
        self.assertNotIn("事件 e1", prompt)
        message = store.list_messages(conversation["conversation_id"])[-1]
        self.assertTrue(any(citation.get("marker") == "F1" for citation in message["citations"]))
        self.assertTrue(any("相关记录" in note["text"] for note in message["reasoning_notes"]))

    def test_reference_filters_and_reranking_preserve_claim_scope(self) -> None:
        config = make_config(self.root, self.root / "unused.sqlite3")
        plan = parse_plan("刚刚那款怎么样？", now=self.now, config=config)
        self.assertIs(resolve_recent_reference(plan, self.context, explicit_reference=True), plan)
        old = dict(self.context["short"]["sessions"][0], end=(self.now - timedelta(days=1)).isoformat())
        outdated = {**self.context, "short": {**self.context["short"], "sessions": [old]}}
        self.assertIs(resolve_recent_reference(plan, outdated), plan)
        self.assertFalse(context_applies(self.context, plan, {"all_devices": True}))
        other = parse_plan("选哪个最合适？", now=self.now, config=config, explicit_filters={"device_ids": ["other"]})
        self.assertFalse(context_applies(self.context, other, {}))
        plan = parse_plan("选哪个最合适？", now=self.now, config=config)
        items = [{"event_id": "e3", "score": 0.10, "summary": "过重"},
                 {"event_id": "e1", "score": 0.09, "summary": "轻便"}]
        result = RetrievalResult(plan, None, items, 2, "exact", "原排序", {})
        rerank_candidates(result, self.context)
        self.assertEqual([item["event_id"] for item in result.cards], ["e1", "e3"])
        self.assertEqual(result.total_hits, 2)

    def test_multi_entity_reference_can_replay_a_recent_session_without_hard_filters(self) -> None:
        config = make_config(self.root, self.root / "unused.sqlite3")
        plan = parse_plan("刚才看的那个是什么？", now=self.now, config=config)
        self.assertEqual(plan.intent, "topic_overview")
        end = (self.now - timedelta(days=1)).isoformat()
        focus = dict(self.context["short"]["dominant_short_term_intent"], entities=["相机", "电池", "续航", "商店"])
        context = {**self.context, "short": {"recent": [
            {"end": end, "dominant_short_term_intent": focus, "device_id": "phone-01", "run_id": "run-test-1"},
        ]}}
        self.assertIs(resolve_recent_reference(plan, context), plan)
        resolved = resolve_recent_reference(plan, context, allow_replay=True)
        self.assertEqual(resolved.time.preset, "history_replay")
        self.assertEqual([item["value"] for item in resolved.entities], ["相机", "电池", "续航"])
        self.assertTrue(all(item["kind"] == "session" for item in resolved.entities))
        context["short"]["recent"][0]["device_id"] = "other"
        self.assertIs(resolve_recent_reference(plan, context, allow_replay=True), plan)

    def test_lupe_manual_edits_suppress_legacy_and_cite_new_preference(self) -> None:
        from proactive.context_assembler import lupe_context
        db = build_fixture(self.root, [simple_event("e1", self.event["end"], "看了旅行计划")])
        config = make_config(self.root, db)
        source, _, engine = make_engine(config)
        plan = parse_plan("我的长期偏好是什么", now=self.now, config=config)
        result = engine.retrieve(plan)
        legacy = {"items": [{"name": name, "maturity": "supported", "text": "喜欢" + name}
                            for name in ("徒步", "露营", "酒店")]}
        context = {"long": {"version": 8, "assertions": [
            {"key": "hike", "label": "徒步", "status": "active", "dimension": "avoid", "manual_action": "negate"},
            {"key": "hotel", "label": "酒店", "text": "偏好安静的住宿", "status": "active",
             "dimension": "stable", "manual_action": "modify", "frame_ids": ["frame-e1-0"]},
        ], "corrections": [
            {"key": "camp", "label": "露营", "action": "remove"},
            {"key": "hike", "label": "徒步", "action": "negate"},
        ]}}
        merged = lupe_context(context, plan, legacy)
        self.assertTrue(all(item.get("provider") == "lupe" for item in merged["items"]))
        builder = AnswerBuilder(config, source)
        view = builder.build_context(result, plan.original_question, [], merged)
        self.assertNotIn("喜欢露营", view.text_block)
        self.assertNotIn("喜欢徒步", view.text_block)
        self.assertIn("偏好安静的住宿", view.text_block)
        answer = builder._respect_preference_corrections("你喜欢徒步。你喜欢露营。你偏好安静的住宿 [P1]。", view)
        self.assertNotIn("你喜欢", answer)
        hotel = next(item for item in merged["items"] if item["name"] == "酒店")
        claims, refs = builder.parse_claims(f"你偏好安静的住宿 [{hotel['marker']}]。", view)
        self.assertEqual(refs[0]["type"], "lupe")
        self.assertEqual(refs[0]["lupe_version"], 8)
        self.assertEqual(refs[0]["frame_ids"], ["frame-e1-0"])
        self.assertEqual(claims[0]["verification_status"], "unverified")

    def test_replay_evaluation_requires_same_origin_and_preserves_live_gate(self) -> None:
        anchor = self.now - timedelta(days=2)
        event = dict(self.event, end=anchor.isoformat())
        state = dict(self.state, observed_at=anchor.isoformat())
        self.assertEqual(self.proactive.observe(event, self.context, state)["reason"], "stale_or_unverified_state")
        snapshot = SimpleNamespace(device_id="phone-01", run_id="run-test-1", snapshot_id="s1")
        layered = SimpleNamespace(
            context=lambda **opts: {**self.context, "short": {
                **self.context["short"], "anchor": opts.get("anchor"), "as_of": anchor.isoformat(),
            }},
            proactive_enabled=True, proactive=self.proactive, scoped_events=lambda _: [],
            settings={}, config=SimpleNamespace(default_device_id="phone-01"),
            evaluate_proactive=lambda: self.proactive.observe(event, self.context, state, simulated_at=anchor),
        )
        app = FastAPI()
        register_layered_routes(app, SimpleNamespace(source=SimpleNamespace(snapshot=lambda: snapshot), layered=layered))
        client = TestClient(app)
        self.assertEqual(client.get("/api/live/state?anchor=latest_event").json()["view_as_of"], anchor.isoformat())
        self.assertEqual(client.post("/api/proactive/evaluate", headers={"Origin": "https://other.example"}).status_code, 403)
        evaluation = client.post("/api/proactive/evaluate").json()["evaluation"]
        self.assertEqual(evaluation["status"], "push")
        self.assertTrue(evaluation["simulation"])
        self.assertEqual(evaluation["event_time"], anchor.isoformat())
        pending = client.get("/api/proactive/suggestions").json()["suggestions"]
        self.assertEqual(pending[0]["id"], evaluation["id"])
        feedback = client.post(f"/api/proactive/suggestions/{evaluation['id']}/feedback", json={"action": "reject"})
        self.assertEqual(feedback.status_code, 200)
        self.assertEqual(client.get("/api/proactive/suggestions").json()["suggestions"], [])

    def test_telemetry_gate_precedes_prediction_and_reward(self) -> None:
        predict = Mock()
        reward = Mock()
        for index, state in enumerate([
            {**self.state, "locked": True},
            {**self.state, "gaming": True},
            {**self.state, "observed_at": "2021-01-01T00:00:00Z"},
            {**self.state, "in_call": "false"},
            {**self.state, "device_id": "other"},
            {},
        ]):
            result = self.proactive.observe(
                {**self.event, "event_id": f"invalid-{index}"}, self.context, state,
                predict=predict, reward=reward,
            )
            self.assertEqual(result["status"], "silent")
        predict.assert_not_called()
        reward.assert_not_called()

    def test_owner_and_unfinished_corroborated_intent_precede_models(self) -> None:
        predict = Mock()
        events = [
            ({**self.event, "subject": "第三方"}, self.context, "unverified_event"),
            ({**self.event, "completion": True}, self.context, "unverified_event"),
            (self.event, {**self.context, "short": {}}, "unsupported_intent"),
        ]
        for index, (event, context, reason) in enumerate(events):
            decision = self.proactive.observe({**event, "revision": index + 1}, context, self.state, predict=predict)
            self.assertEqual(decision["reason"], reason)
        predict.assert_not_called()

    def test_rank_reward_deduplicate_and_explicit_draft(self) -> None:
        predict = Mock(return_value=[
            {"kind": "notes", "session_score": 0.2, "preference_score": 0.2},
            {"kind": "compare", "session_score": 0.95, "preference_score": 0.6},
        ])
        reward = Mock(return_value={"acceptance_score": 0.8})
        offered = self.proactive.observe(self.event, self.context, self.state, predict=predict, reward=reward)
        self.assertEqual(offered["kind"], "compare")
        self.assertEqual(reward.call_args.args[-1]["kind"], "compare")
        self.assertNotIn("draft", offered)
        reopened = ProactiveService(self.proactive.path, cooldown_seconds=60)
        self.assertEqual(reopened.observe(self.event, self.context, self.state, predict=predict), offered)
        predict.assert_called_once()
        self.assertEqual(reopened.pending(device_id="other"), [])
        draft = reopened.feedback(offered["id"], "accept", device_id=self.event["device_id"])
        self.assertIn("对比维度", draft["draft"]["sections"])
        self.assertEqual(reopened.feedback(offered["id"], "accept"), draft)
        with self.assertRaisesRegex(DecisionError, "already_resolved"):
            reopened.feedback(offered["id"], "reject", reason="no_need")
        another_event = {**self.event, "event_id": "e2"}
        self.assertEqual(reopened.observe(another_event, self.context, self.state, predict=predict)["reason"],
                         "cooldown")
        self.assertNotIn(b"private-device-content", self.proactive.path.read_bytes())

    def test_concurrent_reservation_and_explicit_metrics(self) -> None:
        entered, leave = Event(), Event()

        def predict(*_):
            entered.set()
            self.assertTrue(leave.wait(3))
            return [{"kind": "compare", "acceptance_score": 0.9}]

        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(self.proactive.observe, self.event, self.context, self.state, predict=predict)
            try:
                self.assertTrue(entered.wait(3))
                competing = self.proactive.observe(
                    {**self.event, "event_id": "e2"}, self.context, self.state, predict=predict,
                )
                self.assertEqual(competing["reason"], "evaluation_in_progress")
            finally:
                leave.set()
            result = pending.result(3)
        self.proactive.feedback(result["id"], "reject", reason="no_need")
        self.assertEqual(self.proactive.metrics()["FD"], 1)
        metrics = evaluate([
            {"pushed": False, "needed": True}, {"pushed": False, "needed": False},
            {"pushed": True, "needed": False}, {"pushed": True, "needed": True, "accepted": True},
            {"pushed": False},
        ])
        self.assertEqual([metrics[key] for key in ("CD", "FD", "NR", "MN", "unlabeled")], [1, 1, 1, 1, 1])

    def test_web_projection_and_opt_in_feedback(self) -> None:
        source = SimpleNamespace(snapshot=lambda: SimpleNamespace(device_id="phone-01", run_id="run-test-1"))
        ctx = SimpleNamespace(source=source, layered=None)
        app = FastAPI()
        register_layered_routes(app, ctx)
        client = TestClient(app)
        self.assertEqual(client.get("/api/memory/layered").json(), {"enabled": False})
        self.assertEqual(client.get("/api/proactive/suggestions").status_code, 404)
        ctx.layered = SimpleNamespace(
            proactive_enabled=True, proactive=self.proactive, context=lambda: self.context,
        )
        self.assertEqual(client.get("/api/memory/layered").json()["short"]["event_ids"], ["e1", "e2"])
        pushed = self.proactive.observe(self.event, self.context, self.state)
        self.assertEqual(pushed["status"], "push")
        response = client.get("/api/mobile/proactive/suggestions").json()
        self.assertEqual(response["suggestions"][0]["id"], pushed["id"])
        forged = client.post(f'/api/proactive/suggestions/{pushed["id"]}/feedback',
                             headers={"Origin": "https://other.example"}, json={"action": "accept"})
        self.assertEqual(forged.status_code, 403)
        result = client.post(f'/api/proactive/suggestions/{pushed["id"]}/feedback',
                             json={"action": "ignore", "reason": "busy"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(client.get("/api/proactive/suggestions").json()["suggestions"], [])

    def test_accepted_draft_verifies_scope_and_fact_provenance_on_retries(self) -> None:
        device_id, run_id = self.event["device_id"], self.event["run_id"]
        snapshot = SimpleNamespace(device_id=device_id, run_id=run_id, snapshot_id="snapshot-1")
        source = Mock()
        source.snapshot.return_value = snapshot
        scoped_event = {
            **self.event, "owner_frame_ids": ["frame-e1-0", "new-frame"],
            "owner_evidence": [
                {"text": "对比 索尼 A6700 电池价格", "frame_ids": ["frame-e1-0"]},
                {"text": "建议后出现的新记录", "frame_ids": ["new-frame"]},
                {"text": "已移出确认范围的事实", "frame_ids": ["pending-frame"]},
            ],
        }
        events = Mock(return_value=[
            {**scoped_event, "event_id": "e2", "subject": "其他人", "owner_evidence": [
                {"text": "其他人的事实", "frame_ids": ["frame-e1-0"]},
            ]},
            scoped_event,
        ])
        app = FastAPI()
        register_layered_routes(app, SimpleNamespace(
            source=source,
            layered=SimpleNamespace(proactive_enabled=True, proactive=self.proactive, scoped_events=events),
        ))
        client = TestClient(app)
        offered = self.proactive.observe(self.event, self.context, self.state)
        url = f'/api/proactive/suggestions/{offered["id"]}/feedback'
        self.assertEqual(self.proactive.accepted_evidence(offered["id"], device_id=device_id, run_id=run_id), {})
        self.assertNotIn("draft", client.get("/api/proactive/suggestions").json()["suggestions"][0])
        events.assert_not_called()

        source.snapshot.return_value = SimpleNamespace(device_id=device_id, run_id="other-run", snapshot_id="snapshot-2")
        self.assertEqual(client.post(url, json={"action": "accept"}).status_code, 404)
        events.assert_not_called()
        source.snapshot.return_value = snapshot
        first = client.post(url, json={"action": "accept"}).json()["suggestion"]["draft"]
        second = client.post(url, json={"action": "accept"}).json()["suggestion"]["draft"]
        self.assertEqual(first, second)
        self.assertIn("对比 索尼 A6700 电池价格 [截图 1]", first["sections"])
        self.assertNotIn("建议后出现的新记录", str(first["sections"]))
        self.assertNotIn("其他人的事实", str(first["sections"]))
        self.assertEqual(first["evidence"], [{"event_id": "e1", "frame_id": "frame-e1-0"}])
        events.assert_called_with(snapshot)
        outcomes = self.proactive.verified_outcomes(device_id=device_id, run_id=run_id)
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0]["event_ids"], ["e1"])
        self.assertEqual(outcomes[0]["frame_ids"], ["frame-e1-0"])
        self.assertEqual(self.proactive.verified_outcomes(device_id=device_id, run_id="other-run"), [])
        self.assertFalse("索尼".encode() in self.proactive.path.read_bytes())

    def test_legacy_or_removed_evidence_returns_outline_without_verified_outcome(self) -> None:
        device_id, run_id = self.event["device_id"], self.event["run_id"]
        snapshot = SimpleNamespace(device_id=device_id, run_id=run_id, snapshot_id="snapshot-1")
        for legacy in (True, False):
            with self.subTest(legacy=legacy):
                service = ProactiveService(self.root / f"proactive-{legacy}.sqlite3")
                card = service.observe(self.event, self.context, self.state)
                if legacy:
                    with sqlite3.connect(service.path) as conn:
                        conn.execute("DROP TABLE decision_evidence")
                    service = ProactiveService(service.path)
                events = Mock(return_value=[])
                app = FastAPI()
                register_layered_routes(app, SimpleNamespace(
                    source=SimpleNamespace(snapshot=lambda: snapshot),
                    layered=SimpleNamespace(proactive_enabled=True, proactive=service, scoped_events=events),
                ))
                result = TestClient(app).post(f'/api/mobile/proactive/suggestions/{card["id"]}/feedback',
                                              json={"action": "accept"})
                self.assertEqual(result.status_code, 200)
                draft = result.json()["suggestion"]["draft"]
                self.assertEqual(draft["evidence"], [])
                self.assertIn("没有可核对", draft["sections"][0])
                self.assertEqual(service.verified_outcomes(device_id=device_id, run_id=run_id), [])
                self.assertEqual(events.call_count, 0 if legacy else 1)

class LiveOnlineTests(unittest.TestCase):
    def test_upload_wakes_formal_aggregation_and_projects_pirf(self):
        import time
        from threading import Thread
        from tests.test_live_ingest import live_fixture, png

        with tempfile.TemporaryDirectory() as tmp:
            memory = live_fixture(Path(tmp))
            stop = Event()
            app = FastAPI()
            register_layered_routes(app, SimpleNamespace(layered=memory, source=memory.source))
            threads = [Thread(target=target, args=(stop,), daemon=True)
                       for target in (memory.watch, memory.live.run)]
            for thread in threads:
                thread.start()
            try:
                with TestClient(app) as client:
                    response = client.post("/api/live/screenshots/test.png", content=png(),
                                           headers={"Content-Type": "image/png"})
                    self.assertEqual(response.status_code, 202, response.text)
                    started = time.monotonic()
                    while time.monotonic() - started < 10:
                        snapshot = client.get("/api/live/state")
                        self.assertEqual(snapshot.headers["Cache-Control"], "no-store")
                        state = snapshot.json()
                        if state["frames"] and state["frames"][0]["stage"] == "ingested":
                            break
                        time.sleep(.05)
                    self.assertEqual(state["frames"][0]["stage"], "ingested")
                    self.assertTrue(state["active_intent_id"])
                    self.assertEqual(state["recent_transitions"][0]["action"], "CREATE")
                    self.assertEqual(state["intent_threads"][0]["status"], "active")
                    self.assertTrue(state["intent_threads"][0]["evidence_frame_ids"])
            finally:
                stop.set()
                memory.wake_event.set()
                memory.live.ready.set()
                for thread in threads:
                    thread.join(timeout=3)
                memory.close()
