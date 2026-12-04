"""Regression coverage for phone capture, feedback and periodic optimization."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import json
import sqlite3
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from types import SimpleNamespace

from memory_core.hdc_bridge import HdcBridge, HdcError, parse_state
from memory_core.service import LayeredMemory, LupeOverrides
from proactive.context_assembler import apply_intent_thread, lupe_context, rerank_candidates
from proactive.hdc_executor import HdcExecutor
from proactive.service import ProactiveService
from retrieval.answer import AnswerBuilder
from retrieval.query import RetrievalResult, parse_plan
from retrieval.service import QueryProcessor
from retrieval.store import RetrievalStore
from short_term.intent_extractor import BASE_PROMPT
from short_term.prompt_opt import automatic_publish_block
from short_term.service import ShortTerm
from src.config import Settings
from tests.retrieval_fixture import build_fixture, make_config
from tests.test_live_ingest import live_fixture
from tests.test_retrieval_core import make_engine, simple_event
from user_profile.lupe_evolver import interactions
from user_profile.routine_memory import RoutineMemory, SCHEMA
from web_app.layered import register_layered_routes


class ClosureTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.now = datetime.now(timezone.utc).replace(microsecond=0)
        self.recent = (self.now - timedelta(minutes=1)).isoformat()

    def bridge(self, runner=None, *, present=True):
        config = Settings({"hdc": {"enabled": True}}, root=self.root)
        return HdcBridge(config, run=runner, which=lambda _: "/fake/hdc" if present else None)

    def test_hdc_offline_timeout_and_pinned_device(self):
        self.assertEqual(self.bridge(present=False).probe()["reason"], "hdc_unavailable")

        def timeout(args, **kwargs):
            raise TimeoutExpired(args, kwargs["timeout"])

        self.assertEqual(self.bridge(timeout).probe()["reason"], "hdc_timeout")
        replies = iter(["[Empty]", "one\ntwo", "one", "two"])
        bridge = self.bridge(lambda args, **_: CompletedProcess(args, 0, next(replies), ""))
        self.assertEqual(bridge.probe()["reason"], "no_device")
        self.assertEqual(bridge.probe()["reason"], "multiple_devices")
        self.assertTrue(bridge.probe()["connected"])
        self.assertEqual(bridge.probe()["reason"], "configured_device_offline")
        self.assertEqual(bridge.device_state(), {})

    def test_hdc_unknown_and_locked_states_fail_closed(self):
        locked = parse_state("screenOn: true", "", "ScreenLockWindow 0 10 3 1 1 0 1 0\nFocus window: 3",
                             "", "", "callState: 0")
        self.assertIs(locked["locked"], True)
        self.assertNotIn("in_call", locked)
        self.assertNotIn("gaming", locked)
        self.assertEqual(parse_state("screenOn: false", "", "", "", "", ""),
                         {"screen_on": False, "locked": True})

    def test_hdc_capture_merges_into_real_ingest_without_duplicate(self):
        memory = live_fixture(self.root)
        self.addCleanup(memory.close)
        image = BytesIO()
        Image.new("RGB", (32, 32), "blue").save(image, format="JPEG")
        probes = {
            "PowerManagerService": "screenOn: true",
            "3704": " * screenLocked      false       100\n * screenState true        screen on / off",
            "WindowManagerService": "notes 0 121 3 1 1 0 1 0\nFocus window: 3\nfullScreenVideo: false\ngaming: false",
            "AbilityManagerService": "topAbility: com.example.notes",
            "3203": "doNotDisturb: false",
            "4005": "CallState: 0\nRingingCallState: 0\nHasCall: 0",
        }

        def fake(args, **_):
            result = ""
            if args[1:] == ["list", "targets"]:
                result = "phone-serial"
            elif "recv" in args:
                Path(args[-1]).write_bytes(image.getvalue())
            elif args[-1].startswith("hidumper"):
                result = next((value for key, value in probes.items() if key in args[-1]), "")
            return CompletedProcess(args, 0, result, "")

        bridge = self.bridge(fake)
        first = bridge.capture(memory.live)
        self.assertTrue(first["state_complete"])
        self.assertEqual(first["state"]["foreground_package"], "com.example.notes")
        self.assertEqual(first["capture"], "received")
        self.assertEqual(bridge.capture(memory.live)["capture"], "filtered_duplicate")
        self.assertEqual(json.loads(bridge.state_path.read_text())["device_id"], "phone")
        self.assertTrue(memory.live.step())
        self.assertEqual(memory.microbatch.step(), 1)
        snapshot = memory.source.snapshot()
        self.assertEqual(snapshot.observed_seq, 1)

    def test_pirf_thread_reaches_query_prompt_and_reranking(self):
        db = build_fixture(self.root, [simple_event(
            "e1", self.recent, "比较索尼 A6700 拍摄续航", obj="索尼 A6700 电池",
        )])
        cfg = make_config(self.root, db)
        source, index, engine = make_engine(cfg)
        snapshot = source.snapshot()
        chosen = {"id": "pirf-camera", "status": "suspended", "updated_at": self.recent,
                  "description": "比较相机续航", "entities": ["索尼 A6700"],
                  "confidence": 0.9, "evidence_event_ids": ["e1"]}
        current = dict(chosen, id="pirf-delivery", status="active", description="检查快递", entities=["包裹"])
        context = {"device_id": snapshot.device_id, "run_id": snapshot.run_id,
                   "short": {"intent_threads": [current, chosen]}}
        store = RetrievalStore(cfg)
        scheduler = Mock()
        scheduler.health.return_value = {"ok": True}
        scheduler.stream_chat.return_value = {"message": {"content": "查阅了相机电池规格 [F1]。"}}
        processor = QueryProcessor(cfg, store, index, engine, AnswerBuilder(cfg, source, scheduler),
                                   layered=SimpleNamespace(context=lambda: context))
        self.addCleanup(processor.shutdown)
        conversation = store.create_conversation()["conversation_id"]
        request = store.create_request(conversation, "继续之前没做完的索尼 A6700",
                                       client_request_id=None, timezone=cfg.timezone)
        processor.process(request["request_id"])
        self.assertIn("比较相机续航", store.get_request(request["request_id"])["plan"]["semantic_query"])
        self.assertIn("pirf-camera", scheduler.stream_chat.call_args.args[0]["messages"][-1]["content"])
        plan = parse_plan("继续之前的相机对比", now=self.now, config=cfg)
        plan = apply_intent_thread(plan, chosen)
        result = RetrievalResult(plan, snapshot, [{"event_id": "e2", "score": 0.9, "summary": "其他"},
                                                  {"event_id": "e1", "score": 0.8, "summary": "电池"}],
                                 2, "exact", "baseline", {})
        rerank_candidates(result, dict(context, selected_intent_thread=chosen))
        self.assertEqual(result.cards[0]["event_id"], "e1")

    def test_pirf_lupe_merges_only_owner_frames_by_event(self):
        owner = {"id": "one", "event_id": "one", "status": "closed", "subject": "机主",
                 "owner_frame_ids": ["frame-1"], "action_kind": "search", "end": self.recent,
                 "concepts": ["摄影"]}
        other = dict(owner, id="two", event_id="two", subject="他人")
        other_frame = dict(owner, id="three", event_id="three", owner_frame_ids=["frame-3"])
        thread = {"description": "比较索尼相机", "entities": ["索尼相机"],
                  "evidence_event_ids": ["one", "two", "three", "one"], "evidence_frame_ids": ["frame-1"]}
        merged = LayeredMemory._intent_interactions([owner, other, other_frame], {}, [thread])
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0]["concepts"], ["摄影", "索尼相机"])
        self.assertEqual(merged[1]["concepts"], ["摄影"])
        self.assertEqual(merged[2]["concepts"], ["摄影"])

    def proactive_fixture(self):
        service = ProactiveService(self.root / "proactive.sqlite3", cooldown_seconds=0)
        routine = {"routine_id": "routine-1", "confidence": 0.95, "evidence_event_ids": ["e0"],
                   "evidence_frame_ids": ["frame-0"]}
        context = {"device_id": "phone", "run_id": "run", "routine_matches": [routine]}
        device = dict.fromkeys(("locked", "do_not_disturb", "in_call", "full_screen_video", "gaming"), False)
        device.update(device_id="phone", observed_at=self.now.isoformat())
        return service, context, device

    def test_routine_feedback_and_lupe_weak_negative_preserve_manual_confirm(self):
        service, context, device = self.proactive_fixture()
        snapshot = SimpleNamespace(device_id="phone", run_id="run")
        routine_path = self.root / "profile.sqlite3"
        with closing(sqlite3.connect(routine_path)) as conn, conn:
            conn.executescript(SCHEMA)
            conn.execute("INSERT INTO routine_patterns VALUES(?,?)",
                         ("routine-1", json.dumps(dict(routine_id="routine-1", confidence=0.95, status="active"))))
        routines = RoutineMemory(routine_path, service.routine_feedback)
        evidence = []
        for index, (action, reason) in enumerate((("ignore", ""), ("ignore", ""),
                                                  ("reject", "wrong_direction"), ("reject", "no_need"))):
            row = {"id": f"e{index + 1}", "event_id": f"e{index + 1}", "device_id": "phone", "run_id": "run",
                   "end": self.recent, "status": "closed", "subject": "机主",
                   "owner_frame_ids": [f"frame-{index + 1}"], "attribution_conflict": False, "disclaimer": False}
            decision = service.observe(row, context, device, reward=lambda *_: 0.99)
            self.assertEqual(decision["status"], "push")
            service.feedback(decision["id"], action, reason=reason)
            evidence.append(row)
            if index == 1:
                self.assertEqual(routines.list()[0]["confidence"], 0.87)
        self.assertEqual(routines.list()[0]["status"], "dormant")
        routines.override("routine-1", "confirm")
        self.assertEqual(routines.list()[0]["confidence"], 1)
        outcome = LayeredMemory._draft_interactions(service, snapshot, evidence, self.now + timedelta(seconds=1))
        self.assertEqual([item["feedback"] for item in outcome], ["reject"])
        self.assertEqual([item["rating"] for item in interactions(outcome)], [2])
        self.assertEqual(LayeredMemory._draft_interactions(service, snapshot, evidence[:1],
                                                        self.now + timedelta(seconds=1)), [])

    def test_qa_feedback_aggregates_one_vote_per_answer_and_spares_locked_rows(self):
        db = build_fixture(self.root, [simple_event("e1", self.recent, "轻便装备")])
        cfg = make_config(self.root, db)
        source, _, engine = make_engine(cfg)
        snapshot = source.snapshot()
        store = RetrievalStore(cfg)
        conv = store.create_conversation()["conversation_id"]
        plan = parse_plan("推荐合适装备", now=self.now, config=cfg)
        for i, vote in enumerate(("thumbs_down", "preference_inaccurate", "thumbs_up")):
            req = store.create_request(conv, "推荐", client_request_id=f"vote-{i}", timezone=cfg.timezone)["request_id"]
            result = engine.retrieve(plan, source_data=source.load_current())
            result.request_id = req
            snapshot_id, _ = store.save_snapshot(result)
            citations = [{"type": "lupe", "lupe_key": key, "display_summary": key, "lupe_dimension": dim}
                         for key, dim in (("light", "stable"), ("routine", "routine"))]
            mid = store.save_answer_message(req, conv, text="回答", claims=[], citations=citations,
                                            verification_status="verified", answer_version=snapshot_id)
            for _ in range(2):
                store.add_feedback(conversation_id=conv, request_id=req, message_id=mid, target_type="answer",
                                   target_id=req, kind=vote, comment="")
            self.assertEqual(len(store.layered_query_refs(req)), 2)
        with closing(sqlite3.connect(cfg.state_db)) as conn, conn:
            conn.execute("DELETE FROM schema_migrations WHERE version=2")
            conn.execute("DROP TABLE layered_query_refs")
        store = RetrievalStore(cfg)
        self.assertEqual(len(store.layered_query_refs(req)), 2)
        feedback = store.layered_feedback(snapshot.device_id, snapshot.run_id)
        self.assertEqual(feedback[("lupe_preference", "light")]["negative"], 2)
        self.assertEqual(feedback[("lupe_routine", "routine")]["positive"], 1)
        self.assertEqual(store.layered_feedback(snapshot.device_id, "different"), {})
        row = {"key": "light", "label": "轻便", "status": "active", "dimension": "stable"}
        context = {"qa_feedback": feedback, "long": {"assertions": [row]}}
        self.assertEqual(lupe_context(context, plan, None)["items"], [])
        row["locked"] = True
        self.assertEqual(lupe_context(context, plan, None)["items"][0]["provider_key"], "light")

        overrides = LupeOverrides(self.root / "overrides.sqlite3")
        layer = SimpleNamespace(overrides=lambda _: overrides)
        ctx = SimpleNamespace(layered=layer, source=source, store=store)
        app = FastAPI()
        register_layered_routes(app, ctx)
        self.addCleanup(ctx.phone.close)
        with TestClient(app) as client:
            root = f"/api/requests/{req}"
            refs = client.get(root + "/layered-refs").json()["refs"]
            self.assertEqual({ref["ref_key"] for ref in refs}, {"routine", "light"})
            body = {"kind": "lupe_preference", "key": "not-a-ref", "action": "negate"}
            self.assertEqual(client.post(root + "/layered-correction", json=body).status_code, 404)
            body.update(key="light", action="modify", text="喜欢轻便装备")
            self.assertEqual(client.post(root + "/layered-correction", json=body).status_code, 200)
            self.assertEqual(overrides.active()[0]["text"], "喜欢轻便装备")

    def test_interruption_after_model_call_suppresses_push(self):
        service, context, device = self.proactive_fixture()
        event = {"event_id": "new", "device_id": "phone", "run_id": "run", "end": self.recent,
                 "status": "closed", "subject": "机主", "owner_frame_ids": ["frame-0"]}
        changed = dict(device, in_call=True)
        decision = service.observe(event, context, device, reward=lambda *_: 0.99, current_state=lambda: changed)
        self.assertEqual((decision["status"], decision["reason"]), ("silent", "interruption"))

    def test_automatic_gate_requires_both_splits_and_gain(self):
        route = "new route"
        base = {"parse_success_rate": 1.0, "ndcg@5": 0.50}
        plus = {"parse_success_rate": 1.0, "ndcg@5": 0.54}
        validation = {BASE_PROMPT: {"domain": base}, route: {"domain": plus}}
        test = {"domain": {"baseline": base, "selected": plus}}
        routes = {"default": route}
        self.assertIsNone(automatic_publish_block(validation, test, routes, ["domain"], 0.03))
        test["domain"]["selected"] = dict(plus, parse_success_rate=0.9)
        self.assertEqual(automatic_publish_block(validation, test, routes, ["domain"], 0.03), "invalid_test_rankings")
        test["domain"]["selected"] = base
        self.assertEqual(automatic_publish_block(validation, test, routes, ["domain"], 0.03),
                         "insufficient_test_ndcg_gain")

    def test_automatic_schedule_is_background_and_rollback_cancels_publication(self):
        memory = live_fixture(self.root)
        self.addCleanup(memory.close)
        short = ShortTerm(self.root / "auto.sqlite3")
        memory.source = SimpleNamespace(snapshot=lambda: object())
        memory.stores = lambda _: (short, None)
        memory.model = Mock(return_value=lambda _: "")
        memory.settings.set("layered.po4isr_auto.min_new_sessions", 1)
        stop = Event()
        memory._schedule_po4isr(stop)
        self.assertIsNone(memory._auto_worker)
        at = datetime.now(timezone.utc).timestamp()
        with short._connection() as conn:
            conn.execute("INSERT INTO activity_sessions VALUES(?,?,?,?,?,?)", ("s", at, at, at, at, "sig"))

        entered, resume = Event(), Event()
        def optimize(*args, **kwargs):
            entered.set()
            resume.wait(3)
            kwargs["save"](self.now, {"status": "evaluated", "published": True}, {"default": "new"})

        with patch("short_term.prompt_opt.optimize", side_effect=optimize):
            memory._schedule_po4isr(stop)
            self.assertTrue(entered.wait(3))
            self.assertEqual(memory.po4isr_status(None)["state"], "running")
            self.assertEqual(short.rollback_prompts()["removed_routes"], 0)
            resume.set()
            memory._auto_worker.join(3)
        self.assertEqual(memory.model.call_args.args, ("po4isr_prompt_optimization",))
        summary = short.evaluation_summary()
        self.assertEqual(summary["prompts"], [])
        self.assertEqual(summary["latest"]["report"]["publish_blocked"], "cancelled")
        self.assertGreater(memory.po4isr_status(None)["cooldown_remaining_seconds"], 0)

    def test_hdc_transfer_acceptance_confirmation_and_audit(self):
        service, context, device = self.proactive_fixture()
        row = {"event_id": "e0", "device_id": "phone", "run_id": "run", "end": self.recent, "status": "closed",
               "subject": "机主", "owner_frame_ids": ["frame-0"],
               "owner_evidence": [{"frame_ids": ["frame-0"], "text": "笔记正文"}]}
        decision = service.observe(row, context, device)
        self.assertEqual(decision["status"], "push")
        bridge = Mock()
        bridge.target.side_effect = HdcError("no_device")
        snapshot = SimpleNamespace(device_id="phone", run_id="run", snapshot_id="snap")
        layer = SimpleNamespace(hdc=bridge, proactive=service, proactive_enabled=True,
                                _directory=lambda _: self.root, scoped_events=lambda _: [row])
        ctx = SimpleNamespace(layered=layer, source=SimpleNamespace(snapshot=lambda: snapshot))
        app = FastAPI()
        register_layered_routes(app, ctx)
        self.addCleanup(ctx.phone.close)
        with TestClient(app) as client:
            url = f"/api/proactive/suggestions/{decision['id']}"
            self.assertEqual(client.post(url + "/hdc", json={"confirmed": True, "format": "markdown"}).status_code, 409)
            feedback = client.post(url + "/feedback", json={"action": "accept"})
            self.assertEqual(feedback.status_code, 200)
            self.assertTrue(feedback.json()["suggestion"]["draft"]["evidence"])
            self.assertEqual(client.post(url + "/hdc", json={"confirmed": False, "format": "markdown"}).status_code, 422)
            bridge.target.assert_not_called()
            payload = {"confirmed": True, "format": "markdown"}
            self.assertEqual(client.post(url + "/hdc", json=payload).json()["fallback"], "web_download")
            bridge.target.side_effect = None
            bridge.target.return_value = "phone"
            bridge.command.side_effect = [HdcError("hdc_command_failed"), "FileTransfer finish"]
            sent = client.post(url + "/hdc", json=payload).json()
            self.assertTrue(sent["ok"])
            self.assertTrue(sent["path"].startswith("/data/local/tmp/"))
            self.assertTrue(client.post(url + "/hdc", json=payload).json()["already_sent"])
            row["owner_frame_ids"] = []
            self.assertEqual(client.post(url + "/hdc", json=payload).status_code, 409)
        with closing(sqlite3.connect(self.root / "hdc_execution.sqlite3")) as conn:
            self.assertEqual(conn.execute("SELECT status FROM hdc_execution_audit ORDER BY id").fetchall(),
                             [("failed",), ("sent",)])

    def test_hdc_calendar_send_survives_missing_handler(self):
        bridge = Mock()
        bridge.target.return_value = "target"
        bridge.command.side_effect = ["FileTransfer finish", HdcError("hdc_command_failed")]
        result = HdcExecutor(self.root / "audit.sqlite3", bridge).push(
            "a" * 32, {"kind": "calendar", "calendar_ics": "BEGIN:VCALENDAR\r\nEND:VCALENDAR", "evidence": [{}]}, "ics",
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["manual_import"])
        self.assertIn("aa start", bridge.command.call_args.args[1])
