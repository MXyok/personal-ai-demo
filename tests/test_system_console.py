"""Integration checks for evaluation and managed service APIs."""
import json
from html.parser import HTMLParser
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from episodic_memory.storage import connect, init_db
from proactive.service import evaluate
from short_term.prompt_opt import build_cases, parse_ranking
from short_term.sessionizer import Event
from tests.test_profile_evolution import event
from tests.test_short_term import evidence
from tools.model_scheduler import create_app as create_scheduler_app
from user_profile.predictor_eval import parse_rating, rolling_evaluate
from web_app.evaluation import SAMPLE_CASES, register_evaluation_routes, recent_reports
from web_app.layered import _same_origin
from web_app.mobile import register_mobile_routes
from web_app.services import MOBILE_ROUTES, register_service_routes


def wait_for(callback, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := callback():
            return result
        time.sleep(0.03)
    raise AssertionError("state did not change")


def context(tmp_path, events=None):
    snapshot = SimpleNamespace(device_id="phone", run_id="run", snapshot_id="snap", state_version=7,
                               data_end=None, frame_count=3)
    raw = SimpleNamespace(get=lambda key, default=None: default, source=None)
    config = SimpleNamespace(root=tmp_path, raw=raw, scheduler_url="http://127.0.0.1:9999",
                             vlm_model="test-model", timezone="Asia/Shanghai")
    return SimpleNamespace(
        config=config, source=SimpleNamespace(snapshot=lambda: snapshot),
        layered=SimpleNamespace(
            root=tmp_path, settings=raw, evaluation_events=lambda _: events or [],
            context=lambda: {"device_id": "phone", "run_id": "run",
                             "long": {"version": 3, "text": "已保存偏好"},
                             "short": {"dominant_short_term_intent": {"summary": "查看订单"}}},
        ),
    )


def test_proactive_metrics_and_upload(tmp_path):
    metrics = evaluate([*SAMPLE_CASES, {"pushed": "true", "needed": True}, None])
    assert (metrics["CD"], metrics["NR"], metrics["MN"], metrics["FD"], metrics["wrong_direction"]) == (2, 1, 1, 1, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == metrics["false_alarm_rate"] == 0.5
    assert metrics["direction_accuracy"] == 2 / 3
    assert (metrics["total"], metrics["total_labeled"]) == (8, 6)
    assert metrics["invalid_rows"][0]["line"] == 7
    assert metrics["invalid_rows"][0]["fields"]["pushed"]
    assert len(evaluate([0] * 30)["invalid_rows"]) == 10
    assert evaluate([])["precision"] is None

    ctx = context(tmp_path)
    app = FastAPI()
    register_evaluation_routes(app, ctx, _same_origin)
    with TestClient(app) as client:
        endpoint = "/api/eval/proactive/run"
        template = client.get("/api/eval/proactive/template?download=1")
        assert template.status_code == 200 and "attachment" in template.headers["content-disposition"]
        assert client.post(endpoint, headers={"Origin": "http://other"}, json=SAMPLE_CASES).status_code == 403
        assert client.post(endpoint, json={"cases": SAMPLE_CASES}).json()["total_labeled"] == 6
        archive = json.dumps(SAMPLE_CASES, ensure_ascii=False).encode()
        assert client.post(endpoint, files={"file": ("示例.json", archive)}).json()["CD"] == 2
        payload = (json.dumps(SAMPLE_CASES[0]) + "\n\n" + "null\n").encode()
        jsonl = client.post(endpoint, files={"file": ("cases.jsonl", payload)}).json()
        assert jsonl["CD"] == 1 and jsonl["invalid_rows"][0]["line"] == 3
        malformed = client.post(endpoint, content=b'true\n???', headers={"Content-Type": "application/x-ndjson"})
        assert malformed.status_code == 422 and "第 2 行" in malformed.json()["detail"]
        assert client.post(endpoint, content=b" " * (5 * 1024 * 1024 + 1)).status_code == 413
        assert len(recent_reports(ctx)) == 3


def test_small_history_and_noisy_model_output():
    sessions = []
    for i in range(4):
        pair = [Event.from_evidence(evidence(f"{i}-{j}", i * 60 + j)) for j in range(2)]
        assert all(pair)
        sessions.append(("shopping_research", pair))
    cases = build_cases(sessions, candidate_count=20)["shopping_research"]
    assert len(cases) == 3
    assert 2 <= len(cases[0].candidates) < 20
    assert parse_ranking('回答：{"ranking":["2",1]}', 2) == [2, 1]
    assert parse_ranking('{"wrong":[2,1]}', 2) == []
    assert parse_ranking('{"ranking":[2,2]}', 2) == []
    assert parse_rating("评分如下\n<rating> 3.5 </rating>\n供参考") == 3.5
    assert parse_rating("<rating>5</rating>") == 5
    outputs = iter([ValueError(), 4, 3, 3])
    def predict(*_):
        value = next(outputs, 3)
        if isinstance(value, Exception):
            raise value
        return value

    report = rolling_evaluate([event(i, str(i)) for i in range(5)], predictor=predict, cutoff_every=2)
    assert report["count"] == 1 and report["parse_failures"] == 1
    assert report["parse_success_rate"] == 5 / 6 and report["effective_negative_count"] == 4
    assert report["ndcg"]["5"] is not None


def test_shared_slot_cancel_lupe_and_grpo(tmp_path, monkeypatch):
    rows = [event(i, f"个人偏好 {i}") for i in range(20)]
    ctx = context(tmp_path, rows)
    app = FastAPI()
    register_evaluation_routes(app, ctx, _same_origin)
    started, release = threading.Event(), threading.Event()
    priorities = []

    def chat(self, payload, *, priority, kind, request_id):
        priorities.append((priority, kind, request_id))
        started.set()
        assert release.wait(5)
        return {"message": {"content": "<rating>4</rating>"}}

    monkeypatch.setattr("web_app.evaluation.SchedulerClient.chat", chat)
    with TestClient(app) as client:
        try:
            assert client.post("/api/eval/lupe/run", headers={"Origin": "http://other"}).status_code == 403
            job = client.post("/api/eval/lupe/run", json={"max_cutoffs": 1})
            assert job.status_code == 202 and started.wait(5)
            path = "/api/eval/jobs/" + job.json()["job_id"]
            assert client.post("/api/eval/po4isr/run").status_code == 409
            assert client.get(path).json()["status"] == "running"
            assert client.post(path + "/cancel", headers={"Origin": "http://other"}).status_code == 403
            assert client.post(path + "/cancel").json()["cancel_requested"]
        finally:
            release.set()
        wait_for(lambda: client.get(path).json()["status"] == "canceled")
        assert not recent_reports(ctx)
        job = client.post("/api/eval/lupe/run", json={"max_cutoffs": 1})
        done = wait_for(lambda: (job_data if (job_data := client.get(
            "/api/eval/jobs/" + job.json()["job_id"]).json())["status"] == "done" else None))
        assert done["result"]["cutoff_count"] == 1 and recent_reports(ctx)[0]["data"]["kind"] == "lupe"
        assert all(priority == "background" and kind == "lupe_profile_predictor" for priority, kind, _ in priorities)
        preview = client.get("/api/eval/grpo/preview").json()
        assert preview["count"] == 1 and "个人偏好" not in json.dumps(preview, ensure_ascii=False)
        export = client.get("/api/eval/grpo/download")
        assert export.headers["content-disposition"].endswith('"lupe-grpo.jsonl"')
        assert len(export.text.splitlines()) == preview["count"]
        example = json.loads(export.text)
        assert example["extra_info"]["chunk_end"] < example["extra_info"]["target_time"]
        assert "个人偏好 15" not in example["prompt"][0]["content"]


def test_mobile_listener_and_episodic_projection(tmp_path, monkeypatch):
    app = FastAPI()
    app.state.main_port = 8768
    ctx = context(tmp_path)
    register_mobile_routes(app, ctx)
    for path, method in MOBILE_ROUTES.items():
        if path in {"/api/mobile/status", "/api/mobile/profile", "/api/mobile/events",
                    "/api/mobile/events/{run_id}/{event_id}"}:
            continue
        def placeholder(auto: bool = True, preset: str | None = None, start: str | None = None,
                        end: str | None = None, devices: str | None = None):
            return {"auto": auto}
        app.add_api_route(path, placeholder, methods=[method])

    db = Path(tmp_path, "episodic.sqlite3")
    with connect(db) as conn:
        init_db(conn)
    monkeypatch.setattr("web_app.services.EpisodicConfig.load", lambda _: SimpleNamespace(
        get=lambda key, default: default, db_path=db))
    register_service_routes(app, ctx, _same_origin)
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        port = candidate.getsockname()[1]
    with TestClient(app) as client:
        status = client.get("/api/mobile/status").json()
        assert status["main"]["port"] == 8768 and status["source"]["state_version"] == 7
        assert status["standalone"]["state"] == "stopped"
        assert client.get("/api/mobile/profile").json()["short"]["summary"] == "查看订单"
        start = "/api/mobile/service/start"
        assert client.post(start, json={"port": port}, headers={"Origin": "http://other"}).status_code == 403
        assert client.post(start, json={"port": 999}).status_code == 422
        assert client.post(start, json={"port": port}).status_code == 200
        try:
            wait_for(lambda: client.get("/api/mobile/status").json()["standalone"]["running"])
            base = f"http://127.0.0.1:{port}"
            with httpx.Client(base_url=base, trust_env=False) as native:
                assert native.get("/api/profile/overview?auto=1").json() == {"auto": False}
                assert native.get("/api/mobile/status").status_code == 200
                assert native.get("/static/harmony_preview.html").status_code == 200
                assert native.get("/api/mobile/profile").json()["long"]["version"] == 3
                assert native.get("/api/system/evaluation").status_code == 404
                assert native.post("/api/mobile/service/stop").status_code == 404
        finally:
            assert client.post("/api/mobile/service/stop").json()["running"] is False

        monkeypatch.setattr("web_app.services._local_json", lambda base, path:
                            {"service": "episodic_memory", "ok": True} if path == "/api/health" else {"events": 2})
        status = client.get("/api/episodic/status").json()
        assert status["external"] and status["port"] == 8770 and status["service_stats"]["events"] == 2
        assert status["sync"] == {"available": True, "screenshots": 0, "events": 0}
        assert client.post("/api/episodic/service/stop").status_code == 409


def test_scheduler_stats_route(tmp_path):
    config = SimpleNamespace(root=tmp_path, scheduler={"db": "scheduler.sqlite3"},
                             vlm_endpoint="http://127.0.0.1:8000", vlm_model="model")
    app = create_scheduler_app(config)
    from tools.model_scheduler import RUNTIME
    store = RUNTIME.store
    def enqueue(kind, priority):
        return store.enqueue(kind=kind, priority=priority, payload={}, request_id=None, model="model")

    completed = enqueue("earlier", "background")
    assert store.try_acquire(completed) == "running"
    store.finish(completed, "done", run_ms=77)
    running = enqueue("interactive", "interactive")
    assert store.try_acquire(running) == "running"
    for _ in range(22):
        enqueue("eval", "background")
    enqueue("inbox", "interactive")
    with TestClient(app) as client:
        stats = client.get("/stats").json()
        assert stats["interactive_pending"] == 1 and stats["background_pending"] == 22
        assert stats["running"][0]["kind"] == "interactive" and stats["running"][0]["elapsed_seconds"] >= 0
        assert stats["recent"][0]["run_ms"] == 77 and stats["completed"] == 1
        assert client.get("/healthz").json()["stats"]["pending_total"] == 23


def test_console_dom_ids_are_unique():
    ids = []

    class IDs(HTMLParser):
        def handle_starttag(self, tag, attrs):
            ids.extend(value for key, value in attrs if key == "id")

    document = Path(__file__).resolve().parents[1] / "web_app" / "static" / "index.html"
    IDs().feed(document.read_text(encoding="utf-8"))
    assert "proactive-eval-result" in ids
    assert len(ids) == len(set(ids))
