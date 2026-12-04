"""共享 VLM 调度服务（问答优先、后台排队、可恢复审计）。

所有使用同一 Ollama VLM 的调用（Web 问答与事件聚合）都通过本服务的
``/v1/chat`` / ``/v1/chat/stream`` 进入同一个持久化队列：

* ``priority``：interactive=10，background=1，maintenance=0；非抢占，按优先级+FIFO；
* 并发默认 1，已经发往 Ollama 的调用允许完成；
* 作业状态、排队/执行耗时、模型身份写入独立 ``scheduler.sqlite3``；
* 进程重启时把旧的 pending/running 作业标记为 interrupted，不无限重放；
* 不在数据库事务内做网络调用。

启动::

    .venv_retrieval/bin/python -m tools.model_scheduler --config config/config.yaml \\
        --host 127.0.0.1 --port 8766
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
import os
import signal
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.config import RetrievalConfig  # noqa: E402
from retrieval.db import connect, init_db, utc_now  # noqa: E402
from retrieval.scheduler_client import queue_summary  # noqa: E402

LOGGER = logging.getLogger("retrieval.scheduler")
PRIORITIES = {"interactive": 10, "background": 1, "profile": 0, "maintenance": -1, "history": -2}


def _parse_ts(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def effective_priority(priority: int, queued_at: str | None, *, now: float | None = None,
                       aging_after: float = 90.0, aging_step: float = 60.0) -> float:
    """公平调度：等待超过 aging_after 的低优先任务按分钟获得提升。

    interactive=10 / background=1 / profile=0 / maintenance=-1 / history=-2；
    提升只用于排队顺序，不抢占已经在途的模型调用。画像增量等待 2–3 分钟后
    可以越过新到的事件聚合任务，避免低优先任务长期饥饿。
    """
    now = time.time() if now is None else float(now)
    wait = max(0.0, now - _parse_ts(queued_at))
    if wait <= aging_after:
        return float(priority)
    return float(priority) + (wait - aging_after) / max(1.0, aging_step)


def choose_next_pending(rows: list[Any], *, now: float | None = None) -> Any:
    """rows 需含 job_id/priority/queued_at/rowid；返回下一个应执行的作业。"""
    now = time.time() if now is None else float(now)
    if not rows:
        return None
    return sorted(
        rows,
        key=lambda row: (
            -effective_priority(int(row["priority"]), row["queued_at"], now=now),
            _parse_ts(row["queued_at"]),
            int(row["rowid"] if "rowid" in row.keys() else 0),
        ),
    )[0]


def _priority(value: Any) -> int:
    if isinstance(value, int):
        return value
    text = str(value or "background").strip().lower()
    if text in PRIORITIES:
        return PRIORITIES[text]
    try:
        return int(text)
    except ValueError:
        return 1


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    priority INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','running','done','error','canceled','interrupted')),
    model TEXT NOT NULL,
    request_id TEXT,
    payload_digest TEXT NOT NULL,
    image_count INTEGER NOT NULL DEFAULT 0,
    queued_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    lease_until TEXT,
    wait_ms INTEGER,
    run_ms INTEGER,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    error TEXT,
    result_chars INTEGER
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, priority, queued_at);
CREATE TABLE IF NOT EXISTS scheduler_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class JobStore:
    def __init__(self, db_path: str | Path, concurrency: int = 1, lease_seconds: int = 300) -> None:
        self.db_path = Path(db_path)
        self.concurrency = max(1, int(concurrency))
        self.lease_seconds = int(lease_seconds)
        self._lock = threading.RLock()
        self._payloads: dict[str, dict[str, Any]] = {}
        self._cancelled: set[str] = set()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        init_db(self.db_path)
        conn = connect(self.db_path)
        try:
            for statement in [part.strip() for part in _SCHEMA.split(";") if part.strip()]:
                conn.execute(statement)
            conn.commit()
            conn.execute(
                "UPDATE jobs SET status='interrupted', finished_at=?, error=COALESCE(error,'调度进程重启，作业未完成') "
                "WHERE status IN ('pending','running')",
                (utc_now(),),
            )
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ 作业
    def enqueue(
        self, *, kind: str, priority: Any, payload: dict[str, Any], request_id: str | None,
        model: str,
    ) -> str:
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        images = payload.get("messages") or []
        image_count = sum(len(message.get("images") or []) for message in images if isinstance(message, dict))
        job_id = "job-" + hashlib.sha256(
            f"{digest}|{time.time_ns()}".encode("utf-8")
        ).hexdigest()[:24]
        with self._lock:
            self._payloads[job_id] = payload
            conn = connect(self.db_path)
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO jobs(job_id,kind,priority,status,model,request_id,payload_digest,image_count,queued_at) "
                    "VALUES (?,?,?,'pending',?,?,?,?,?)",
                    (job_id, kind, _priority(priority), model, request_id, digest, image_count, utc_now()),
                )
                conn.commit()
            finally:
                conn.close()
        return job_id

    def try_acquire(self, job_id: str) -> str:
        """返回 running / pending / canceled / missing / failed。"""
        with self._lock:
            if job_id in self._cancelled:
                self.cancel(job_id, "客户端取消")
                return "canceled"
            conn = connect(self.db_path)
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
                if row is None:
                    return "missing"
                if row["status"] in {"done", "error", "canceled", "interrupted"}:
                    return str(row["status"])
                if row["status"] == "running":
                    return "running"
                running = conn.execute("SELECT COUNT(*) FROM jobs WHERE status='running'").fetchone()[0]
                if running >= self.concurrency:
                    conn.rollback()
                    return "pending"
                pending_rows = conn.execute(
                    "SELECT job_id,priority,queued_at,rowid FROM jobs "
                    "WHERE status='pending' ORDER BY queued_at ASC, rowid ASC LIMIT 100"
                ).fetchall()
                top = choose_next_pending(pending_rows)
                if top is None or top["job_id"] != job_id:
                    conn.rollback()
                    return "pending"
                now = utc_now()
                lease = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() + self.lease_seconds))
                conn.execute(
                    "UPDATE jobs SET status='running', started_at=?, lease_until=?, "
                    "wait_ms=CAST((julianday(?)-julianday(queued_at))*86400000 AS INTEGER) "
                    "WHERE job_id=?",
                    (now, lease, now, job_id),
                )
                conn.commit()
                return "running"
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def finish(
        self, job_id: str, status: str, *, result: dict[str, Any] | None = None,
        error: str | None = None, run_ms: int | None = None,
    ) -> None:
        with self._lock:
            conn = connect(self.db_path)
            try:
                queued = conn.execute("SELECT started_at FROM jobs WHERE job_id=?", (job_id,)).fetchone()
                started = queued["started_at"] if queued else None
                run_ms_value = run_ms
                if run_ms_value is None and started:
                    try:
                        from datetime import datetime
                        start_dt = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
                        run_ms_value = int((time.time() - start_dt.timestamp()) * 1000)
                    except ValueError:
                        run_ms_value = None
                result_text = ""
                prompt_tokens = output_tokens = None
                if result:
                    result_text = str((result.get("message") or {}).get("content") or "")
                    prompt_tokens = result.get("prompt_eval_count")
                    output_tokens = result.get("eval_count")
                conn.execute(
                    "UPDATE jobs SET status=?, finished_at=?, run_ms=?, prompt_tokens=?, output_tokens=?, "
                    "error=?, result_chars=? WHERE job_id=?",
                    (status, utc_now(), run_ms_value, prompt_tokens, output_tokens, error,
                     len(result_text), job_id),
                )
                conn.commit()
            finally:
                conn.close()
            self._payloads.pop(job_id, None)

    def cancel(self, job_id: str, reason: str = "") -> None:
        with self._lock:
            self._cancelled.add(job_id)
            conn = connect(self.db_path)
            try:
                conn.execute(
                    "UPDATE jobs SET status='canceled', finished_at=?, error=? "
                    "WHERE job_id=? AND status IN ('pending','running')",
                    (utc_now(), reason or "canceled", job_id),
                )
                conn.commit()
            finally:
                conn.close()

    def is_cancelled(self, job_id: str) -> bool:
        return job_id in self._cancelled

    def payload(self, job_id: str) -> dict[str, Any] | None:
        return self._payloads.get(job_id)

    def wait_turn(self, job_id: str, timeout: float) -> str:
        deadline = time.monotonic() + max(0.5, timeout)
        while time.monotonic() < deadline:
            state = self.try_acquire(job_id)
            if state in {"running", "done", "error", "canceled", "interrupted", "missing"}:
                return state
            time.sleep(0.05)
        return "timeout"

    def counts(self) -> dict[str, Any]:
        conn = connect(self.db_path, readonly=True)
        try:
            items = {
                str(row["status"]): int(row["n"])
                for row in conn.execute("SELECT status,COUNT(*) n FROM jobs GROUP BY status")
            }
            running = [
                dict(row)
                for row in conn.execute(
                    "SELECT job_id,kind,priority,started_at,model,request_id FROM jobs WHERE status='running'"
                )
            ]
            pending = [
                dict(row)
                for row in conn.execute(
                    "SELECT job_id,kind,priority,queued_at FROM jobs WHERE status='pending' "
                    "ORDER BY priority DESC, queued_at LIMIT 20"
                )
            ]
            return {"status_counts": items, "running": running, "pending_sample": pending,
                    "concurrency": self.concurrency}
        finally:
            conn.close()

    def stats(self) -> dict[str, Any]:
        conn = connect(self.db_path, readonly=True)
        try:
            conn.execute("BEGIN")
            counts = dict(conn.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status"))
            running = [
                dict(row) for row in conn.execute(
                    "SELECT kind,priority,started_at FROM jobs WHERE status='running' ORDER BY started_at"
                )
            ]
            foreground, background = conn.execute(
                "SELECT COUNT(CASE WHEN priority>=? THEN 1 END), COUNT(CASE WHEN priority<? THEN 1 END) "
                "FROM jobs WHERE status='pending'",
                (PRIORITIES["interactive"], PRIORITIES["interactive"]),
            ).fetchone()
            recent = [dict(row) for row in conn.execute(
                "SELECT kind,priority,status,wait_ms,run_ms,finished_at FROM jobs "
                "WHERE finished_at IS NOT NULL ORDER BY finished_at DESC,rowid DESC LIMIT 5"
            )]
            return queue_summary({"status_counts": counts, "running": running}, recent) | {
                "interactive_pending": foreground, "background_pending": background,
                "pending_counts_partial": False,
            }
        finally:
            conn.close()

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = connect(self.db_path, readonly=True)
        try:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT job_id,kind,priority,status,model,request_id,queued_at,started_at,finished_at,"
                    "wait_ms,run_ms,prompt_tokens,output_tokens,error,result_chars FROM jobs "
                    "ORDER BY queued_at DESC LIMIT ?",
                    (int(limit),),
                )
            ]
        finally:
            conn.close()


@dataclass
class SchedulerRuntime:
    config: RetrievalConfig
    store: JobStore
    upstream_url: str
    model: str
    request_timeout: float
    started_at: float


RUNTIME: SchedulerRuntime | None = None


class ChatRequest(BaseModel):
    payload: dict[str, Any]
    priority: str | int = "background"
    kind: str = "vlm"
    request_id: str | None = None


class CancelRequest(BaseModel):
    reason: str = ""


def _upstream_url(runtime: SchedulerRuntime, path: str) -> str:
    return runtime.upstream_url.rstrip("/") + path


def _check_model(runtime: SchedulerRuntime, payload: dict[str, Any]) -> str:
    model = str(payload.get("model") or "")
    if not model:
        raise HTTPException(status_code=400, detail={"error_code": "missing_model", "message": "payload 缺少 model"})
    if model != runtime.model:
        raise HTTPException(
            status_code=409,
            detail={
                "error_code": "model_mismatch",
                "message": f"调度器只允许配置模型 {runtime.model!r}，收到 {model!r}；不静默换模",
            },
        )
    return model


def create_app(config: RetrievalConfig | None = None) -> FastAPI:
    global RUNTIME
    config = config or RetrievalConfig.load()
    scheduler = config.scheduler
    db_path = Path(str(scheduler.get("db") or "data/retrieval/scheduler.sqlite3"))
    if not db_path.is_absolute():
        db_path = config.root / db_path
    store = JobStore(
        db_path,
        concurrency=int(scheduler.get("concurrency", 1)),
        lease_seconds=int(scheduler.get("lease_seconds", 300)),
    )
    RUNTIME = SchedulerRuntime(
        config=config,
        store=store,
        upstream_url=str(scheduler.get("upstream_url") or config.vlm_endpoint),
        model=str(scheduler.get("model") or config.vlm_model),
        request_timeout=float(scheduler.get("request_timeout_seconds", 300)),
        started_at=time.time(),
    )
    app = FastAPI(title="DSH Retrieval VLM Scheduler", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        runtime = RUNTIME
        assert runtime is not None
        return {
            "ok": True,
            "service": "model_scheduler",
            "model": runtime.model,
            "upstream_url": runtime.upstream_url,
            "uptime_seconds": round(time.time() - runtime.started_at, 1),
            "queue": runtime.store.counts(),
            "stats": runtime.store.stats(),
        }

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return store.stats()

    @app.get("/v1/model")
    def model_info() -> dict[str, Any]:
        runtime = RUNTIME
        assert runtime is not None
        try:
            response = requests.get(_upstream_url(runtime, "/v1/models"), timeout=10)
            response.raise_for_status()
            for item in response.json().get("data", []):
                if item.get("name") == runtime.model or item.get("model") == runtime.model:
                    return {"ok": True, "model": item}
            return JSONResponse(
                status_code=503,
                content={"ok": False, "error_code": "model_missing", "model": runtime.model},
            )
        except requests.RequestException as exc:
            return JSONResponse(
                status_code=503,
                content={"ok": False, "error_code": "ollama_unavailable", "message": str(exc)},
            )

    @app.get("/v1/jobs")
    def jobs(limit: int = 50) -> dict[str, Any]:
        runtime = RUNTIME
        assert runtime is not None
        return {"queue": runtime.store.counts(), "jobs": runtime.store.recent(limit)}

    @app.post("/v1/chat")
    def chat(request: ChatRequest) -> JSONResponse:
        runtime = RUNTIME
        assert runtime is not None
        model = _check_model(runtime, request.payload)
        if request.payload.get("stream"):
            raise HTTPException(status_code=400, detail={"error_code": "use_stream_endpoint",
                                                         "message": "stream=true 请使用 /v1/chat/stream"})
        job_id = runtime.store.enqueue(
            kind=request.kind, priority=request.priority, payload=request.payload,
            request_id=request.request_id, model=model,
        )
        state = runtime.store.wait_turn(job_id, runtime.request_timeout + 30)
        if state == "timeout":
            runtime.store.cancel(job_id, "排队等待超时")
            raise HTTPException(status_code=504, detail={"error_code": "queue_timeout", "job_id": job_id})
        if state != "running":
            row = runtime.store.recent(200)
            error = next((item for item in row if item["job_id"] == job_id), {})
            raise HTTPException(
                status_code=409,
                detail={"error_code": "job_not_running", "job_id": job_id, "state": state,
                        "error": error.get("error")},
            )
        started = time.perf_counter()
        try:
            response = requests.post(
                _upstream_url(runtime, "/v1/chat/completions"), json=request.payload,
                timeout=runtime.request_timeout,
            )
            if response.status_code >= 400:
                raise RuntimeError(f"vLLM HTTP {response.status_code}: {response.text[:500]}")
            result = response.json()
            if result.get("error"):
                raise RuntimeError(f"vLLM error: {result['error']}")
            runtime.store.finish(job_id, "done", result=result, run_ms=int((time.perf_counter() - started) * 1000))
            result["_scheduler"] = {"job_id": job_id, "wait_ms": _wait_ms(runtime, job_id),
                                    "run_ms": int((time.perf_counter() - started) * 1000)}
            return JSONResponse(content=result)
        except Exception as exc:  # noqa: BLE001
            runtime.store.finish(job_id, "error", error=str(exc), run_ms=int((time.perf_counter() - started) * 1000))
            raise HTTPException(status_code=502, detail={"error_code": "vllm_call_failed",
                                                         "job_id": job_id, "message": str(exc)}) from exc

    @app.post("/v1/chat/stream")
    def chat_stream(request: ChatRequest) -> StreamingResponse:
        runtime = RUNTIME
        assert runtime is not None
        model = _check_model(runtime, request.payload)
        payload = dict(request.payload)
        payload["stream"] = True
        job_id = runtime.store.enqueue(
            kind=request.kind, priority=request.priority, payload=payload,
            request_id=request.request_id, model=model,
        )
        state = runtime.store.wait_turn(job_id, runtime.request_timeout + 30)
        if state != "running":
            runtime.store.cancel(job_id, f"未能获得执行槽：{state}")
            raise HTTPException(status_code=504, detail={"error_code": "queue_timeout",
                                                         "job_id": job_id, "state": state})

        def generate() -> Iterator[bytes]:
            started = time.perf_counter()
            final: dict[str, Any] = {}
            buffer = ""
            finished = False
            try:
                with requests.post(
                    _upstream_url(runtime, "/v1/chat/completions"), json={**payload, "stream": True}, timeout=runtime.request_timeout,
                    stream=True,
                ) as response:
                    if response.status_code >= 400:
                        raise RuntimeError(f"vLLM HTTP {response.status_code}: {response.text[:500]}")
                    for raw in response.iter_lines(decode_unicode=True):
                        if runtime.store.is_cancelled(job_id):
                            break
                        if raw is None:
                            continue
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", errors="replace")
                        line = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, bytes) else raw.strip()
                        if not line or line.startswith(":" ) or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            finished = True
                            break
                        try:
                            item = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if item.get("error"):
                            raise RuntimeError(str(item["error"]))
                        choices = item.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        text = str(delta.get("content") or "")
                        buffer += text
                        if choices and choices[0].get("finish_reason") is not None:
                            final = item
                        event = {"message": {"content": text}, "done": bool(choices and choices[0].get("finish_reason"))}
                        yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                finished = True
            except Exception as exc:  # noqa: BLE001
                runtime.store.finish(job_id, "error", error=str(exc),
                                     run_ms=int((time.perf_counter() - started) * 1000))
                raise
            finally:
                if finished:
                    result = dict(final)
                    result.setdefault("choices", [{"message": {}}])[0].setdefault("message", {})["content"] = buffer
                    runtime.store.finish(job_id, "done", result=result,
                                         run_ms=int((time.perf_counter() - started) * 1000))
                elif not runtime.store.is_cancelled(job_id):
                    runtime.store.finish(job_id, "error", error="客户端中断或流异常",
                                         run_ms=int((time.perf_counter() - started) * 1000))

        return StreamingResponse(generate(), media_type="application/x-ndjson")

    @app.post("/v1/jobs/{job_id}/cancel")
    def cancel(job_id: str, request: CancelRequest | None = None) -> dict[str, Any]:
        runtime = RUNTIME
        assert runtime is not None
        runtime.store.cancel(job_id, (request.reason if request else "") or "client cancel")
        return {"ok": True, "job_id": job_id}

    return app


def _wait_ms(runtime: SchedulerRuntime, job_id: str) -> int | None:
    for item in runtime.store.recent(200):
        if item["job_id"] == job_id:
            return item.get("wait_ms")
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="共享 VLM 优先调度服务")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    config = RetrievalConfig.load(args.config)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    scheduler = config.scheduler
    host = args.host or str(scheduler.get("host") or "127.0.0.1")
    port = int(args.port or scheduler.get("port") or 8766)
    app = create_app(config)
    import uvicorn

    LOGGER.info("调度服务启动 http://%s:%s model=%s", host, port, config.vlm_model)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level, workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
