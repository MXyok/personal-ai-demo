"""v2 情景记忆网页端：FastAPI + 单页前端。

启动：
    .venv_retrieval/bin/python em.py web --host 0.0.0.0 --port 8770

页面提供：状态概览、自然语言提问、多轮检索进度、回答引用、事件时间线、
证据截图（缩略图/大图）与每轮 Query/统计。
"""

from __future__ import annotations

import io
import logging
import threading
from contextlib import asynccontextmanager
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from episodic_memory.storage import sync_counts

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel

from episodic_memory.config import EpisodicConfig
from episodic_memory.orchestration import AskResult, Orchestrator
from episodic_memory.util import new_id, now_iso

LOGGER = logging.getLogger("episodic.web")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str
    max_rounds: int | None = None


@dataclass
class Job:
    job_id: str
    question: str
    max_rounds: int | None
    status: str = "queued"      # queued | running | done | error
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str = ""

    def public(self) -> dict[str, Any]:
        payload = {
            "job_id": self.job_id, "question": self.question, "status": self.status,
            "elapsed_s": round((self.finished_at or time.time()) - self.created_at, 1),
            "error": self.error, "result": self.result,
        }
        return payload


class WebState:
    def __init__(self, config: EpisodicConfig, orchestrator: Orchestrator) -> None:
        self.config = config
        self.orchestrator = orchestrator
        self.jobs: dict[str, Job] = {}
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="em-ask")
        self.warmup = "pending"
        self.warmup_error = ""
        self._thumbs: dict[str, bytes] = {}
        self._thumb_lock = threading.Lock()

    # ------------------------------------------------------------------ 预热
    def start_warmup(self) -> None:
        if not self.orchestrator.embedding.available:
            self.warmup = "disabled"
            return
        self.warmup = "loading"

        def run() -> None:
            started = time.perf_counter()
            try:
                self.orchestrator.embedding.encode_query("预热")
                self.warmup = "ready"
                LOGGER.info("Embedding 预热完成：%.1fs", time.perf_counter() - started)
            except Exception as exc:  # noqa: BLE001
                self.warmup = "error"
                self.warmup_error = str(exc)[:300]
                LOGGER.exception("Embedding 预热失败")

        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------------ 任务
    def submit(self, question: str, max_rounds: int | None) -> Job:
        job = Job(job_id=new_id("job"), question=question, max_rounds=max_rounds)
        self.jobs[job.job_id] = job
        self.executor.submit(self._run, job)
        return job

    def _run(self, job: Job) -> None:
        job.status = "running"
        try:
            result = self.orchestrator.ask(job.question, max_rounds=job.max_rounds)
            job.result = build_result(self.orchestrator, result)
            job.status = "done"
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("检索失败：%s", job.question)
            job.status = "error"
            job.error = f"{exc.__class__.__name__}: {exc}"
        finally:
            job.finished_at = time.time()

    # ------------------------------------------------------------------ 图片
    def thumbnail(self, screenshot_id: str, width: int = 320) -> bytes:
        shot = self.orchestrator.repo.get_screenshot(screenshot_id)
        if shot is None:
            raise HTTPException(404, detail="截图不存在")
        path = Path(shot["image_path"])
        if not path.is_file():
            raise HTTPException(404, detail="截图文件不存在")
        key = f"{path}:{path.stat().st_mtime_ns}:{width}"
        with self._thumb_lock:
            if key in self._thumbs:
                return self._thumbs[key]
        with Image.open(path) as image:
            image = image.convert("RGB")
            height = max(1, int(image.height * width / max(1, image.width)))
            image = image.resize((width, height))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=82)
            data = buffer.getvalue()
        with self._thumb_lock:
            if len(self._thumbs) > 800:
                self._thumbs.clear()
            self._thumbs[key] = data
        return data


def _shot_public(repo: Any, screenshot_id: str, **extra: Any) -> dict[str, Any] | None:
    shot = repo.get_screenshot(screenshot_id)
    if shot is None:
        return None
    understanding = repo.get_understanding(screenshot_id) or {}
    payload = {
        "screenshot_id": screenshot_id,
        "captured_at": shot["captured_at"],
        "app": understanding.get("app_name") or "",
        "summary": understanding.get("content_summary") or "",
        "thumb": f"/api/shot/{screenshot_id}/thumb",
        "image": f"/api/shot/{screenshot_id}/image",
        **extra,
    }
    return payload


def build_result(orchestrator: Orchestrator, result: AskResult) -> dict[str, Any]:
    repo = orchestrator.repo
    events = []
    for event in result.events:
        rows = repo.event_screenshots(event["event_id"])
        shots = [item for item in (
            _shot_public(repo, row["screenshot_id"], role=row["role"]) for row in rows
        ) if item]
        events.append({
            "event_id": event["event_id"],
            "title": event["title"],
            "summary": event["summary"],
            "start_time": event["start_time"],
            "end_time": event["end_time"],
            "confidence": round(float(event.get("confidence") or 0.0), 2),
            "screenshots": shots[:30],
        })
    hits = []
    for hit in result.hits[:40]:
        item = _shot_public(repo, hit.screenshot_id, score=round(hit.score, 5),
                            channels=sorted(hit.channels), origin=hit.origin)
        if item:
            hits.append(item)
    rounds = []
    for record in result.rounds:
        rounds.append({
            "round": record.round_no,
            "queries": [query.public() for query in record.queries],
            "stats": record.stats,
            "sufficient": bool((record.decision.get("sufficiency") or {}).get("sufficient")),
            "reason": (record.decision.get("sufficiency") or {}).get("reason", ""),
        })
    return {
        "query_id": result.query_id,
        "question": result.question,
        "answer": result.answer,
        "sufficient": result.sufficient,
        "gaps": result.gaps,
        "elapsed_s": round(result.elapsed_s, 1),
        "calls": result.calls,
        "stop_reason": result.plan.reason if result.plan else "",
        "events": events,
        "hits": hits,
        "rounds": rounds,
    }


def create_app(config: EpisodicConfig, *, orchestrator: Orchestrator | None = None,
               warmup: bool = True) -> FastAPI:
    state = WebState(config, orchestrator or Orchestrator(config))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.executor.shutdown(wait=False, cancel_futures=True)
        state.orchestrator.close()

    app = FastAPI(title="情景记忆 · Episodic Memory", docs_url=None, redoc_url=None,
                  lifespan=lifespan)
    app.state.em = state
    if warmup:
        state.start_warmup()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "episodic_memory", "time": now_iso(), "warmup": state.warmup}

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        return sync_counts(config.db_path)

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        data = state.orchestrator.status()
        return {
            "screenshots": data.get("screenshots", {}),
            "index": data.get("index", {}),
            "models": {
                "llm": config.get("llm.model"),
                "vision": config.get("vision.model"),
                "embedding": config.get("embedding.mode"),
            },
            "warmup": state.warmup,
            "warmup_error": state.warmup_error,
            "jobs": len(state.jobs),
            "db": data.get("db"),
        }

    @app.get("/api/cases")
    def cases() -> dict[str, Any]:
        from episodic_memory.cli import DEMO_QUESTIONS

        return {"questions": DEMO_QUESTIONS}

    @app.post("/api/ask")
    def ask(payload: AskRequest) -> dict[str, Any]:
        question = (payload.question or "").strip()
        if len(question) < 2:
            raise HTTPException(400, detail="问题太短")
        if len(question) > 500:
            raise HTTPException(400, detail="问题过长（最多 500 字）")
        rounds = payload.max_rounds
        if rounds is not None:
            rounds = max(1, min(8, int(rounds)))
        job = state.submit(question, rounds)
        return {"job_id": job.job_id, "status": job.status}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, Any]:
        found = state.jobs.get(job_id)
        if found is None:
            raise HTTPException(404, detail="任务不存在")
        return found.public()

    @app.get("/api/shot/{screenshot_id}/thumb")
    def shot_thumb(screenshot_id: str) -> Response:
        return Response(state.thumbnail(screenshot_id), media_type="image/jpeg")

    @app.get("/api/shot/{screenshot_id}/image")
    def shot_image(screenshot_id: str) -> Response:
        shot = state.orchestrator.repo.get_screenshot(screenshot_id)
        if shot is None:
            raise HTTPException(404, detail="截图不存在")
        path = Path(shot["image_path"])
        if not path.is_file():
            raise HTTPException(404, detail="截图文件不存在")
        suffix = path.suffix.lower()
        media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                 ".webp": "image/webp", ".bmp": "image/bmp"}.get(suffix, "application/octet-stream")
        return FileResponse(path, media_type=media)

    return app


def serve(config: EpisodicConfig, host: str | None = None, port: int | None = None,
          *, warmup: bool = True) -> None:
    import uvicorn

    host = host or str(config.get("web.host") or "0.0.0.0")
    port = int(port or config.get("web.port") or 8770)
    app = create_app(config, warmup=warmup)
    LOGGER.info("情景记忆网页端：http://%s:%s", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info", access_log=False)


__all__ = ["WebState", "build_result", "create_app", "serve"]
