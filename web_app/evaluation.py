"""Browser evaluation routes and the shared background evaluation slot."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StrictBool

from proactive.service import evaluate, load_cases
from retrieval.scheduler_client import SchedulerClient
from retrieval.source import SourceUnavailable
from short_term.prompt_opt import build_cases, optimize
from user_profile.grpo_export import jsonl_lines, preview_examples
from user_profile.lupe_evolver import interactions
from user_profile.predictor_eval import FrozenPredictor, rolling_evaluate

LOGGER = logging.getLogger(__name__)
MAX_DATASET = 5 * 1024 * 1024
SAMPLE_CASES = [
    {"pushed": True, "needed": True, "accepted": True, "note": "确实需要且采纳，记为 CD"},
    {"pushed": True, "needed": True, "accepted": False, "note": "需要但建议方向不对"},
    {"pushed": True, "needed": False, "note": "不需要却推送，记为 FD"},
    {"pushed": False, "needed": True, "note": "需要却没推，记为 MN"},
    {"pushed": False, "needed": False, "note": "不需要且静默，记为 NR"},
    {"pushed": True, "needed": True, "accepted": True, "note": "收到所需提醒并采纳，记为 CD"},
]


class OptimizationBody(BaseModel):
    rounds: int = Field(1, ge=1, le=3)
    budget: int = Field(8, ge=1, le=20)
    candidate_count: int = Field(10, ge=2, le=20)
    publish: StrictBool = False


class BacktestBody(BaseModel):
    cutoff_every: int = Field(10, ge=1, le=100)
    max_cutoffs: int = Field(8, ge=1, le=20)


class JobCanceled(Exception):
    pass


class EvaluationJob:
    def __init__(self, kind: str) -> None:
        self.id = uuid4().hex
        self.kind = kind
        self.status = "running"
        self.cancel_requested = False
        self.committed = False
        self.lock = threading.RLock()
        self.logs: deque[str] = deque(maxlen=8)
        self.phase = "正在准备数据"
        self.completed = 0
        self.total: int | None = None
        self.model_calls = 0
        self.result: dict[str, Any] | None = None
        self.error: str | None = None

    def check(self) -> None:
        with self.lock:
            if self.cancel_requested:
                raise JobCanceled()

    def update(self, phase: str, completed: int = 0, total: int | None = None) -> None:
        with self.lock:
            self.check()
            if phase != self.phase:
                self.logs.append(phase)
            self.phase, self.completed, self.total = phase, completed, total

    def commit(self, action: Callable[[], None]) -> None:
        with self.lock:
            self.check()
            action()
            self.committed = True

    def cancel(self) -> None:
        with self.lock:
            if self.status == "running" and not self.committed and not self.cancel_requested:
                self.cancel_requested = True
                self.logs.append("已请求取消，等待当前模型调用结束")

    def public(self) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.id, "kind": self.kind, "status": self.status,
                "cancel_requested": self.cancel_requested, "phase": self.phase,
                "progress": {"completed": self.completed, "total": self.total, "model_calls": self.model_calls},
                "logs": list(self.logs), "result": self.result, "error": self.error,
            }


class EvaluationJobs:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, EvaluationJob] = {}
        self.worker: threading.Thread | None = None
        self.closing = False

    def active(self) -> dict[str, Any] | None:
        with self.lock:
            return next((job.public() for job in self.jobs.values() if job.status == "running"), None)

    def start(self, kind: str, action: Callable[[EvaluationJob], dict[str, Any]]) -> dict[str, Any]:
        with self.lock:
            if self.closing:
                raise HTTPException(503, detail="服务正在退出")
            if self.worker and self.worker.is_alive():
                raise HTTPException(409, detail="已有后台评测正在运行")
            job = EvaluationJob(kind)
            self.jobs[job.id] = job
            if len(self.jobs) > 20:
                self.jobs.pop(next(iter(self.jobs)))
            self.worker = threading.Thread(target=self._run, args=(job, action), name=f"eval-{kind}", daemon=True)
            self.worker.start()
            return job.public()

    def _run(self, job: EvaluationJob, action: Callable[[EvaluationJob], dict[str, Any]]) -> None:
        try:
            job.check()
            result = action(job)
            with job.lock:
                job.check()
                job.status, job.result = "done", result
        except JobCanceled:
            with job.lock:
                job.status = "canceled"
        except Exception:
            LOGGER.exception("Evaluation %s (%s) failed", job.id, job.kind)
            with job.lock:
                job.status = "canceled" if job.cancel_requested else "failed"
                if job.status == "failed":
                    job.error = "评测失败，请检查当前数据源和模型调度器后重试。"

    def get(self, job_id: str) -> EvaluationJob:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, detail="评测任务不存在，服务重启后请查看已保存报告")
        return job

    def close(self) -> None:
        with self.lock:
            self.closing = True
            for job in self.jobs.values():
                job.cancel()
            worker = self.worker
        if worker:
            worker.join(timeout=3)


def report_directory(ctx: Any) -> Path:
    if ctx.layered is not None:
        return ctx.layered.root / "reports"
    return ctx.config.root / "data" / "layered" / "reports"


def save_report(ctx: Any, kind: str, result: dict[str, Any]) -> None:
    directory = report_directory(ctx)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"{kind}-{stamp}-{uuid4().hex[:8]}.json"
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, ensure_ascii=False, indent=2)
        temporary.replace(directory / name)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recent_reports(ctx: Any) -> list[dict[str, Any]]:
    directory = report_directory(ctx)
    files = sorted(directory.glob("*.json"), key=lambda path: path.name.split("-", 1)[-1], reverse=True)
    # Keep the latest of each online evaluation visible even after repeated uploads.
    selected = list(files[:5])
    for prefix in ("lupe-", "proactive-"):
        latest = next((path for path in files if path.name.startswith(prefix)), None)
        if latest and latest not in selected:
            selected.append(latest)
    result = []
    for path in selected:
        try:
            result.append({"name": path.name, "data": json.loads(path.read_text("utf-8"))})
        except (OSError, ValueError):
            continue
    return result


def readiness(ctx: Any, snapshot: Any, short_store: Any) -> dict[str, Any]:
    sessions = short_store.training_sessions()
    cases = build_cases(sessions, candidate_count=2)
    return {
        "po4isr": {
            "sessions": len(sessions), "cases": sum(map(len, cases.values())),
            "eligible_domains": sum(len(rows) >= 3 for rows in cases.values()),
        },
        "lupe": {"interactions": len(interactions(ctx.layered.evaluation_events(snapshot)))},
    }


def _snapshot(ctx: Any) -> Any:
    if ctx.layered is None:
        raise HTTPException(404, detail="未启用分层记忆")
    try:
        return ctx.source.snapshot()
    except SourceUnavailable as exc:
        raise HTTPException(503, detail="当前设备事件不可用") from exc


def _events(ctx: Any) -> list[dict[str, Any]]:
    snapshot = _snapshot(ctx)
    try:
        return ctx.layered.evaluation_events(snapshot)
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise HTTPException(503, detail="暂时无法读取已同步的事件") from exc


def _infer(ctx: Any, job: EvaluationJob, client: SchedulerClient, kind: str, prompt: str) -> str:
    job.check()
    with job.lock:
        job.model_calls += 1
    model_setting = "layered.predictor_model" if kind == "lupe_profile_predictor" else "layered.model"
    model = str(ctx.layered.settings.get(model_setting) or ctx.config.vlm_model)
    response = client.chat(
        {"model": model, "messages": [{"role": "user", "content": prompt}],
         "temperature": 0, "max_tokens": 1024, "stream": False},
        priority="background", kind=kind, request_id=job.id,
    )
    job.check()
    choices = response.get("choices") or []
    message = choices[0].get("message") if choices else response.get("message")
    return str((message or {}).get("content") or "")


async def _dataset(request: Request) -> tuple[str, bool]:
    content_type = request.headers.get("content-type", "")
    multipart = content_type.lower().startswith("multipart/form-data")
    # Bound the full request before decoding or parsing any part.
    limit = MAX_DATASET + (65536 if multipart else 0)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, detail="数据集不可超过 5 MB")
        data.extend(chunk)
    jsonl = content_type.split(";", 1)[0].lower() in {"application/jsonl", "application/x-ndjson"}
    if multipart:
        try:
            header = b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n"
            message = BytesParser(policy=policy.default).parsebytes(header + data)
            parts = list(message.iter_parts())
            if message.defects or len(parts) != 1 or parts[0].get_content_disposition() != "form-data":
                raise ValueError()
            part = parts[0]
            if part.defects or part.get_param("name", header="content-disposition") != "file":
                raise ValueError()
            filename = part.get_filename() or ""
            suffix = Path(filename).suffix.lower()
            if suffix not in {".json", ".jsonl"}:
                raise ValueError()
            data = part.get_payload(decode=True)
            if data is None:
                raise ValueError()
            jsonl = suffix == ".jsonl"
        except (TypeError, ValueError, UnicodeError) as exc:
            raise HTTPException(422, detail="请在 file 字段上传一个 .json 或 .jsonl 文件") from exc
    if len(data) > MAX_DATASET:
        raise HTTPException(413, detail="数据集不可超过 5 MB")
    try:
        return data.decode("utf-8-sig"), jsonl
    except UnicodeError as exc:
        raise HTTPException(422, detail="数据集必须使用 UTF-8 编码") from exc


def register_evaluation_routes(app: Any, ctx: Any, origin_check: Callable[[Request], None]) -> None:
    jobs = ctx.evaluation_jobs = EvaluationJobs()

    @app.get("/api/eval/proactive/template")
    def template(download: bool = False) -> JSONResponse:
        headers = {"Content-Disposition": 'attachment; filename="proactive-template.json"'} if download else {}
        return JSONResponse(SAMPLE_CASES, headers=headers)

    @app.post("/api/eval/proactive/run")
    async def proactive_run(request: Request) -> dict[str, Any]:
        origin_check(request)
        content, jsonl = await _dataset(request)

        def score() -> dict[str, Any]:
            try:
                result = evaluate(load_cases(content, jsonl=jsonl))
            except (ValueError, RecursionError) as exc:
                raise HTTPException(422, detail=f"数据集格式错误：{exc}") from exc
            if result["total"] == 0:
                raise HTTPException(422, detail="数据集至少需要一条样本")
            report = {"kind": "proactive", "created_at": datetime.now(timezone.utc).isoformat(), **result}
            save_report(ctx, "proactive", report)
            return report

        return await run_in_threadpool(score)

    @app.post("/api/eval/po4isr/run", status_code=202)
    def po4isr_run(request: Request, body: OptimizationBody = OptimizationBody()) -> dict[str, Any]:
        origin_check(request)
        snapshot = _snapshot(ctx)

        def work(job: EvaluationJob) -> dict[str, Any]:
            store, _ = ctx.layered.stores(snapshot)
            client = SchedulerClient(ctx.config.scheduler_url, timeout=360)
            try:
                return optimize(
                    store, lambda prompt: _infer(ctx, job, client, "po4isr_prompt_optimization", prompt),
                    as_of=datetime.now(timezone.utc), rounds=body.rounds, budget=body.budget,
                    candidate_count=body.candidate_count, publish=body.publish, batch_size=4,
                    save=lambda as_of, report, routes: job.commit(lambda: store.save_evaluation(as_of, report, routes)),
                    progress=job.update,
                )
            finally:
                client.close()

        return jobs.start("po4isr", work)

    @app.post("/api/eval/lupe/run", status_code=202)
    def lupe_run(request: Request, body: BacktestBody = BacktestBody()) -> dict[str, Any]:
        origin_check(request)
        snapshot = _snapshot(ctx)

        def work(job: EvaluationJob) -> dict[str, Any]:
            client = SchedulerClient(ctx.config.scheduler_url, timeout=360)
            try:
                result = rolling_evaluate(
                    ctx.layered.evaluation_events(snapshot),
                    predictor=FrozenPredictor(lambda prompt: _infer(ctx, job, client, "lupe_profile_predictor", prompt)),
                    cutoff_every=body.cutoff_every, max_cutoffs=body.max_cutoffs,
                    progress=lambda index, total: job.update("按时间切分回测", index, total),
                )
                report = {"kind": "lupe", "created_at": datetime.now(timezone.utc).isoformat(),
                          "device_id": snapshot.device_id, "run_id": snapshot.run_id, **result}
                job.commit(lambda: save_report(ctx, "lupe", report))
                return report
            finally:
                client.close()

        return jobs.start("lupe", work)

    @app.get("/api/eval/jobs/{job_id}")
    def job_status(job_id: str, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return jobs.get(job_id).public()

    @app.post("/api/eval/jobs/{job_id}/cancel")
    def job_cancel(job_id: str, request: Request) -> dict[str, Any]:
        origin_check(request)
        job = jobs.get(job_id)
        job.cancel()
        return job.public()

    @app.get("/api/eval/routines")
    def routine_evaluation(response: Response):
        from zoneinfo import ZoneInfo
        from user_profile.routine_memory import evaluate_routines

        response.headers["Cache-Control"] = "no-store"
        return evaluate_routines(_events(ctx), datetime.now(ZoneInfo(ctx.config.timezone)),
                                 **ctx.layered.routine_settings())

    @app.get("/api/eval/grpo/preview")
    def grpo_preview(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return preview_examples(_events(ctx))

    @app.get("/api/eval/grpo/download")
    def grpo_download(request: Request) -> StreamingResponse:
        origin_check(request)
        return StreamingResponse(jsonl_lines(_events(ctx)), media_type="application/x-ndjson", headers={
            "Content-Disposition": 'attachment; filename="lupe-grpo.jsonl"', "Cache-Control": "no-store",
        })
