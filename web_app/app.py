"""同源 FastAPI 后端：问答、SSE、卡片分页、事件/证据、会话、反馈。

启动::

    .venv_retrieval/bin/python -m web_app --config config/config.yaml \
        --host 0.0.0.0 --port 8765

无登录、无身份校验、无用户选择；服务配置中的唯一用户。媒体只按数据库中的
证据版本 -> SHA-256 映射到允许的证据池，拒绝任意路径。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from retrieval.answer import AnswerBuilder
from retrieval.config import RetrievalConfig
from retrieval.db import db_stats
from retrieval.index import RetrievalIndex
from retrieval.media import MediaUnavailable, ensure_thumbnail, original_path
from retrieval.query import QueryEngine
from retrieval.scheduler_client import SchedulerClient
from retrieval.service import QueryProcessor
from retrieval.source import SourceReader, SourceUnavailable
from retrieval.store import RetrievalStore, StoreError
from user_profile.config import ProfileConfig
from user_profile.jobs import ProfileJobRunner
from user_profile.service import ProfileService
from user_profile.store import ProfileStore, ProfileStoreError
from user_profile.vlm import ProfileVLM

LOGGER = logging.getLogger("retrieval.web")
ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ConversationBody(BaseModel):
    title: str = Field(default="新对话", max_length=80)


class QueryBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    client_request_id: str | None = Field(default=None, max_length=120)
    timezone: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    reference: dict[str, Any] = Field(default_factory=dict)
    use_layered_context: bool = True


class StatementBody(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class ClarificationBody(BaseModel):
    event_version_id: str = Field(min_length=1, max_length=120)


class FeedbackBody(BaseModel):
    conversation_id: str | None = None
    request_id: str | None = None
    message_id: str | None = None
    target_type: str = Field(default="answer", max_length=30)
    target_id: str = Field(default="", max_length=200)
    kind: str = Field(default="correction", max_length=30)
    comment: str = Field(default="", max_length=4000)
    suggested_text: str = Field(default="", max_length=4000)
    original: dict[str, Any] = Field(default_factory=dict)


class ProfileFiltersBody(BaseModel):
    filters: dict[str, Any] = Field(default_factory=dict)
    auto: bool = True


class ProfileOverrideBody(BaseModel):
    action: str = Field(min_length=1, max_length=20)
    scope_key: str = Field(min_length=1, max_length=80)
    new_text: str = Field(default="", max_length=4000)
    note: str = Field(default="", max_length=1000)


class ProfileMemoryBody(BaseModel):
    statement: str = Field(min_length=1, max_length=4000)
    effective_from: str | None = None
    effective_to: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    explicit_remember: bool = True


class ConceptMergeBody(BaseModel):
    from_id: str = Field(min_length=1, max_length=100)
    into_id: str = Field(min_length=1, max_length=100)
    basis: str = Field(default="用户合并", max_length=1000)


class ConceptSplitBody(BaseModel):
    concept_id: str = Field(min_length=1, max_length=100)
    alias: str = Field(min_length=1, max_length=100)
    new_name: str = Field(min_length=1, max_length=80)
    basis: str = Field(default="用户拆分", max_length=1000)


class Context:
    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.source = SourceReader(
            config.source_db,
            evidence_root=config.source_db.parent / "evidence",
            configured_device_id=config.default_device_id,
            configured_run_id=config.source_run_id,
        )
        self.index = RetrievalIndex(config, self.source)
        self.store = RetrievalStore(config)
        self.store.recover_interrupted()
        self.engine = QueryEngine(config, self.source, self.index)
        self.scheduler = SchedulerClient(config.scheduler_url, timeout=config.answer_timeout_seconds + 30)
        self.answer = AnswerBuilder(config, self.source, self.scheduler)
        # 画像层：独立 profile_* 表，源事件库只读；构建/更新在后台任务中。
        self.profile_config = ProfileConfig.load(config)
        self.profile_store = None
        self.profile_service = None
        self.profile_runner = None
        self.layered = None
        self._layered_stop = threading.Event()
        self._layered_thread = None
        self._live_thread = None
        self._live_lock = threading.Lock()
        self._hdc_thread = None
        self._hdc_wake = threading.Event()
        self._hdc_pipeline_lock = threading.Lock()
        if config.raw and config.raw.get("layered.enabled") is True:
            from memory_core.service import LayeredMemory

            self.layered = LayeredMemory(config.raw.source, source=self.source)
        if self.profile_config.enabled:
            self.profile_store = ProfileStore(config, self.profile_config)
            self.profile_vlm = ProfileVLM(
                self.profile_config, config, self.source,
                SchedulerClient(config.scheduler_url, timeout=max(
                    config.answer_timeout_seconds + 30,
                    self.profile_config.verification_timeout_seconds + 30,
                )),
            )
            self.profile_service = ProfileService(
                config, self.profile_config, self.source, self.profile_store,
                vlm=self.profile_vlm,
            )
            self.profile_runner = ProfileJobRunner(
                self.profile_service, self.profile_store, self.profile_config
            )
        self.processor = QueryProcessor(
            config, self.store, self.index, self.engine, self.answer,
            profile=self.profile_service, layered=self.layered,
        )
        self.started_at = time.time()
        self._warm_started = False

    def start_background(self) -> None:
        self.index.start_watcher()
        if self.profile_runner is not None and self.profile_config.auto_build:
            self.profile_runner.start()
        if self.layered is not None and self._layered_thread is None:
            self._layered_thread = threading.Thread(
                target=self._watch_layered, name="layered-memory", daemon=True,
            )
            self._layered_thread.start()
            if self.layered.live is not None:
                self._live_thread = threading.Thread(
                    target=self.layered.live.run, args=(self._layered_stop,), name="live-ingest", daemon=True,
                )
                self._live_thread.start()
        if self.layered is not None and self.layered.hdc is not None and self._hdc_thread is None:
            self._hdc_thread = threading.Thread(target=self._watch_hdc, name="hdc-bridge", daemon=True)
            self._hdc_thread.start()
        if not self._warm_started:
            self._warm_started = True

            def warm() -> None:
                try:
                    self.index.embedder.ensure_loaded()
                    self.index.sync(force=True)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("embedding 预热失败：%s", exc)

            threading.Thread(target=warm, name="embedding-warmup", daemon=True).start()

    def enable_live_ingest(self) -> Any:
        """动态开启实时截图摄取与后台 OCR/VLM 工作线程（无需重启服务）。"""
        if self.layered is None:
            return None
        with self._live_lock:
            if self.layered.live is None:
                from memory_core.live_ingest import LiveIngestService

                self.layered.live = LiveIngestService(self.layered.config, wake=self.layered.wake_event)
            if self._live_thread is None or not self._live_thread.is_alive():
                self._live_thread = threading.Thread(
                    target=self.layered.live.run, args=(self._layered_stop,), name="live-ingest", daemon=True,
                )
                self._live_thread.start()
            return self.layered.live

    def capture_hdc(self, *, periodic=False) -> dict:
        from memory_core.formal_watch import FormalMicroBatch

        layered = self.layered
        bridge = layered.hdc
        status = bridge.probe()
        if not status["connected"]:
            return status
        try:
            with self._hdc_pipeline_lock:
                snapshot = self.source.snapshot()
                settings = layered.settings
                if (snapshot.device_id, snapshot.stream_id) != (
                    settings.get("layered.formal_watch.device_id"), settings.get("layered.formal_watch.stream_id")
                ):
                    return {**status, "capture": "source_mismatch"}
                if layered.microbatch is None:
                    batch = FormalMicroBatch(self.config)
                    self.enable_live_ingest()
                    layered.microbatch = batch
                else:
                    self.enable_live_ingest()
        except (SourceUnavailable, OSError, ValueError) as exc:
            LOGGER.warning("hdc 微批初始化失败 (%s)", type(exc).__name__)
            return {**status, "capture": "pipeline_unavailable"}
        result = bridge.capture(layered.live, periodic=periodic)
        layered.wake_event.set()
        return result

    def _watch_hdc(self) -> None:
        bridge = self.layered.hdc
        while not self._layered_stop.is_set():
            self._hdc_wake.clear()
            try:
                if bridge.enabled:
                    self.capture_hdc(periodic=True)
                else:
                    bridge.probe()
            except Exception as exc:
                LOGGER.warning("hdc 设备轮询失败 (%s)", type(exc).__name__)
            self._hdc_wake.wait(bridge.poll_seconds)

    def _watch_layered(self) -> None:
        try:
            self.layered.watch(self._layered_stop)
        finally:
            self.layered.close()

    def close(self) -> None:
        if hasattr(self, "evaluation_jobs"):
            self.evaluation_jobs.close()
        if hasattr(self, "mobile_listener"):
            self.mobile_listener.stop()
            self.episodic_listener.stop()
        if getattr(self, "phone", None) is not None:
            self.phone.close()
        if self.profile_runner is not None:
            self.profile_runner.stop()
        self._layered_stop.set()
        self._hdc_wake.set()
        if self.layered is not None:
            self.layered.wake_event.set()
            if self.layered.live is not None:
                self.layered.live.ready.set()
        if self._live_thread is not None:
            self._live_thread.join(timeout=2)
        if self._layered_thread is not None:
            self._layered_thread.join(timeout=2)
        elif self.layered is not None:
            self.layered.close()
        self.processor.shutdown()
        self.scheduler.close()


def _error(status: int, code: str, message: str, *, retryable: bool = False,
           request_id: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error_code": code, "message": message, "retryable": retryable,
                 "request_id": request_id},
    )


def _sse(event: dict[str, Any]) -> bytes:
    payload = json.dumps(event["payload"], ensure_ascii=False)
    return f"id: {event['seq']}\nevent: {event['type']}\ndata: {payload}\n\n".encode("utf-8")


def create_app(config_path: str | Path | None = None) -> FastAPI:
    import os
    config_path = config_path or os.environ.get("RETRIEVAL_CONFIG") or None
    cfg = RetrievalConfig.load(config_path)
    ctx = Context(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ctx.start_background()
        if ctx.mobile_listener.enabled and ctx.mobile_listener.auto_start:
            try:
                ctx.mobile_listener.start()
            except HTTPException as exc:
                LOGGER.warning("移动端独立服务未能自动启动：%s", exc.detail)
        LOGGER.info("检索问答 Web 启动：source=%s db=%s", cfg.source_db, cfg.state_db)
        try:
            yield
        finally:
            ctx.close()

    app = FastAPI(title="用户近期行为检索与问答", version="1.0.0", lifespan=lifespan)
    app.state.ctx = ctx
    app.state.main_port = int(cfg.web.get("port") or 8765)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------ 页面
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    # ------------------------------------------------------------------ 状态
    @app.get("/api/system/scheduler")
    def scheduler_status(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        client = SchedulerClient(cfg.scheduler_url, timeout=1)
        try:
            return client.stats()
        finally:
            client.close()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        scheduler_client = SchedulerClient(cfg.scheduler_url, timeout=3)
        try:
            scheduler_health = scheduler_client.health()
            if scheduler_health.get("ok") and not scheduler_health.get("stats"):
                scheduler_health["stats"] = scheduler_client.stats(fallback=scheduler_health.get("queue"))
        finally:
            scheduler_client.close()
        index_state = ctx.index.state()
        embedding = index_state.get("embedding") or {}
        source = ctx.source.diagnostics()
        ok = bool(source.get("ok")) and bool(scheduler_health.get("ok"))
        return {
            "ok": ok,
            "degraded": ok and not embedding.get("available"),
            "service": "retrieval_web",
            "uptime_seconds": round(time.time() - ctx.started_at, 1),
            "source": source,
            "index": {
                "unit_count": index_state.get("unit_count"),
                "vector_count": index_state.get("vector_count"),
                "fts_count": index_state.get("fts_count"),
                "embedding": embedding,
                "meta": index_state.get("meta"),
                "last_error": index_state.get("last_error"),
            },
            "scheduler": scheduler_health,
            "db": db_stats(cfg.state_db),
            "models": {
                "vlm": cfg.vlm_model,
                "vlm_endpoint": cfg.vlm_endpoint,
                "embedding": cfg.embedding.get("model"),
                "embedding_path": str(cfg.embedding_model_path),
            },
            "profile": (
                {
                    "enabled": True,
                    "stats": ctx.profile_store.stats(),
                    "queue": ctx.profile_store.queue_summary(),
                    "runner": ctx.profile_runner.status() if ctx.profile_runner else None,
                }
                if ctx.profile_service is not None else {"enabled": False}
            ),
            "layered": {
                "enabled": ctx.layered is not None,
                "proactive": bool(ctx.layered and ctx.layered.proactive_enabled),
            },
        }

    @app.get("/api/capabilities")
    def capabilities() -> dict[str, Any]:
        try:
            snapshot = ctx.source.snapshot()
        except SourceUnavailable as exc:
            raise HTTPException(status_code=503, detail={"error_code": "source_unavailable",
                                                         "message": str(exc)}) from exc
        model_info = ctx.processor.model_identity()
        notices: list[str] = []
        if cfg.is_acceptance_fixture:
            notices.append("当前连接的是验收片段库，不是持续采集的当前手机源；页面结果不能当作实时手机行为。")
        if snapshot.unprocessed_frames > 0:
            notices.append(
                f"源库已导入 {snapshot.max_seq} 帧，处理到 seq {snapshot.stable_seq}；"
                f"{snapshot.unprocessed_frames} 帧尚未完成聚合，近期记录可能不完整。"
            )
        if snapshot.run_id != snapshot.active_run_id:
            notices.append(
                f"当前检索固定为历史完整版本 {snapshot.run_id}（源处理到 seq {snapshot.stable_seq}）；"
                f"源库活动版本 {snapshot.active_run_id} 正在从流首重算，尚未切换。"
                "新聚合事实不会进入本页面，直到版本切换并重建索引。"
            )
        if cfg.default_device_id and snapshot.device_id != cfg.default_device_id:
            notices.append(
                f"配置设备 {cfg.default_device_id} 与源活动流 {snapshot.device_id} 不一致，请核对。"
            )
        return {
            **cfg.public_dict(),
            "source": snapshot.public(),
            "devices": [{"device_id": snapshot.device_id, "stream_id": snapshot.stream_id,
                         "status": snapshot.stream_status, "label": snapshot.device_id}],
            "model_identity": model_info,
            "prompt_versions": {
                "answer": ctx.answer.prompt_version if hasattr(ctx.answer, "prompt_version") else "retrieval_answer_v1",
                "answer_sha256": ctx.answer.prompt_sha,
                "profile_answer": ctx.answer.prompt_version_v2,
                "profile_answer_sha256": ctx.answer.prompt_sha_v2,
                "tokenizer": index_tokenizer(ctx.index),
            },
            "profile": (
                {
                    "enabled": True,
                    "config": ctx.profile_service.profile.public_dict(),
                    "stats": ctx.profile_store.stats(),
                    "queue": ctx.profile_store.queue_summary(),
                    "default_scope": ctx.profile_service.scope_from_filters({"preset": "24h"}).public(),
                    "model_identity": ctx.profile_vlm.model_identity(),
                }
                if ctx.profile_service is not None else {"enabled": False}
            ),
            "notices": notices,
            "examples": [
                "最近24小时我都看了什么？",
                "最近一次发送会议安排是什么时候？",
                "帮我找微信里关于组会 PPT 的记录",
                "刚才看了哪些内容？",
                "最近关注什么？",
            ],
        }

    # ------------------------------------------------------------------ 会话
    @app.get("/api/conversations")
    def list_conversations() -> dict[str, Any]:
        return {"conversations": ctx.store.list_conversations()}

    @app.post("/api/conversations")
    def create_conversation(body: ConversationBody) -> dict[str, Any]:
        return ctx.store.create_conversation(body.title)

    @app.get("/api/conversations/{conversation_id}/messages")
    def list_messages(conversation_id: str) -> dict[str, Any]:
        conversation = ctx.store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "会话不存在"})
        return {
            "conversation": conversation,
            "messages": ctx.store.list_messages(conversation_id),
            "context": ctx.store.conversation_context(conversation_id),
        }

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
        from web_app.live import same_origin

        same_origin(request)
        try:
            return ctx.store.delete_conversation(conversation_id)
        except StoreError as exc:
            status = 409 if exc.code == "conversation_busy" else 404
            raise HTTPException(status_code=status, detail={"error_code": exc.code, "message": str(exc)}) from exc

    @app.post("/api/conversations/{conversation_id}/statements")
    def add_statement(conversation_id: str, body: StatementBody) -> dict[str, Any]:
        try:
            message = ctx.store.add_statement(conversation_id, body.content)
        except StoreError as exc:
            raise HTTPException(status_code=404, detail={"error_code": exc.code, "message": str(exc)}) from exc
        return {"message": message, "note": "已保存为用户陈述；不会写入行为索引。"}

    # ------------------------------------------------------------------ 问答
    @app.post("/api/conversations/{conversation_id}/queries")
    def create_query(conversation_id: str, body: QueryBody) -> dict[str, Any]:
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail={"error_code": "empty_question", "message": "问题不能为空"})
        if ctx.store.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "会话不存在"})
        request = ctx.store.create_request(
            conversation_id,
            question,
            client_request_id=body.client_request_id,
            timezone=body.timezone or cfg.timezone,
            explicit_filters={**(body.filters or {}),
                              **({} if body.use_layered_context else {"use_layered_context": False})},
            reference=body.reference or {},
        )
        request_id = str(request["request_id"])
        if not request.get("idempotent_replay"):
            ctx.processor.submit(request_id)
        return {
            "request_id": request_id,
            "user_message_id": request["user_message_id"],
            "status": request["status"],
            "idempotent_replay": bool(request.get("idempotent_replay")),
            "events_url": f"/api/requests/{request_id}/events",
        }

    @app.get("/api/requests/{request_id}")
    def request_status(request_id: str) -> dict[str, Any]:
        timing = ctx.store.request_timing(request_id)
        if timing is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "请求不存在"})
        request = ctx.store.get_request(request_id) or {}
        return {
            "request": timing,
            "plan": request.get("plan"),
            "question": request.get("question"),
            "conversation_id": request.get("conversation_id"),
        }

    @app.get("/api/requests/{request_id}/events")
    async def request_events(request_id: str, request: Request, after: int = 0) -> StreamingResponse:
        timing = ctx.store.request_timing(request_id)
        if timing is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "请求不存在"})
        header = request.headers.get("last-event-id") or request.headers.get("Last-Event-ID")
        after_seq = max(0, int(after or 0))
        if header:
            try:
                after_seq = max(after_seq, int(header))
            except ValueError:
                pass

        async def generate() -> AsyncIterator[bytes]:
            nonlocal after_seq
            terminal_since: float | None = None
            last_ping = time.monotonic()
            saw_done = False
            while True:
                if await request.is_disconnected():
                    break
                events = ctx.store.events_after(request_id, after_seq)
                for event in events:
                    after_seq = int(event["seq"])
                    if event["type"] == "done":
                        saw_done = True
                    yield _sse(event)
                status = (ctx.store.request_timing(request_id) or {}).get("status")
                if status is None:
                    yield _sse({"type": "done", "seq": after_seq + 1,
                                "payload": {"status": "deleted", "request_id": request_id}})
                    break
                terminal = status in {"done", "error", "canceled", "interrupted", "clarifying"}
                if terminal and saw_done:
                    # 以最后一条 done 事件为准，再给数据库一个很短的排空窗口。
                    if terminal_since is None:
                        terminal_since = time.monotonic()
                    elif time.monotonic() - terminal_since > 0.4 and not events:
                        break
                elif terminal and not saw_done:
                    # 极少数情况下状态先提交、done 事件尚未落库：等待事件，不提前断开。
                    if terminal_since is None:
                        terminal_since = time.monotonic()
                    elif time.monotonic() - terminal_since > 10 and not events:
                        break
                else:
                    terminal_since = None
                if time.monotonic() - last_ping > 15:
                    last_ping = time.monotonic()
                    yield b": ping\n\n"
                await asyncio.sleep(0.15)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    @app.post("/api/requests/{request_id}/cancel")
    def cancel_request(request_id: str, body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        timing = ctx.store.request_timing(request_id)
        if timing is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "请求不存在"})
        ctx.store.set_cancel(request_id)
        if timing["status"] in {"queued", "clarifying"}:
            ctx.store.update_request(request_id, status="canceled", stage="canceled", finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
            ctx.store.append_event(request_id, "canceled", {"message": "请求已取消。"})
            ctx.store.append_event(request_id, "done", {"status": "canceled", "request_id": request_id})
        return {"cancel_requested": True, "status": "canceling" if timing["status"] == "running" else "canceled"}

    @app.post("/api/requests/{request_id}/clarifications")
    def clarify(request_id: str, body: ClarificationBody) -> dict[str, Any]:
        request = ctx.store.get_request(request_id)
        if request is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "请求不存在"})
        if request["status"] not in {"clarifying", "running", "queued"}:
            raise HTTPException(status_code=409, detail={
                "error_code": "not_clarifying",
                "message": f"当前请求状态 {request['status']} 不接受澄清选择",
            })
        plan = request.get("plan") or {}
        candidates = (plan.get("clarification") or {}).get("candidates") or []
        chosen = next(
            (item for item in candidates if item.get("event_version_id") == body.event_version_id), None
        )
        if chosen is None:
            raise HTTPException(status_code=400, detail={
                "error_code": "invalid_candidate",
                "message": "所选候选不属于该请求的澄清列表",
            })
        ctx.store.update_request(
            request_id, status="queued", stage="queued", cancel_requested=0,
            finished_at=None, error_code=None, error_message=None,
        )
        ctx.store.append_event(request_id, "status", {
            "stage": "clarification_selected",
            "label": f"已选择「{(chosen.get('summary') or chosen.get('event_id') or '')[:40]}」，继续原问题",
        })
        ctx.processor.submit(
            request_id,
            clarification={"event_id": chosen.get("event_id"),
                           "event_version_id": chosen.get("event_version_id")},
        )
        return {"request_id": request_id, "status": "queued", "selected": chosen}

    @app.post("/api/requests/{request_id}/rerun")
    def rerun(request_id: str) -> dict[str, Any]:
        old = ctx.store.get_request(request_id)
        if old is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "请求不存在"})
        new = ctx.store.create_request(
            old["conversation_id"], old["question"],
            client_request_id=None,
            timezone=old.get("timezone") or cfg.timezone,
            explicit_filters=old.get("explicit_filters") or {},
            reference=old.get("reference") or {},
            rerun_of=request_id,
        )
        ctx.processor.submit(new["request_id"])
        return {
            "request_id": new["request_id"], "status": new["status"],
            "rerun_of": request_id, "events_url": f"/api/requests/{new['request_id']}/events",
        }

    # ------------------------------------------------------------------ 快照/事件/媒体
    @app.get("/api/queries/{query_snapshot_id}/cards")
    def cards(query_snapshot_id: str, cursor: int = 0, limit: int | None = None) -> dict[str, Any]:
        try:
            return ctx.store.card_page(query_snapshot_id, cursor=cursor, limit=limit)
        except StoreError as exc:
            raise HTTPException(status_code=404, detail={"error_code": exc.code, "message": str(exc)}) from exc

    @app.get("/api/events/{event_version_id}")
    def event_detail(event_version_id: str) -> dict[str, Any]:
        payload = ctx.store.get_event_version(event_version_id)
        if payload is None:
            raise HTTPException(status_code=404, detail={
                "error_code": "not_found", "message": "事件版本不存在或已随会话删除",
            })
        for frame in [*(payload.get("frames") or []), *(payload.get("pending_frames") or [])]:
            if frame.get("evidence_version_id"):
                ctx.store.ensure_evidence_version(str(payload.get("run_id")), frame)
        return payload

    @app.get("/api/media/{evidence_version_id}/thumbnail")
    def media_thumbnail(evidence_version_id: str, w: int = 320) -> FileResponse:
        evidence = ctx.store.get_evidence_version(evidence_version_id)
        if evidence is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "证据版本不存在"})
        try:
            path = ensure_thumbnail(cfg, ctx.source, evidence["sha256"], w)
        except MediaUnavailable as exc:
            raise HTTPException(status_code=404, detail={"error_code": "evidence_unavailable",
                                                         "message": str(exc)}) from exc
        return FileResponse(path, media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=86400, immutable"})

    @app.get("/api/media/{evidence_version_id}/image")
    def media_image(evidence_version_id: str) -> FileResponse:
        evidence = ctx.store.get_evidence_version(evidence_version_id)
        if evidence is None:
            raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "证据版本不存在"})
        try:
            path = original_path(ctx.source, evidence["sha256"])
        except MediaUnavailable as exc:
            raise HTTPException(status_code=404, detail={"error_code": "evidence_unavailable",
                                                         "message": str(exc)}) from exc
        return FileResponse(path, headers={"Cache-Control": "public, max-age=86400, immutable"})

    # ------------------------------------------------------------------ 画像
    def _profile_filters(preset: str | None, start: str | None, end: str | None,
                         devices: str | None) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        if preset:
            filters["preset"] = preset
        if start:
            filters["start"] = start
        if end:
            filters["end"] = end
        if devices is not None:
            if devices in {"", "__all__", "all"}:
                filters["all_devices"] = True
                filters["device_ids"] = []
            else:
                filters["device_ids"] = [item for item in devices.split(",") if item]
        return filters

    def _profile_service() -> Any:
        if ctx.profile_service is None:
            raise HTTPException(status_code=503, detail={
                "error_code": "profile_disabled",
                "message": "画像层未启用（config.profile.enabled=false）",
            })
        return ctx.profile_service

    @app.get("/api/profile/overview")
    def profile_overview(preset: str | None = None, start: str | None = None,
                         end: str | None = None, devices: str | None = None,
                         auto: bool = True) -> dict[str, Any]:
        service = _profile_service()
        filters = _profile_filters(preset, start, end, devices)
        scope = service.scope_from_filters(filters)
        return service.overview(scope, auto=auto and ctx.profile_config.auto_build)

    @app.post("/api/profile/analyze")
    def profile_analyze(body: ProfileFiltersBody) -> dict[str, Any]:
        service = _profile_service()
        scope = service.scope_from_filters(body.filters or {})
        result = (ctx.profile_runner.submit_manual(scope) if ctx.profile_runner is not None
                  else service.ensure_analysis(scope, requested_by="api"))
        return {"scope": scope.public(), **result}

    @app.get("/api/profile/assertions/{version_id}")
    def profile_assertion(version_id: str) -> dict[str, Any]:
        service = _profile_service()
        detail = service.assertion_detail(version_id)
        if detail is None:
            raise HTTPException(status_code=404, detail={
                "error_code": "not_found", "message": "画像结论版本不存在",
            })
        return detail

    @app.get("/api/profile/assertions/by-assertion/{assertion_id}")
    def profile_assertion_current(assertion_id: str, scope_key: str) -> dict[str, Any]:
        service = _profile_service()
        detail = service.current_detail(assertion_id, scope_key)
        if detail is None:
            raise HTTPException(status_code=404, detail={
                "error_code": "not_found", "message": "该范围没有该画像条目",
            })
        return detail

    @app.post("/api/profile/assertions/{assertion_id}/overrides")
    def profile_override(assertion_id: str, body: ProfileOverrideBody) -> dict[str, Any]:
        service = _profile_service()
        return service.apply_override(
            assertion_id, body.action, scope_key=body.scope_key,
            new_text=body.new_text, note=body.note,
        )

    @app.get("/api/profile/memories")
    def profile_memories(at: str | None = None) -> dict[str, Any]:
        service = _profile_service()
        return {"memories": service.list_memories(at_iso=at)}

    @app.post("/api/profile/memories")
    def profile_memory_add(body: ProfileMemoryBody) -> dict[str, Any]:
        service = _profile_service()
        if not body.explicit_remember:
            raise HTTPException(status_code=400, detail={
                "error_code": "not_explicit",
                "message": "只有明确点击“记住”或明确要求记住，才保存为用户记忆",
            })
        memory = service.add_memory(
            body.statement, effective_from=body.effective_from,
            effective_to=body.effective_to, conversation_id=body.conversation_id,
            message_id=body.message_id,
        )
        return {"memory": memory, "note": "已保存为独立用户记忆，与截图行为证据分开。"}

    @app.post("/api/profile/memories/{memory_id}/revoke")
    def profile_memory_revoke(memory_id: str) -> dict[str, Any]:
        service = _profile_service()
        return {"memory": service.revoke_memory(memory_id, note="用户撤销")}

    @app.get("/api/profile/jobs")
    def profile_jobs(limit: int = 20) -> dict[str, Any]:
        service = _profile_service()
        return {
            "jobs": ctx.profile_store.jobs(limit=max(1, min(100, limit))),
            "queue": ctx.profile_store.queue_summary(),
            "runner": ctx.profile_runner.status() if ctx.profile_runner else None,
        }

    @app.get("/api/profile/stats")
    def profile_stats() -> dict[str, Any]:
        service = _profile_service()
        return service.stats()

    @app.get("/api/profile/source")
    def profile_source() -> dict[str, Any]:
        service = _profile_service()
        return {"source": ctx.source.diagnostics(), "scopes": ctx.profile_store.scope_states()}

    @app.get("/api/profile/evidence/{sha256}/thumbnail")
    def profile_thumbnail(sha256: str, w: int = 320) -> FileResponse:
        try:
            path = ensure_thumbnail(cfg, ctx.source, sha256, w)
        except MediaUnavailable as exc:
            raise HTTPException(status_code=404, detail={
                "error_code": "evidence_unavailable", "message": str(exc),
            }) from exc
        return FileResponse(path, media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=86400, immutable"})

    @app.get("/api/profile/evidence/{sha256}/image")
    def profile_image(sha256: str) -> FileResponse:
        try:
            path = original_path(ctx.source, sha256)
        except MediaUnavailable as exc:
            raise HTTPException(status_code=404, detail={
                "error_code": "evidence_unavailable", "message": str(exc),
            }) from exc
        return FileResponse(path, headers={"Cache-Control": "public, max-age=86400, immutable"})

    @app.post("/api/profile/concepts/merge")
    def profile_concept_merge(body: ConceptMergeBody) -> dict[str, Any]:
        service = _profile_service()
        return service.merge_concepts(body.from_id, body.into_id, basis=body.basis)

    @app.post("/api/profile/concepts/split")
    def profile_concept_split(body: ConceptSplitBody) -> dict[str, Any]:
        service = _profile_service()
        return service.split_concept(
            body.concept_id, alias=body.alias, new_name=body.new_name, basis=body.basis,
        )

    @app.get("/api/profile/query-refs/{request_id}")
    def profile_query_refs(request_id: str) -> dict[str, Any]:
        service = _profile_service()
        conn = ctx.profile_store._conn()
        try:
            rows = [dict(row) for row in conn.execute(
                "SELECT * FROM profile_query_refs WHERE request_id=? ORDER BY created_at",
                (request_id,),
            )]
        finally:
            conn.close()
        return {"request_id": request_id, "refs": rows}

    # ------------------------------------------------------------------ 反馈
    @app.post("/api/feedback")
    def create_feedback(body: FeedbackBody) -> dict[str, Any]:
        vote = body.kind in {"thumbs_up", "thumbs_down", "preference_inaccurate"}
        if vote:
            target = ctx.store.get_request(body.request_id) if body.request_id else None
            if (not target or body.target_type != "answer" or not target.get("assistant_message_id")
                    or (body.message_id and body.message_id != target["assistant_message_id"])
                    or (body.conversation_id and body.conversation_id != target["conversation_id"])):
                raise HTTPException(400, detail="请为已完成的回答提交反馈")
        if not vote and not body.comment.strip() and not body.suggested_text.strip():
            raise HTTPException(status_code=400, detail={"error_code": "empty_feedback",
                                                         "message": "请填写标错说明或补充内容"})
        feedback = ctx.store.add_feedback(
            conversation_id=body.conversation_id, request_id=body.request_id,
            message_id=body.message_id, target_type=body.target_type, target_id=body.target_id,
            kind=body.kind, comment=body.comment, suggested_text=body.suggested_text,
            original=body.original,
        )
        return {"feedback": feedback, "note": "已进入待复核；不会覆盖源事件或历史回答。"}

    @app.get("/api/feedback")
    def list_feedback() -> dict[str, Any]:
        return {"feedback": ctx.store.list_feedback()}

    @app.exception_handler(StoreError)
    async def store_error_handler(request: Request, exc: StoreError) -> JSONResponse:
        return _error(404 if exc.code == "not_found" else 400, exc.code, str(exc))

    @app.exception_handler(ProfileStoreError)
    async def profile_store_error_handler(request: Request, exc: ProfileStoreError) -> JSONResponse:
        return _error(exc.status, exc.code, str(exc))

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={
            "error_code": detail.get("error_code", "http_error"),
            "message": detail.get("message", ""),
            "request_id": detail.get("request_id"),
            "retryable": bool(detail.get("retryable")),
        })

    # Native HarmonyOS client: read-only event projections.
    from web_app.mobile import register_mobile_routes
    register_mobile_routes(app, ctx)
    from web_app.evaluation import register_evaluation_routes
    from web_app.layered import _same_origin, register_layered_routes
    from web_app.services import register_service_routes

    register_layered_routes(app, ctx)
    register_evaluation_routes(app, ctx, _same_origin)
    register_service_routes(app, ctx, _same_origin)

    return app


def index_tokenizer(index: RetrievalIndex) -> str:
    try:
        return str(index.state().get("tokenizer_version") or "zh-bigram-v1")
    except Exception:  # noqa: BLE001
        return "unknown"


app = create_app()
