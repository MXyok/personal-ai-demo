"""一次问答请求的后台处理：计划 → 同步索引 → 检索卡片 → 证据回答 → SSE。

卡片先持久化并推送，随后才调用 VLM；任何阶段失败都保留已产生的结果，并给出
可理解的状态。模型/网络调用不持有 SQLite 写事务。SSE 事件写库后由 Web 层按
seq 读取，因此断线重连不会重复生成请求。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from proactive.context_assembler import (
    _active_intent, answer_guidance, context_applies, lupe_context, rerank_candidates,
    apply_intent_thread, resolve_recent_reference, select_intent_thread, source_matches,
)
from retrieval.answer import AnswerBuilder
from retrieval.config import RetrievalConfig
from retrieval.db import utc_now
from retrieval.index import RetrievalIndex, SyncResult
from retrieval.query import QueryEngine, QueryPlan, RetrievalResult, parse_plan
from retrieval.store import RetrievalStore, StoreError

LOGGER = logging.getLogger("retrieval.service")


class ProcessingError(RuntimeError):
    def __init__(self, message: str, *, code: str = "processing_error") -> None:
        super().__init__(message)
        self.code = code


class QueryProcessor:
    def __init__(
        self,
        config: RetrievalConfig,
        store: RetrievalStore,
        index: RetrievalIndex,
        engine: QueryEngine,
        answer: AnswerBuilder,
        *,
        profile: Any = None,
        layered: Any = None,
        max_workers: int = 4,
    ) -> None:
        self.config = config
        self.store = store
        self.index = index
        self.engine = engine
        self.answer = answer
        self.profile = profile
        self.layered = layered
        self.source = index.source
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="retrieval-request")
        self._model_lock = threading.Lock()
        self._model_info: dict[str, Any] = {}
        self._model_at = 0.0
        self._active: set[str] = set()
        self._active_lock = threading.Lock()

    # ------------------------------------------------------------------ 提交
    def submit(self, request_id: str, *, clarification: dict[str, Any] | None = None) -> None:
        with self._active_lock:
            if request_id in self._active:
                return
            self._active.add(request_id)
        self._pool.submit(self._run, request_id, clarification)

    def _run(self, request_id: str, clarification: dict[str, Any] | None) -> None:
        try:
            self.process(request_id, clarification=clarification)
        except Exception as exc:  # noqa: BLE001
            if self.store.get_request(request_id) is None:
                return
            LOGGER.exception("请求处理失败 %s", request_id)
            try:
                self._emit(request_id, "error", {
                    "error_code": getattr(exc, "code", "processing_error"),
                    "message": str(exc),
                    "retryable": True,
                })
                self.store.update_request(
                    request_id, status="error", stage="error", finished_at=utc_now(),
                    error_code=getattr(exc, "code", "processing_error"), error_message=str(exc),
                )
                self._emit(request_id, "done", {"status": "error", "request_id": request_id})
            except Exception:  # noqa: BLE001
                LOGGER.exception("写入失败状态也失败 %s", request_id)
        finally:
            with self._active_lock:
                self._active.discard(request_id)

    # ------------------------------------------------------------------ 处理
    def process(self, request_id: str, *, clarification: dict[str, Any] | None = None) -> None:
        request = self.store.get_request(request_id)
        if request is None:
            raise ProcessingError("请求不存在", code="not_found")
        if request["status"] in {"done", "error", "canceled"}:
            return
        started = time.perf_counter()
        started_at = request.get("started_at") or utc_now()
        self.store.update_request(request_id, status="running", stage="planning", started_at=started_at)
        self._stage(request_id, "planning", "正在解释时间、设备与查询意图", started)

        if self.store.is_cancel_requested(request_id):
            self._canceled(request_id)
            return

        context = self.store.conversation_context(
            request["conversation_id"], exclude_request_id=request_id
        )
        reference = request.get("reference") or {}
        if reference.get("event_id"):
            context["selected_event_id"] = reference.get("event_id")
            context["selected_event_version_id"] = reference.get("event_version_id")
        if clarification:
            context["selected_event_id"] = clarification.get("event_id")
            context["selected_event_version_id"] = clarification.get("event_version_id")
        now = datetime.now(self.config.tz)
        try:
            plan = parse_plan(
                request["question"],
                now=now,
                config=self.config,
                explicit_filters=request.get("explicit_filters") or {},
                context=context,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProcessingError(f"查询解释失败：{exc}", code="plan_failed") from exc

        if clarification:
            plan.intent = "followup"
            plan.sort = "observation_desc"
            plan.followup_mode = "open"
            plan.reference_event_id = clarification.get("event_id")
            plan.reference_event_version_id = clarification.get("event_version_id")
            plan.needs_clarification = False
            plan.clarification = None
        base_plan = plan
        layered_context: dict[str, Any] = {}
        explicit_filters = request.get("explicit_filters") or {}
        memory_opt_out = explicit_filters.get("use_layered_context") is False
        applied_context: dict[str, Any] = {
            "available": self.layered is not None, "enabled": not memory_opt_out,
            "used": False, "reference": None, "reranked": False,
        }
        if (self.layered is not None and not memory_opt_out
                and not (plan.clarification or {}).get("candidates")):
            try:
                candidate = self.layered.context()
                if context_applies(candidate, plan, explicit_filters):
                    source = self.source.snapshot()
                    if source_matches(candidate, source.device_id, source.run_id):
                        layered_context = dict(candidate)
                        layered_context["qa_feedback"] = self.store.layered_feedback(source.device_id, source.run_id)
                        thread = {} if reference or clarification else select_intent_thread(
                            layered_context, plan, getattr(self.layered, "semantic", None),
                        )
                        if thread:
                            layered_context["selected_intent_thread"] = thread
                            applied_context["intent_thread"] = {
                                key: thread[key] for key in ("id", "description", "status")
                            }
                        resolved = apply_intent_thread(plan, thread) if thread else resolve_recent_reference(
                            plan, layered_context, explicit_reference=bool(reference or clarification),
                            allow_replay=not any(explicit_filters.get(key)
                                                 for key in ("start", "end", "preset", "all_time")),
                        )
                        if resolved is not plan and resolved.entities:
                            applied_context["reference"] = resolved.entities[0].get("value")
                        plan = resolved
            except Exception:
                LOGGER.warning("已跳过本次查询的分层上下文 %s", request_id)
        if plan.needs_clarification:
            self.store.update_request(
                request_id, status="clarifying", stage="clarification",
                plan_json=json.dumps(plan.to_dict(), ensure_ascii=False),
            )
            self._emit(request_id, "clarification", {
                "reason": (plan.clarification or {}).get("reason") or "请选择要指代的对象",
                "candidates": (plan.clarification or {}).get("candidates") or [],
                "original_question": request["question"],
                "select_url": f"/api/requests/{request_id}/clarifications",
            })
            self._emit(request_id, "done", {
                "status": "clarifying", "request_id": request_id,
                "timings": self._timings(request_id),
            })
            return

        self.store.update_request(
            request_id, plan_json=json.dumps(plan.to_dict(), ensure_ascii=False)
        )
        self.store.audit(request_id, "plan", plan.to_dict(),
                         int((time.perf_counter() - started) * 1000))
        if self.store.is_cancel_requested(request_id):
            self._canceled(request_id)
            return

        # 卡片阶段：先同步新事实，再全范围检索。
        self._stage(request_id, "indexing", "正在同步已确认事实与索引水位", started)
        sync = self.index.ensure_fresh()
        data = self.source.load_current()
        if data.snapshot.state_version != sync.snapshot.state_version if sync.snapshot else False:
            sync = self.index.sync(force=True)
            data = self.source.load_current(force=True)
        self.store.audit(request_id, "index_sync", sync.public(),
                         int((time.perf_counter() - started) * 1000))
        self._stage(request_id, "retrieving", "正在做中文词项、实体与语义混合召回", started)
        result = self.engine.retrieve(plan, source_data=data)
        result.request_id = request_id
        iteration = 0
        while (
            result.snapshot.state_version != (sync.snapshot.state_version if sync.snapshot else -1)
            and iteration < 2
        ):
            sync = self.index.sync(force=True)
            data = self.source.load_current(force=True)
            result = self.engine.retrieve(plan, source_data=data)
            result.request_id = request_id
            iteration += 1
        if layered_context and not source_matches(
            layered_context, result.snapshot.device_id, result.snapshot.run_id
        ):
            layered_context = {}
            if plan is not base_plan:
                plan = base_plan
                self.store.update_request(
                    request_id, plan_json=json.dumps(plan.to_dict(), ensure_ascii=False)
                )
                self.store.audit(request_id, "plan", plan.to_dict(),
                                 int((time.perf_counter() - started) * 1000))
                result = self.engine.retrieve(plan, source_data=data)
                result.request_id = request_id
        if layered_context:
            before = [card.get("event_id") for card in result.cards]
            ranking_hints = rerank_candidates(result, layered_context, getattr(self.layered, 'semantic', None))
            short = _active_intent(layered_context, plan)
            applied_context.update(
                short={key: short.get(key) for key in ("summary", "session_end", "recent_session")} if short else None,
                replay=plan.time.preset == "history_replay",
                reranked=before != [card.get("event_id") for card in result.cards],
                ranking_hints=ranking_hints,
            )
        else:
            applied_context["reference"] = None
            applied_context.pop("intent_thread", None)
        profile_context = None
        profile_scope = None
        if self.profile is not None and _is_profile_question(request["question"]):
            try:
                profile_scope = self.profile.scope_for_request(
                    plan, explicit_filters
                )
                profile_context = self.profile.answer_context(
                    request["question"], profile_scope, result
                )
            except Exception:  # noqa: BLE001
                LOGGER.exception("画像上下文构建失败 %s", request_id)
                profile_context = None
        if layered_context:
            profile_context = lupe_context(layered_context, plan, profile_context, getattr(self.layered, 'semantic', None))
            preferences = [item for item in profile_context["items"] if item.get("provider") == "lupe"]
            if preferences:
                applied_context["long"] = {
                    "version": layered_context.get("long", {}).get("version"),
                    "labels": [item["name"] for item in preferences if item.get("dimension") not in {"avoid", "style"}],
                    "avoided": [item["name"] for item in preferences if item.get("dimension") == "avoid"],
                    "style": [item["name"] for item in preferences if item.get("dimension") == "style"],
                }
            applied_context["used"] = bool(applied_context.get("short") or preferences or applied_context["reranked"])
        if self.store.is_cancel_requested(request_id):
            self._canceled(request_id)
            return

        snapshot_id, public_cards = self.store.save_snapshot(result)
        cards_at = utc_now()
        self.store.update_request(request_id, cards_at=cards_at, stage="cards")
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        self._emit(request_id, "cards", {
            "request_id": request_id,
            "query_snapshot_id": snapshot_id,
            "cards": public_cards[: self.config.page_size],
            "page_size": self.config.page_size,
            "total_hits": result.total_hits,
            "count_status": result.count_status,
            "ranking": result.ranking,
            "intent": plan.intent,
            "coverage": {**result.coverage, "index_sync": sync.public()},
            "effective_filters": result.coverage.get("effective_filters"),
            "source_watermarks": result.coverage.get("source_watermarks"),
            "retrieval_mode": result.coverage.get("retrieval_mode"),
            "applied_context": applied_context,
            "elapsed_ms": elapsed_ms,
        })
        # 先让首屏可用；最前面的卡片版本同步写，其余详情版本后台写。
        try:
            self.store.persist_event_versions(result, start=0, limit=min(20, len(result.cards)))
            if len(result.cards) > 20:
                threading.Thread(
                    target=self._persist_versions_bg, args=(result,), name="persist-event-versions",
                    daemon=True,
                ).start()
        except Exception:  # noqa: BLE001
            LOGGER.exception("同步写入事件版本失败 %s", request_id)
        self.store.audit(request_id, "retrieval", {
            "plan": plan.to_dict(),
            "total_hits": result.total_hits,
            "count_status": result.count_status,
            "ranking": result.ranking,
            "coverage": result.coverage,
            "top_events": [card.get("event_id") for card in public_cards[:20]],
        }, elapsed_ms)

        if self.store.is_cancel_requested(request_id):
            self._canceled(request_id)
            return

        # 回答阶段：卡片已可查看，模型增量输出。
        self._stage(request_id, "verifying", "事件卡已就绪，正在核对截图并整理回答", started)
        model_info = self.model_identity()
        delta_buffer: list[str] = []
        last_flush = [time.monotonic()]

        def on_delta(text: str) -> None:
            delta_buffer.append(text)
            now_monotonic = time.monotonic()
            if now_monotonic - last_flush[0] >= 0.12:
                chunk = "".join(delta_buffer)
                delta_buffer.clear()
                last_flush[0] = now_monotonic
                if chunk:
                    self._emit(request_id, "answer_delta", {"text": chunk})

        personalization = answer_guidance(layered_context, plan) if layered_context else {}
        if applied_context.get("replay") and applied_context.get("short"):
            personalization["historical_reference"] = applied_context["short"].get("session_end") or ""
        answer_options = {"personalization": personalization} if any(personalization.values()) else {}
        outcome = self.answer.answer(
            result,
            request["question"],
            user_statements=context.get("user_statements") or [],
            on_delta=on_delta,
            request_id=request_id,
            model_digest=str(model_info.get("digest") or ""),
            profile_context=profile_context,
            **answer_options,
        )
        if delta_buffer:
            self._emit(request_id, "answer_delta", {"text": "".join(delta_buffer)})
        if self.store.is_cancel_requested(request_id):
            self._canceled(request_id)
            return

        answer_at = utc_now()
        assistant_message_id = None
        if outcome.text:
            assistant_message_id = self.store.save_answer_message(
                request_id,
                request["conversation_id"],
                text=outcome.text,
                claims=outcome.claims,
                citations=outcome.citations,
                verification_status=outcome.verification_status,
                answer_version=snapshot_id,
                request_status="done",
            )
            if self.profile is not None and any(
                item.get("type") in {"profile", "profile_memory"}
                for item in outcome.citations
            ):
                try:
                    self.profile.save_query_refs(
                        request_id=request_id, message_id=assistant_message_id,
                        citations=outcome.citations, answer_version=snapshot_id,
                        scope=profile_scope, question=request["question"],
                    )
                except Exception:  # noqa: BLE001
                    LOGGER.exception("保存画像回答引用失败 %s", request_id)
        else:
            self.store.update_request(
                request_id, status="done", stage="done", answer_at=answer_at, finished_at=answer_at,
                assistant_message_id=None,
            )
        self._emit(request_id, "citations", {
            "request_id": request_id,
            "message_id": assistant_message_id,
            "query_snapshot_id": snapshot_id,
            "text": outcome.text,
            "reasoning_notes": outcome.reasoning_notes,
            "claims": outcome.claims,
            "citations": outcome.citations,
            "verification_status": outcome.verification_status,
            "mode": outcome.mode,
            "warning": outcome.warning,
            "model": outcome.model or self.config.vlm_model,
            "model_digest": outcome.model_digest or str(model_info.get("digest") or ""),
            "images": outcome.images,
            "context_stats": outcome.context_stats,
            "prompt_version": outcome.prompt_version,
            "prompt_sha256": outcome.prompt_sha256,
            "elapsed_ms": outcome.elapsed_ms,
            "scheduler": outcome.scheduler,
        })
        self._emit(request_id, "done", {
            "status": "done",
            "request_id": request_id,
            "partial": outcome.mode == "fallback",
            "mode": outcome.mode,
            "timings": self._timings(request_id),
            "server_total_ms": int((time.perf_counter() - started) * 1000),
        })
        self.store.audit(request_id, "answer", outcome.public(),
                         int((time.perf_counter() - started) * 1000))

    def _persist_versions_bg(self, result: RetrievalResult) -> None:
        try:
            self.store.persist_event_versions(result, start=20)
        except Exception:  # noqa: BLE001
            LOGGER.exception("后台写入事件版本失败")

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ 辅助
    def _stage(self, request_id: str, stage: str, label: str, started: float) -> None:
        self.store.update_request(request_id, stage=stage)
        self._emit(request_id, "status", {
            "stage": stage,
            "label": label,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        })

    def _emit(self, request_id: str, event_type: str, payload: dict[str, Any]) -> int:
        try:
            return self.store.append_event(request_id, event_type, payload)
        except Exception:  # noqa: BLE001
            if self.store.get_request(request_id) is not None:
                LOGGER.exception("写入 SSE 事件失败 %s %s", request_id, event_type)
            return 0

    def _canceled(self, request_id: str) -> None:
        self.store.update_request(request_id, status="canceled", stage="canceled", finished_at=utc_now())
        self._emit(request_id, "canceled", {"message": "请求已取消；已生成的卡片仍可回看。"})
        self._emit(request_id, "done", {
            "status": "canceled", "request_id": request_id, "timings": self._timings(request_id),
        })

    def _timings(self, request_id: str) -> dict[str, Any]:
        timing = self.store.request_timing(request_id) or {}
        return {
            key: timing.get(key)
            for key in ("created_at", "started_at", "cards_at", "answer_at", "finished_at", "status", "stage")
        }

    def model_identity(self) -> dict[str, Any]:
        with self._model_lock:
            if time.time() - self._model_at < 60 and self._model_info:
                return self._model_info
            try:
                import requests

                response = requests.get(f"{self.config.scheduler_url}/v1/model", timeout=3)
                if response.status_code == 200:
                    item = response.json().get("model") or {}
                    self._model_info = {
                        "name": item.get("name") or item.get("model") or self.config.vlm_model,
                        "digest": item.get("digest") or "",
                        "size": item.get("size"),
                        "details": item.get("details") or {},
                        "endpoint": self.config.vlm_endpoint,
                    }
            except Exception:  # noqa: BLE001
                pass
            self._model_at = time.time()
            return self._model_info


_PROFILE_WORDS = (
    "画像", "兴趣", "关注", "喜好", "偏好", "习惯", "重复模式", "模式", "意图",
    "目标", "想做什么", "在做什么", "正在做", "打算", "计划", "了解我", "我这个人",
    "我的性格", "我经常", "我常", "最近在忙", "消费观", "记住",
    "完成了吗", "完成没", "做完了", "进展", "进行到", "还在做",
    "项目例会", "汇报", "当前意图",
)


def _is_profile_question(question: str) -> bool:
    text = str(question or "")
    return any(word in text for word in _PROFILE_WORDS)


__all__ = ["QueryProcessor", "ProcessingError"]
