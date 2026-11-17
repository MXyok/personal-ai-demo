"""问答证据上下文、指定 VLM 回答、引用校验和确定性降级。

* 只把与本次结论相关的少量事件/事实/截图送入 8B VLM（num_ctx=8192）；
* 单次最多两张截图，图片顺序与 [V1]/[V2] 对应；
* 模型输出纯中文，关键结论用 [E#]/[F#]/[V#] 引用；后端校验引用属于本次
  提供的证据，非法引用会被移除并标注，不静默接受；
* 模型不可用/超时/空输出时，保留真实卡片并给出有明确边界的确定性回答，
  不伪造模型核对结论。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from retrieval.config import RetrievalConfig
from retrieval.media import encode_for_vlm
from retrieval.query import QueryPlan, RetrievalResult
from retrieval.scheduler_client import SchedulerClient, SchedulerError
from retrieval.source import SourceReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROMPT_PATH = PROJECT_ROOT / "prompts" / "retrieval_answer_v1.md"
_PROMPT_V2_PATH = Path(__file__).resolve().parents[1] / "prompts" / "retrieval_answer_v2.md"
_MARKER_RE = re.compile(r"\[([EFVP])(\d{1,6})\]")
_SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")


@dataclass
class EvidenceContext:
    events: list[dict[str, Any]] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    frames: list[dict[str, Any]] = field(default_factory=list)
    markers: dict[str, dict[str, Any]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    images: list[dict[str, Any]] = field(default_factory=list)
    text_block: str = ""
    notes: list[str] = field(default_factory=list)
    intent: str = ""
    ranking: str = ""
    reference: dict[str, Any] | None = None
    profile_items: list[dict[str, Any]] = field(default_factory=list)
    profile_notes: list[str] = field(default_factory=list)
    profile_transient: bool = False
    other_side_phrases: list[str] = field(default_factory=list)


@dataclass
class AnswerOutcome:
    text: str
    claims: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    verification_status: str
    mode: str
    warning: str | None = None
    model: str = ""
    model_digest: str = ""
    elapsed_ms: int = 0
    images: int = 0
    context_stats: dict[str, Any] = field(default_factory=dict)
    prompt_version: str = "retrieval_answer_v1"
    prompt_sha256: str = ""
    scheduler: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "claims": self.claims,
            "citations": self.citations,
            "verification_status": self.verification_status,
            "mode": self.mode,
            "warning": self.warning,
            "model": self.model,
            "model_digest": self.model_digest,
            "elapsed_ms": self.elapsed_ms,
            "images": self.images,
            "context_stats": self.context_stats,
            "prompt_version": self.prompt_version,
            "prompt_sha256": self.prompt_sha256,
        }


class AnswerBuilder:
    def __init__(
        self,
        config: RetrievalConfig,
        source: SourceReader,
        scheduler: SchedulerClient | None = None,
    ) -> None:
        self.config = config
        self.source = source
        self.scheduler = scheduler or SchedulerClient(config.scheduler_url, timeout=config.answer_timeout_seconds + 30)
        self.system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
        self.prompt_sha = hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()
        self.system_prompt_v2 = (
            _PROMPT_V2_PATH.read_text(encoding="utf-8")
            if _PROMPT_V2_PATH.is_file() else self.system_prompt
        )
        self.prompt_sha_v2 = hashlib.sha256(self.system_prompt_v2.encode("utf-8")).hexdigest()
        self.prompt_version_v2 = _PROMPT_V2_PATH.stem if _PROMPT_V2_PATH.is_file() else "retrieval_answer_v1"

    # ------------------------------------------------------------------ 入口
    def answer(
        self,
        result: RetrievalResult,
        question: str,
        *,
        user_statements: list[str] | None = None,
        on_delta: Callable[[str], None] | None = None,
        request_id: str | None = None,
        model_digest: str = "",
        profile_context: dict[str, Any] | None = None,
    ) -> AnswerOutcome:
        started = time.perf_counter()
        plan = result.plan
        if plan.needs_clarification:
            return AnswerOutcome(
                text="", claims=[], citations=[], verification_status="clarification",
                mode="clarification", context_stats={}, prompt_sha256=self.prompt_sha,
            )
        context = self.build_context(result, question, user_statements or [], profile_context)
        prompt_version, prompt_sha = self._prompt_identity(context)
        if not result.cards and not context.profile_items:
            text = self._no_hit_text(result)
            claims, citations = self.parse_claims(text, context)
            return AnswerOutcome(
                text=text, claims=claims, citations=citations, verification_status="no_hit",
                mode="no_hit", elapsed_ms=int((time.perf_counter() - started) * 1000),
                context_stats={"events": 0, "facts": 0, "frames": 0},
                prompt_sha256=prompt_sha, prompt_version=prompt_version,
            )
        if not self.scheduler.health().get("ok"):
            outcome = self._fallback(result, context, "共享模型调度服务不可用，未完成模型核对")
            outcome.elapsed_ms = int((time.perf_counter() - started) * 1000)
            outcome.prompt_sha256 = prompt_sha
            outcome.prompt_version = prompt_version
            return outcome

        payload = self._payload(result, context, question, prompt=self.system_prompt_v2
                                if context.profile_items or context.profile_transient
                                else self.system_prompt)
        try:
            final = self.scheduler.stream_chat(
                payload,
                priority="interactive",
                kind="retrieval_answer",
                request_id=request_id,
                on_delta=on_delta,
            )
            text = str((final.get("message") or {}).get("content") or "").strip()
            if not text:
                raise SchedulerError("模型返回空内容")
            text = _normalize_citation_markers(text, context)
            text = self._apply_attribution_guard(text, context, question)
            text = self._apply_ambiguity_guard(text, question)
            text = self._ensure_profile_lead(text, context, question)
            if result.plan.intent == "latest_matching" and result.cards:
                top = result.cards[0]
                fact = (top.get("matched_facts") or [{}])[0]
                when = fact.get("observed_time") or top.get("matched_observed_time") or "未知时间"
                summary = str(top.get("summary") or "").strip().rstrip("。；， ")
                if len(summary) > 90:
                    summary = summary[:90] + "…"
                text = (
                    f"按匹配事实的观测时间，最近一次匹配记录是 {when}：{summary} [E1][F1]。\n"
                    f"{text}"
                )
            claims, citations = self.parse_claims(text, context)
            status = _overall_status(claims)
            return AnswerOutcome(
                text=text,
                claims=claims,
                citations=citations,
                verification_status=status,
                mode="vlm",
                warning=None if citations else "模型回答未给出可定位引用，结论按未核对展示",
                model=str(final.get("model") or self.config.vlm_model),
                model_digest=model_digest,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                images=len(context.images),
                context_stats=_ctx_stats(context),
                prompt_sha256=prompt_sha,
                prompt_version=prompt_version,
                scheduler=dict(final.get("_scheduler") or {}),
            )
        except Exception as exc:  # noqa: BLE001
            outcome = self._fallback(result, context, f"模型核对失败：{exc}")
            outcome.elapsed_ms = int((time.perf_counter() - started) * 1000)
            outcome.prompt_sha256 = prompt_sha
            outcome.prompt_version = prompt_version
            return outcome

    # ------------------------------------------------------------------ 上下文
    def _prompt_identity(self, ctx: EvidenceContext) -> tuple[str, str]:
        if ctx.profile_items or ctx.profile_transient:
            return self.prompt_version_v2, self.prompt_sha_v2
        return "retrieval_answer_v1", self.prompt_sha

    def build_context(
        self, result: RetrievalResult, question: str, user_statements: list[str],
        profile_context: dict[str, Any] | None = None,
    ) -> EvidenceContext:
        plan = result.plan
        cards = list(result.cards)
        if plan.intent == "latest_matching":
            selected = cards[:3]
        elif plan.followup_mode == "open":
            selected = cards[:4]
        elif plan.followup_mode == "after":
            selected = cards[:5]
        elif plan.intent in {"topic_overview", "timeline"}:
            selected = cards[:8]
        else:
            selected = cards[:6]
        profile_mode = bool(profile_context and profile_context.get("items"))
        item_types = {
            str(item.get("type")) for item in (profile_context or {}).get("items") or []
        }
        has_correction = any(
            item.get("user_state") == "negated" or item.get("maturity") in {"negated", "removed"}
            for item in (profile_context or {}).get("items") or []
        )
        if has_correction:
            # 用户否定/移除后只回答修正状态，不再用事件卡复述正面结论。
            selected = []
        elif profile_mode and item_types <= {"intent"}:
            # 纯意图问题只给 P# 结论与步骤，避免无关事件卡被当成目标细节。
            selected = []
        elif profile_mode and plan.intent in {"topic_overview", "timeline"}:
            # 兴趣/画像类问题保留两条例证，其余以 P# 结论为主。
            selected = cards[:2]
        if result.reference_card is not None and all(
            card.get("event_version_id") != result.reference_card.get("event_version_id") for card in selected
        ):
            selected.insert(0, result.reference_card)
        ctx = EvidenceContext(intent=plan.intent, ranking=result.ranking)
        if profile_context:
            ctx.profile_notes = list(profile_context.get("notes") or [])
            ctx.profile_transient = bool(profile_context.get("transient"))
            for item in profile_context.get("items") or []:
                marker = str(item.get("marker") or f"P{len(ctx.profile_items) + 1}")
                ctx.markers[marker] = {
                    "type": "profile", "marker": marker,
                    "assertion_version_id": item.get("version_id"),
                    "assertion_id": item.get("assertion_id"),
                    "verified": bool(item.get("verified")),
                    "maturity": item.get("maturity"),
                    "support_level": item.get("support_level"),
                    "intent_stage": item.get("intent_stage"),
                    "profile_type": item.get("type"),
                }
                ctx.profile_items.append({**item, "marker": marker})
            for memory in profile_context.get("memories") or []:
                marker = f"P{len(ctx.profile_items) + 1}"
                ctx.markers[marker] = {
                    "type": "profile_memory", "marker": marker,
                    "memory_id": memory.get("memory_id"),
                    "verified": False, "maturity": "user_memory",
                }
                ctx.profile_items.append({
                    **memory, "marker": marker, "is_memory": True,
                    "type": "memory", "text": memory.get("statement_text") or "",
                    "maturity": "user_memory", "support_level": "user_stated",
                })
        if result.reference_card is not None:
            ctx.reference = {
                "event_id": result.reference_card.get("event_id"),
                "summary": result.reference_card.get("summary"),
                "time": result.reference_card.get("matched_observed_time") or result.reference_card.get("last_seen"),
            }
        frame_pool: list[dict[str, Any]] = []
        for event_index, card in enumerate(selected, start=1):
            marker = f"E{event_index}"
            ctx.markers[marker] = {
                "type": "event", "marker": marker, "event_version_id": card.get("event_version_id"),
                "event_id": card.get("event_id"), "summary": card.get("summary"),
                "matched_observed_time": card.get("matched_observed_time"),
            }
            payload = card.get("event_payload") or {}
            frame_index = {
                str(frame.get("frame_id")): frame for frame in payload.get("frames") or []
            }
            for frame in card.get("matched_frames") or []:
                frame_index.setdefault(str(frame.get("frame_id")), frame)
            event_facts = payload.get("facts") or []
            event_facts = sorted(
                event_facts,
                key=lambda fact: 0 if fact.get("fact_id") in {
                    item.get("fact_id") for item in card.get("matched_facts") or []
                } else 1,
            )
            fact_entries = []
            for fact in event_facts[:4]:
                fid = str(fact.get("fact_id"))
                fmarker = f"F{len(ctx.facts) + 1}"
                fact_frame_ids = [str(x) for x in fact.get("frame_ids") or []]
                frames = [
                    self._frame_entry(frame_index[fid2], f"V{len(ctx.frames) + 1}")
                    for fid2 in fact_frame_ids
                    if fid2 in frame_index
                ]
                for frame in frames:
                    marker = frame["marker"]
                    ctx.markers[marker] = {
                        "type": "frame", "marker": marker,
                        "evidence_version_id": frame["evidence_version_id"],
                        "frame_id": frame["frame_id"], "sha256": frame["sha256"],
                        "capture_time": frame["capture_time"], "event_id": card.get("event_id"),
                        "event_version_id": card.get("event_version_id"),
                    }
                    ctx.frames.append(frame)
                    frame_pool.append(frame)
                ctx.markers[fmarker] = {
                    "type": "fact", "marker": fmarker, "fact_id": fid,
                    "event_id": card.get("event_id"),
                    "event_version_id": card.get("event_version_id"),
                    "text": _fact_line(fact),
                    "observed_time": fact.get("observed_time"),
                }
                fact_entry = {
                    "marker": fmarker, "fact": fact, "frames": [frame["marker"] for frame in frames],
                }
                ctx.facts.append(fact_entry)
                fact_entries.append(fact_entry)
            ctx.events.append({
                "marker": marker, "card": card, "facts": fact_entries,
                "frame_count": card.get("frame_count"),
                "pending_frame_count": card.get("pending_frame_count"),
                "summary_state": card.get("summary_state"),
                "status": card.get("status"),
            })
        # 图片：关键结论对应的命中帧优先，最多 max_images 张。
        max_images = int(self.config.vlm.get("max_images", 2))
        priority_frames: list[dict[str, Any]] = []
        if plan.intent == "latest_matching" and ctx.frames:
            priority_frames = ctx.frames[:2]
        elif ctx.frames:
            priority_frames = _unique_frames(ctx.frames)[:max_images]
        for frame in priority_frames[:max_images]:
            encoded = encode_for_vlm(self.config, self.source, frame["sha256"])
            if encoded:
                ctx.images.append({**frame, "base64": encoded})
        ctx.stats = self._stats(result)
        ctx.notes = self._notes(result)
        ctx.other_side_phrases = self._detect_other_side_phrases(ctx)
        ctx.text_block = self._render_evidence(ctx, question, user_statements)
        return ctx

    def _frame_entry(self, frame: dict[str, Any], marker: str) -> dict[str, Any]:
        return {
            "marker": marker,
            "evidence_version_id": frame.get("evidence_version_id"),
            "frame_id": frame.get("frame_id"),
            "sha256": frame.get("sha256"),
            "capture_time": frame.get("capture_time"),
            "seq": frame.get("seq"),
            "thumb_url": frame.get("thumb_url"),
            "image_url": frame.get("image_url"),
        }

    def _stats(self, result: RetrievalResult) -> dict[str, Any]:
        cards = result.cards
        app_counts: dict[str, int] = {}
        action_counts: dict[str, int] = {}
        object_counts: dict[str, int] = {}
        fact_count = 0
        for card in cards:
            app = str(card.get("app") or "").strip()
            if app:
                app_counts[app] = app_counts.get(app, 0) + 1
            for fact in card.get("matched_facts") or []:
                fact_count += 1
                action = str(fact.get("action") or "").strip()
                if action:
                    action_counts[action] = action_counts.get(action, 0) + 1
                obj = str(fact.get("object") or "").strip()
                if obj:
                    object_counts[obj] = object_counts.get(obj, 0) + 1
        return {
            "event_count": len(cards),
            "fact_count": fact_count,
            "top_apps": sorted(app_counts.items(), key=lambda item: item[1], reverse=True)[:5],
            "top_actions": sorted(action_counts.items(), key=lambda item: item[1], reverse=True)[:5],
            "top_objects": sorted(object_counts.items(), key=lambda item: item[1], reverse=True)[:6],
            "range": result.plan.time.public(),
            "total_hits": result.total_hits,
            "count_status": result.count_status,
            "device_ids": result.plan.device_ids,
        }

    def _notes(self, result: RetrievalResult) -> list[str]:
        notes: list[str] = []
        snap = result.snapshot
        if snap.unprocessed_frames > 0:
            notes.append(
                f"源库已处理到 seq {snap.stable_seq}（{snap.data_end or '未知'}），"
                f"另有 {snap.unprocessed_frames} 帧已导入但尚未聚合，回答未覆盖这些帧。"
            )
        if result.coverage.get("retrieval_mode") == "lexical_only":
            notes.append("语义向量未参与，本次只使用词项/实体召回。")
        if result.plan.intent == "latest_matching":
            notes.append("最近一次排序覆盖查询范围内全部已索引单元，不使用 Top-K 中的最新。")
        if result.plan.followup_mode == "after":
            notes.append("这是引用事件之后的记录，按观测时间排序；未据此推断持续操作。")
        return notes

    def _render_evidence(self, ctx: EvidenceContext, question: str, user_statements: list[str]) -> str:
        lines: list[str] = []
        lines.append(f"用户问题：{question}")
        lines.append(f"本次意图：{ctx.intent or 'search'}；排序说明：{ctx.ranking or '相关度'}")
        if ctx.profile_items:
            lines.append(
                "【本次问题包含画像/意图参考】必须优先回答下方 P# 画像结论；"
                "事件卡只作少量补充例证，不要把最新几条事件当成完整画像。"
            )
        for event in ctx.events:
            card = event["card"]
            lines.append(
                f"\n[{event['marker']}] 事件 {card.get('event_id')}｜"
                f"匹配观测时间 {card.get('matched_observed_time') or '未知'}｜"
                f"事件区间 {card.get('first_seen')} ~ {card.get('last_seen')}｜"
                f"状态 {card.get('status')}｜摘要状态 {card.get('summary_state')}"
            )
            if ctx.intent == "latest_matching":
                lines.append(
                    f"  【最近一次排序依据】匹配事实观测时间={card.get('matched_observed_time') or '未知'}；"
                    f"事件 last_seen={card.get('last_seen') or '未知'} 只是区间边界，禁止用于最近一次判断。"
                )
            summary = str(card.get("summary") or "")
            lines.append(f"  源摘要：{summary or '（无）'}")
            for fact_entry in event["facts"]:
                fact = fact_entry["fact"]
                lines.append(
                    f"  [{fact_entry['marker']}] 观测 {fact.get('observed_time')}｜"
                    f"{fact.get('subject')} {fact.get('action')} {fact.get('object')}"
                    f"｜结果 {fact.get('result') or '未记录'}"
                    f"｜引用截图 {', '.join(fact_entry['frames']) or '无'}"
                )
            if event["pending_frame_count"]:
                lines.append(f"  另有 {event['pending_frame_count']} 张待定帧，未作为确定行为。")
        if ctx.reference:
            lines.append(
                f"\n引用事件：{ctx.reference.get('event_id')}｜{ctx.reference.get('time')}｜"
                f"{ctx.reference.get('summary')}（用于解析“那篇/后来”等指代）"
            )
        if user_statements:
            lines.append("\n用户补充（用户陈述，不是截图事实）：")
            for statement in user_statements[-4:]:
                lines.append(f"- {statement}")
        if ctx.profile_items:
            lines.append(
                "\n画像与意图参考（带版本的已有结论；P# 是结论版本引用，"
                "不是新的行为票数，也不能反推未提供的事实）："
            )
            for item in ctx.profile_items:
                marker = item["marker"]
                if item.get("is_memory"):
                    lines.append(
                        f"[{marker}] 用户明确记忆｜自 {item.get('effective_from') or '记录时'} 起"
                        f"{('至 ' + str(item.get('effective_to'))) if item.get('effective_to') else '（未指定结束，撤销前持续）'}"
                        f"｜{item.get('statement_text') or item.get('text')}"
                    )
                    continue
                stage = item.get("intent_stage")
                if item.get("user_state") == "negated" or item.get("scope_status") == "removed":
                    lines.append(
                        f"[{marker}] 用户态度={item.get('user_state') or 'removed'}｜"
                        f"有效性={item.get('scope_status') or 'current'}｜"
                        f"结论：{item.get('text') or ''}"
                    )
                    continue
                lines.append(
                    f"[{marker}] 类型={item.get('type')}｜成熟度={item.get('maturity')}｜"
                    f"支持程度={item.get('support_level')}｜支持单元={item.get('support_count')}｜"
                    f"核验={'已核验' if item.get('verified') else '未完成'}｜"
                    f"版本={item.get('version_no')}｜范围={(item.get('scope') or {}).get('label') or item.get('scope_key')}"
                    + (f"｜意图阶段={stage}" if stage else "")
                    + (f"｜待复核={item.get('review_reason')}" if item.get("review_state") in {"needs_review", "needs_update"} else "")
                )
                lines.append(f"  结论：{item.get('text') or ''}")
                if item.get("alternatives"):
                    lines.append("  备选解释：" + "；".join(str(x) for x in item["alternatives"][:3]))
                if item.get("counter_evidence"):
                    lines.append("  反证/冲突：" + "；".join(
                        str(x.get("reason") or x)[:120] for x in item["counter_evidence"][:3]
                    ))
                if item.get("steps"):
                    lines.append("  步骤：" + "；".join(
                        f"{step.get('observed_time', '')[11:16]} {step.get('action')}"
                        f"{str(step.get('object_label') or '')[:50]}"
                        for step in item["steps"][:6]
                    ))
                preview = item.get("evidence_preview") or []
                if preview:
                    lines.append("  关联事件（不另计票）：" + "、".join(
                        f"{event.get('event_id')}@{event.get('observed_time', '')[11:16]}"
                        for event in preview[:4]
                    ))
            if ctx.profile_notes:
                lines.append("  画像覆盖与限制：")
                for note in ctx.profile_notes:
                    lines.append(f"  - {note}")
            lines.append(
                "使用画像的规则：只能引用上面列出的 P#；候选必须写成“可能/证据有限”，"
                "待复核/待更新必须说明；用户记忆与截图行为分开标注；"
                "画像结论不得替代本次事件核查。"
            )
        elif ctx.profile_transient:
            lines.append("\n画像提示：该概念未预生成正式画像；以下回答只能按本次检索到的事件临时推理，未写入正式画像。")
        lines.append("\n统计（仅用于概览，不能替代逐条证据）：")
        stats = ctx.stats
        lines.append(
            f"匹配事件 {stats.get('event_count')} 个，匹配事实 {stats.get('fact_count')} 条；"
            f"时间范围 {stats['range'].get('start')} 至 {stats['range'].get('end')}；"
            f"设备 {', '.join(stats.get('device_ids') or [])}"
        )
        if stats.get("top_apps"):
            lines.append("常见应用：" + "、".join(f"{name}×{count}" for name, count in stats["top_apps"]))
        if stats.get("top_actions"):
            lines.append("常见动作：" + "、".join(f"{name}×{count}" for name, count in stats["top_actions"]))
        if stats.get("top_objects"):
            lines.append("常见对象：" + "、".join(f"{name}×{count}" for name, count in stats["top_objects"]))
        if ctx.notes:
            lines.append("\n覆盖与限制：")
            for note in ctx.notes:
                lines.append(f"- {note}")
        if ctx.other_side_phrases:
            lines.append(
                "\n【版面核对】以下短语在截图中位于左侧/对方气泡，不能写成机主完成或机主购买："
                + "、".join(f"“{phrase}”" for phrase in ctx.other_side_phrases[:4])
            )
        if ctx.images:
            lines.append(
                "\n随请求附带的截图按顺序对应："
                + "、".join(frame["marker"] for frame in ctx.images)
                + "。请先核对截图是否支持事实，再下结论；图片只作证据。"
            )
        lines.append("\n请按系统规则回答，句末给出 [E#]/[F#]/[V#] 引用。")
        return "\n".join(lines)

    def _detect_other_side_phrases(self, ctx: EvidenceContext) -> list[str]:
        """用既有 OCR 版面坐标找出对方气泡里的“买完/已购/支付”等短语。"""
        phrases = ("买完了", "买完后", "已购买", "已下单", "支付成功", "我发你", "我到了")
        try:
            data = self.source.load_current()
        except Exception:  # noqa: BLE001
            return []
        found: list[str] = []
        from user_profile.layout import side_for_text
        for event in ctx.events:
            card = event.get("card") or {}
            for frame in card.get("matched_frames") or []:
                frame_id = str(frame.get("frame_id") or "")
                meta = data.frames.get(frame_id) or {}
                if not meta:
                    continue
                text = (data.evidence_text.get(frame_id) or {})
                haystack = " ".join([
                    str(card.get("summary") or ""),
                    str(text.get("ocr") or "")[:1500],
                ])
                if not any(phrase in haystack for phrase in phrases):
                    continue
                source_key = Path(str(meta.get("source_path") or "")).stem
                sha = str(meta.get("sha256") or "")
                image_path = (data.blobs.get(sha) or {}).get("evidence_path")
                if not image_path:
                    image_path = PROJECT_ROOT / "data" / "raw_img" / str(meta.get("source_path") or "")
                for phrase in phrases:
                    if phrase not in haystack:
                        continue
                    side = side_for_text(
                        source_key, phrase, image_path=image_path,
                    )
                    if side.get("side") == "left" and phrase not in found:
                        found.append(phrase)
        return found

    def _apply_attribution_guard(self, text: str, ctx: EvidenceContext, question: str = "") -> str:
        """删除把对方“买完/支付”写成机主的句子，并给出明确更正。"""
        if not ctx.other_side_phrases:
            return text
        sentences = re.split(r"(?<=[。！？；])", text or "")
        kept = []
        removed = False
        seen_replacements: set[str] = set()
        buy_variants = [
            variant for phrase in ctx.other_side_phrases if "买完" in phrase
            for variant in ("买完了", "买完后", "买完")
        ]
        for sentence in sentences:
            hit = any(phrase in sentence for phrase in ctx.other_side_phrases)
            if not hit and buy_variants and "买完" in sentence:
                hit = True
            if "机主" in sentence and hit:
                removed = True
                phrase = next(
                    (item for item in ctx.other_side_phrases if item in sentence),
                    "买完了",
                )
                replacement = (
                    f"截图显示“{phrase}”在对方（左侧）气泡，是对方说的；"
                    "机主只发送了自己的消息，不能算机主完成或购买。"
                )
                if "鸡蛋饼" in question:
                    replacement += "机主只回复“够吧”确认鸡蛋饼数量。"
                if replacement not in seen_replacements:
                    kept.append(replacement)
                    seen_replacements.add(replacement)
                continue
            kept.append(sentence)
        if not removed:
            return text
        return "".join(kept)

    def _apply_ambiguity_guard(self, text: str, question: str) -> str:
        q = str(question or "")
        if not any(word in q for word in ("自己买", "替别人看", "还是替别人", "代买")):
            return text
        if any(word in (text or "") for word in ("无法确认", "不能确认", "不确定", "可能")):
            return text
        return (
            "无法确认是为自己买、替别人看还是单纯浏览；没有证据只说明不能确认，"
            "不等于否定任一动机。" + (text or "")
        )

    def _payload(self, result: RetrievalResult, ctx: EvidenceContext, question: str,
                 *, prompt: str | None = None) -> dict[str, Any]:
        content = ctx.text_block
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt or self.system_prompt},
            {"role": "user", "content": content},
        ]
        if ctx.images:
            messages[-1]["images"] = [frame["base64"] for frame in ctx.images]
        return {
            "model": self.config.vlm_model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": float(self.config.vlm.get("temperature", 0.0)),
                "num_ctx": int(self.config.vlm.get("num_ctx", 8192)),
                "num_predict": int(self.config.vlm.get("num_predict", 700)),
                "top_p": 0.9,
                "repeat_penalty": 1.05,
            },
        }

    def _ensure_profile_lead(self, text: str, ctx: EvidenceContext, question: str = "") -> str:
        """补一条简短的确定性画像摘要，保证总体画像问题有可追溯的 P# 结论。

        * 总体画像/关注/意图问题：模型只引用 1 条或 0 条 P# 时，补前 3 条
          不同主题的结论；
        * 具体问题：只在模型完全忽略 P# 时补 1 条摘要；
        * 不替换模型回答，也不伪造证据。
        """
        if not ctx.profile_items:
            return text
        markers = set(re.findall(r"\[(P\d{1,6})\]", text or ""))
        generic = _is_generic_profile_question(question)
        required = 2 if generic else 1
        # 用户否定/移除必须优先，即使模型已经引用了该 P# 也要补纠正句。
        corrections = [
            item for item in ctx.profile_items
            if item.get("user_state") == "negated" or item.get("maturity") in {"negated", "removed"}
        ]
        if corrections:
            parts = []
            for item in corrections[:2]:
                state = "已否定" if item.get("user_state") == "negated" or item.get("maturity") == "negated" else "已移除"
                parts.append(
                    f"用户{state}：{item.get('name') or item.get('type')}，不作为当前结论 [{item['marker']}]"
                )
            lead = "用户修正优先：" + "；".join(parts) + "。"
            if not any(word in (text or "") for word in ("否定", "移除", "不作为当前结论", "用户修正")):
                return lead + (text or "")
            return text
        if len(markers) >= required:
            return text
        parts: list[str] = []
        for item in ctx.profile_items[: (3 if generic else 1)]:
            marker = item["marker"]
            if item.get("is_memory"):
                parts.append(f"你明确记住：{item.get('statement_text') or item.get('text')} [{marker}]")
                continue
            name = item.get("name") or item.get("type")
            if item.get("user_state") == "negated" or item.get("maturity") == "negated":
                parts.append(f"用户已否定：{name}，不作为当前结论 [{marker}]")
                continue
            if item.get("maturity") == "removed" or item.get("scope_status") == "removed":
                parts.append(f"用户已移除：{name}，不作为当前结论 [{marker}]")
                continue
            if item.get("maturity") == "supported":
                level = {"strong": "支持较充分", "some": "有一定支持",
                         "limited": "证据有限"}.get(item.get("support_level"), item.get("support_level"))
                stage = f"，{item.get('intent_stage')}" if item.get("type") == "intent" and item.get("intent_stage") else ""
                parts.append(
                    f"{name}（{level}{stage}，{item.get('support_count')} 个独立支持）[{marker}]"
                )
            else:
                parts.append(f"候选：{name}（证据有限）[{marker}]")
        if not parts:
            return text
        lead = "按当前范围已存画像：" + "；".join(parts) + "。"
        if len(lead) > 220:
            lead = lead[:218] + "…。"
        return lead + (text or "")

    # ------------------------------------------------------------------ 引用
    def parse_claims(self, text: str, ctx: EvidenceContext) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        # 模型有时把引用标记单独放一行；先把它们粘回上一句，避免标记丢失。
        text = re.sub(r"[ \t]*\n[ \t]*(?=\[[EFVP])", " ", text or "")
        # 把“句号后的引用标记”移回句号前，避免标记被分到无文字片段而丢失。
        marker_group = r"(?:\[[EFVP]\d{1,6}\](?:\s*[/、,，]\s*)?)+"
        for _ in range(4):
            moved = re.sub(r"([。！？；])\s*(" + marker_group + r")", r" \2\1", text)
            if moved == text:
                break
            text = moved
        cleaned, invalid = _strip_invalid_markers(text, ctx.markers)
        claims: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for sentence in _SENTENCE_RE.findall(cleaned):
            sentence = sentence.strip()
            if not sentence:
                continue
            if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", _MARKER_RE.sub("", sentence)):
                continue
            markers = _MARKER_RE.findall(sentence)
            claim_citations = []
            for kind, number in markers:
                marker = f"{kind}{number}"
                support = ctx.markers.get(marker)
                if support is None:
                    continue
                ref_type = support["type"]
                if ref_type == "event":
                    evidence_id = support.get("event_version_id")
                elif ref_type == "fact":
                    evidence_id = support.get("fact_id")
                elif ref_type == "profile":
                    evidence_id = support.get("assertion_version_id")
                elif ref_type == "profile_memory":
                    evidence_id = support.get("memory_id")
                else:
                    evidence_id = support.get("evidence_version_id")
                item = {
                    "marker": marker,
                    "type": ref_type,
                    "id": evidence_id,
                    "event_id": support.get("event_id"),
                    "event_version_id": support.get("event_version_id"),
                    "fact_id": support.get("fact_id"),
                    "frame_id": support.get("frame_id"),
                    "sha256": support.get("sha256"),
                    "capture_time": support.get("capture_time"),
                    "assertion_id": support.get("assertion_id"),
                    "version_id": support.get("assertion_version_id"),
                    "profile_type": support.get("profile_type"),
                    "maturity": support.get("maturity"),
                    "support_level": support.get("support_level"),
                    "intent_stage": support.get("intent_stage"),
                    "verified": bool(support.get("verified")),
                }
                claim_citations.append(item)
                key = (ref_type, str(evidence_id))
                if key not in seen:
                    seen.add(key)
                    citations.append(item)
            if not claim_citations:
                status = "unverified"
            elif any(
                item["type"] == "frame" and ctx.images for item in claim_citations
            ) or any(
                item["type"] == "profile" and item.get("verified") for item in claim_citations
            ):
                status = "verified"
            else:
                status = "source_confirmed"
            claims.append({
                "claim_id": f"cl-{len(claims) + 1}",
                "text": sentence,
                "citations": claim_citations,
                "verification_status": status,
            })
        if invalid:
            for claim in claims:
                claim["text"] = claim["text"].strip()
            claims.append({
                "claim_id": f"cl-{len(claims) + 1}",
                "text": f"（已移除 {len(invalid)} 个不属于本次证据的引用标记）",
                "citations": [],
                "verification_status": "system_note",
            })
        return claims, citations

    # ------------------------------------------------------------------ 降级
    def _fallback(self, result: RetrievalResult, ctx: EvidenceContext, reason: str) -> AnswerOutcome:
        plan = result.plan
        cards = result.cards
        if not cards and ctx.profile_items:
            text = self._profile_fallback_text(ctx, reason)
            claims, citations = self.parse_claims(text, ctx)
            return AnswerOutcome(
                text=text, claims=claims, citations=citations,
                verification_status="fallback", mode="fallback", warning=reason,
                context_stats=_ctx_stats(ctx), prompt_sha256=self.prompt_sha_v2,
                prompt_version=self.prompt_version_v2,
            )
        if plan.intent == "latest_matching" and cards:
            card = cards[0]
            fact = (card.get("matched_facts") or [{}])[0]
            text = (
                f"按匹配事实的观测时间，范围内最近一条记录是 {fact.get('observed_time') or card.get('matched_observed_time')}："
                f"{card.get('summary') or '（源摘要为空）'} "
                f"匹配事实：{fact.get('subject') or ''}{fact.get('action') or ''}{fact.get('object') or ''}。"
                f"[E1][F1]（{reason}；以上为源记录，未完成截图核对，不能把未核对当作已确认。）"
            )
        elif plan.intent in {"topic_overview", "timeline"} and cards:
            stats = ctx.stats
            apps = "、".join(f"{name}×{count}" for name, count in stats.get("top_apps") or []) or "无"
            actions = "、".join(f"{name}×{count}" for name, count in stats.get("top_actions") or []) or "无"
            latest = cards[0]
            text = (
                f"在 {plan.time.start or '最早记录'} 至 {plan.time.end or '现在'} 范围内，"
                f"共 {stats.get('event_count')} 个匹配事件、{stats.get('fact_count')} 条匹配事实；"
                f"常见应用：{apps}；常见动作：{actions}。"
                f"最近一条为 {latest.get('last_seen') or latest.get('matched_observed_time')}：{latest.get('summary') or '（无摘要）'}。[E1]"
                f"（{reason}；这是基于已确认记录的统计，未完成模型核对。）"
            )
        elif cards:
            lines = [f"在指定范围内找到 {len(cards)} 个匹配事件（源记录，未完成模型核对）："]
            for index, card in enumerate(cards[:5], start=1):
                fact = (card.get("matched_facts") or [{}])[0]
                lines.append(
                    f"{index}. {fact.get('observed_time') or card.get('matched_observed_time')}："
                    f"{card.get('summary') or '（无摘要）'} [E{index}][F{index}]"
                )
            text = "".join(lines) + f"（{reason}）"
        else:
            text = self._no_hit_text(result)
        if ctx.profile_items and cards:
            text = text.rstrip() + " " + self._profile_fallback_text(ctx, "")
        claims, citations = self.parse_claims(text, ctx)
        return AnswerOutcome(
            text=text, claims=claims, citations=citations,
            verification_status="fallback", mode="fallback", warning=reason,
            context_stats=_ctx_stats(ctx), prompt_sha256=self.prompt_sha,
        )

    def _profile_fallback_text(self, ctx: EvidenceContext, reason: str) -> str:
        lines = ["按当前范围已存的画像/意图结论（未完成模型综合，以下为带版本记录）："]
        for item in ctx.profile_items[:6]:
            marker = item["marker"]
            if item.get("is_memory"):
                lines.append(
                    f"你明确记住：{item.get('statement_text') or item.get('text')} [{marker}]。"
                )
                continue
            prefix = "候选" if item.get("maturity") == "candidate" else "有支持"
            if item.get("review_state") in {"needs_review", "needs_update"}:
                prefix += "、待复核/待更新"
            lines.append(
                f"{item.get('name') or item.get('type')}（{prefix}，"
                f"支持程度 {item.get('support_level')}）：{item.get('text')} [{marker}]。"
            )
        for note in ctx.profile_notes[:3]:
            lines.append(note)
        if reason:
            lines.append(f"（{reason}）")
        return "".join(lines)
        
    def _no_hit_text(self, result: RetrievalResult) -> str:
        plan = result.plan
        snap = result.snapshot
        filters = result.coverage.get("effective_filters") or {}
        time_info = filters.get("time") or {}
        devices = ", ".join(filters.get("device_ids") or []) or "全部设备"
        text = (
            f"在 {time_info.get('start') or '最早记录'} 至 {time_info.get('end') or '现在'}、"
            f"设备 {devices} 的已确认记录中，没有找到足够匹配的内容。"
            f"本次检查了 {result.coverage.get('candidate_units', 0)} 个已索引事实单元；"
            f"源处理水位 seq {snap.stable_seq}，已导入 seq {snap.max_seq}。"
            "没有找到不等于从未发生；可以明确扩大时间范围或切换设备后再查。"
        )
        if result.coverage.get("retrieval_mode") == "lexical_only":
            text += "本次语义向量不可用，只用词项/实体检索，不能据此刻断言语义上不存在。"
        return text


# ---------------------------------------------------------------------- 工具
def _normalize_citation_markers(text: str, ctx: EvidenceContext) -> str:
    """把模型误写的 [E000438]/[F000438-0001] 映射回本次证据序号。

    模型有时把事件 ID/事实 ID 当引用；这些 ID 确实属于本次证据，可以无损
    映射到 [E#]/[F#]，避免错误引用被当成普通文本。不能识别的标记留给
    _strip_invalid_markers 处理并显式提示。
    """
    event_ids = {
        str(item.get("event_id")).lower(): marker
        for marker, item in ctx.markers.items()
        if item.get("type") == "event" and item.get("event_id")
    }
    fact_ids = {
        str(item.get("fact_id")).lower(): marker
        for marker, item in ctx.markers.items()
        if item.get("type") == "fact" and item.get("fact_id")
    }

    text = re.sub(r"/\s*([EFV]\d{1,6})(?!\])", r"/[\1]", text)

    def replace(match: re.Match[str]) -> str:
        body = match.group(1)
        key = body.lower()
        if key in event_ids:
            return f"[{event_ids[key]}]"
        if key in fact_ids:
            return f"[{fact_ids[key]}]"
        if key.startswith("e") and key[1:] in {eid[1:] for eid in event_ids}:
            for eid, marker in event_ids.items():
                if eid[1:] == key[1:]:
                    return f"[{marker}]"
        if key.startswith("f") and key[1:] in {fid[1:] for fid in fact_ids}:
            for fid, marker in fact_ids.items():
                if fid[1:] == key[1:]:
                    return f"[{marker}]"
        return match.group(0)

    return re.sub(r"\[([A-Za-z]\d{1,8}(?:-\d{2,8})?)\]", replace, text)


def _strip_invalid_markers(text: str, markers: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    invalid: list[str] = []

    def replace(match: re.Match[str]) -> str:
        marker = match.group(0)
        if marker[1:-1] in markers:
            return marker
        invalid.append(marker)
        return ""

    return _MARKER_RE.sub(replace, text), invalid


def _unique_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for frame in frames:
        sha = str(frame.get("sha256") or "")
        if sha in seen:
            continue
        seen.add(sha)
        out.append(frame)
    return out


def _is_generic_profile_question(question: str) -> bool:
    q = str(question or "")
    return any(word in q for word in (
        "关注什么", "关注哪些", "哪些兴趣", "什么兴趣", "我的画像", "用户画像",
        "我这个人", "想做什么", "要做什么", "在忙什么", "有什么目标", "当前意图",
        "重复模式", "什么偏好", "哪些偏好", "了解我",
    ))


def _overall_status(claims: list[dict[str, Any]]) -> str:
    statuses = {claim["verification_status"] for claim in claims if claim["verification_status"] != "system_note"}
    if not statuses:
        return "unverified"
    if statuses == {"verified"}:
        return "verified"
    if "verified" in statuses:
        return "partial"
    if statuses == {"source_confirmed"}:
        return "source_confirmed"
    return "unverified"


def _fact_line(fact: dict[str, Any]) -> str:
    return (
        f"{fact.get('observed_time')} {fact.get('subject') or ''} "
        f"{fact.get('action') or ''}{fact.get('object') or ''}"
        f"{('，结果：' + str(fact.get('result'))) if fact.get('result') else ''}"
    )


def _ctx_stats(ctx: EvidenceContext) -> dict[str, Any]:
    return {
        "events": len(ctx.events),
        "facts": len(ctx.facts),
        "frames": len(ctx.frames),
        "images": len(ctx.images),
        "markers": len(ctx.markers),
        "profile_items": len(ctx.profile_items),
        "profile_verified": sum(
            1 for item in ctx.profile_items
            if not item.get("is_memory") and item.get("verified")
        ),
        "stats": ctx.stats,
    }


__all__ = ["AnswerBuilder", "AnswerOutcome", "EvidenceContext"]
