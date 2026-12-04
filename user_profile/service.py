"""画像分析服务：快照 → 观测 → 概念/门槛 → 核验 → 版本提交 → 展示/问答。

模型调用（概念命名、意图草稿、关键证据核验）都在数据库事务之外，并经过共享
调度服务；失败只改变任务/核验状态，不改变用户意图阶段。
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from user_profile import taxonomy
from user_profile.config import ProfileConfig
from user_profile.features import build_observations
from user_profile.inference import (
    AssertionDraft,
    CounterDraft,
    draft_assertions,
    finalize_with_verification,
)
from user_profile.scope import AnalysisScope
from user_profile.store import ProfileStore, ProfileStoreError
from user_profile.vlm import ProfileVLM
from retrieval.config import RetrievalConfig
from retrieval.db import utc_now
from retrieval.source import SourceReader, SourceSnapshot, SourceUnavailable

LOGGER = logging.getLogger("retrieval.profile")


class ProfileService:
    def __init__(
        self,
        config: RetrievalConfig,
        profile_config: ProfileConfig,
        source: SourceReader,
        store: ProfileStore,
        vlm: ProfileVLM | None = None,
    ) -> None:
        self.config = config
        self.profile = profile_config
        self.source = source
        self.store = store
        self.vlm = vlm or ProfileVLM(profile_config, config, source)
        self._labels: dict[str, dict[str, Any]] = {}
        self._labels_at = 0.0

    # ------------------------------------------------------------------ 分析
    def analyze_scope(self, scope: AnalysisScope, *, job_id: str | None = None,
                      requested_by: str = "job") -> dict[str, Any]:
        started = time.perf_counter()
        self._progress(job_id, {"stage": "snapshot", "scope": scope.public()})
        data = self.source.load_current(force=True)
        snapshot = data.snapshot
        self._progress(job_id, {"stage": "observations"})
        observations = build_observations(data, scope)
        concept_labels, labeling = self._label_concepts(observations)
        self._progress(job_id, {
            "stage": "drafts", "observations": len(observations),
            "concepts": len({c["key"] for obs in observations for c in obs.concepts}),
        })
        drafts = draft_assertions(
            observations, self.profile, concept_labels=concept_labels, tz=self.config.tz,
        )
        model_identity = self.vlm.model_identity() if self.vlm else {}
        verification_stats = {"checked_units": 0, "supports": 0, "contradicts": 0,
                              "unclear": 0, "errors": 0, "cached": 0}
        if self.profile.verification_enabled and self.vlm and self.vlm.available():
            for index, draft in enumerate(drafts):
                if not draft.needs_verification:
                    continue
                self._progress(job_id, {
                    "stage": "verification",
                    "done": index, "total": len(drafts),
                    "assertion": draft.concept_name,
                })
                self._verify_draft(draft, data, verification_stats)
        else:
            for draft in drafts:
                if draft.needs_verification:
                    draft.coverage["verification"] = {
                        "verified": False,
                        "reason": "核验未启用或模型调度不可用，保持候选",
                        "checked_units": 0,
                        "total_units": len(draft.units),
                    }
        self._progress(job_id, {"stage": "commit", "drafts": len(drafts)})
        conflicts = sum(1 for obs in observations if obs.attribution_conflict)
        coverage = {
            "observations": len(observations),
            "events": len({obs.event_id for obs in observations}),
            "scope": scope.public(),
            "source": scope.source_binding(
                snapshot, rules_version=self.profile.rules_version,
                prompt_version=self.profile.feature_prompt_version,
            ),
            "labeling": labeling,
            "verification": verification_stats,
            "attribution_conflicts_excluded": conflicts,
            "attribution_note": (
                "已用既有 OCR 版面坐标核对聊天气泡左右归属；左侧消息不升级为机主发送。"
                if conflicts else "未发现需要排除的左右归属冲突。"
            ),
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
        summary = self.store.commit_analysis(
            drafts=drafts, scope=scope, snapshot=snapshot,
            coverage=coverage, model_identity=model_identity,
        )
        summary["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
        summary["verification"] = verification_stats
        summary["model_identity"] = model_identity
        return summary

    def _progress(self, job_id: str | None, progress: dict[str, Any]) -> None:
        if job_id:
            try:
                self.store.update_job_progress(job_id, progress)
            except Exception:  # noqa: BLE001
                LOGGER.debug("更新画像任务进度失败", exc_info=True)

    def _label_concepts(self, observations: list) -> tuple[dict[str, str], dict[str, Any]]:
        groups: dict[str, list] = {}
        for obs in observations:
            for concept in obs.concepts:
                groups.setdefault(str(concept["key"]), []).append(obs)
        if not groups or not self.vlm or not self.profile.cluster_label_enabled:
            return {}, {"enabled": bool(self.profile.cluster_label_enabled),
                        "labeled": 0, "fallback": len(groups)}
        if not self.vlm.available():
            return {}, {"enabled": True, "labeled": 0, "fallback": len(groups),
                        "reason": "模型调度不可用，使用规则名"}
        ranked = sorted(groups.items(), key=lambda item: -len(item[1]))[:14]
        labels: dict[str, str] = {}
        labeled = 0
        errors = 0
        for start in range(0, len(ranked), 5):
            chunk = ranked[start:start + 5]
            clusters = []
            for key, members in chunk:
                rule_name = next(
                    (c.get("name") for obs in members for c in obs.concepts
                     if c.get("key") == key), key
                )
                samples = list(dict.fromkeys(
                    [str(obs.summary)[:220] for obs in members if obs.summary]
                ))[:4]
                clusters.append({"key": key, "rule_name": rule_name, "samples": samples})
            try:
                result = self.vlm.label_concepts(clusters)
            except Exception:  # noqa: BLE001
                result = {}
                errors += 1
            for key, item in (result or {}).items():
                name = str(item.get("name") or "").strip()
                if name and len(name) <= 40:
                    labels[key] = name
                    labeled += 1
        return labels, {
            "enabled": True, "labeled": labeled, "fallback": len(groups) - labeled,
            "errors": errors, "model": self.vlm.model_identity().get("name") if self.vlm else "",
            "prompt_version": self.profile.feature_prompt_version,
        }

    def _verify_draft(self, draft: AssertionDraft, data, stats: dict[str, int]) -> None:
        model = self.vlm.model_identity() if self.vlm else {}
        model_name = str(model.get("name") or self.config.vlm_model)
        model_digest = str(model.get("digest") or "")
        conclusion_hash = hashlib.sha256(draft.text.encode("utf-8")).hexdigest()
        verdicts: list[dict[str, Any]] = []
        contradicts: list[CounterDraft] = []
        checked = 0
        supports = 0
        units = sorted(
            draft.units, key=lambda unit: self._unit_score(unit, draft), reverse=True,
        )[: self.profile.verify_max_units]
        for unit in units:
            primary = unit.primary
            if not primary.primary_sha256:
                verdicts.append({"unit": unit.unit_id, "verdict": "no_frame",
                                 "reason": "支持单元缺少可定位截图"})
                continue
            caption = ""
            text_info = data.evidence_text.get(primary.primary_frame_id) or {}
            caption = (text_info.get("description") or text_info.get("ocr") or "")[:300]
            frame = {
                "frame_id": primary.primary_frame_id,
                "sha256": primary.primary_sha256,
                "observed_time": primary.observed_time,
                "caption": caption,
            }
            key = self.store.verification_key(
                sha256=primary.primary_sha256, fact_hash=primary.fact_hash,
                conclusion_hash=conclusion_hash, model=model_name,
                prompt_version=self.profile.verify_prompt_version,
            )
            cached = self.store.get_verification(key)
            if cached is not None:
                result = dict(cached.get("result") or {})
                result.setdefault("verdict", cached.get("verdict"))
                result["cached"] = True
                stats["cached"] += 1
            else:
                result = self.vlm.verify(
                    assertion_text=draft.text,
                    fact_text=(
                        f"{primary.observed_time} {primary.subject}{primary.action}"
                        f"{primary.object_label}；结果：{primary.result or '未记录'}；"
                        f"摘要：{primary.summary[:400]}"
                    ),
                    frames=[frame],
                ) or {"verdict": "unclear", "reason": "核验无返回"}
                if result.get("verdict") != "error":
                    self.store.put_verification(
                        key=key, verdict=str(result.get("verdict") or "unclear"),
                        result=result, sha256=primary.primary_sha256,
                        fact_hash=primary.fact_hash, conclusion_hash=conclusion_hash,
                        model=model_name, model_digest=model_digest,
                        prompt_version=self.profile.verify_prompt_version,
                        run_id=primary.run_id, event_id=primary.event_id,
                        fact_id=primary.fact_id, frame_id=primary.primary_frame_id,
                    )
            checked += 1
            verdict = str(result.get("verdict") or "unclear")
            verdicts.append({
                "unit": unit.unit_id, "event_id": primary.event_id,
                "fact_id": primary.fact_id, "frame_id": primary.primary_frame_id,
                "verdict": verdict, "reason": str(result.get("reason") or "")[:200],
                "cached": bool(result.get("cached")),
                "raw_response": str(result.get("raw_response") or "")[:4000],
            })
            if verdict == "supports":
                supports += 1
                stats["supports"] += 1
            elif verdict == "contradicts":
                stats["contradicts"] += 1
                contradicts.append(CounterDraft(
                    event_id=primary.event_id, fact_id=primary.fact_id,
                    frame_id=primary.primary_frame_id, sha256=primary.primary_sha256,
                    observed_time=primary.observed_time,
                    reason="关键截图核验与结论矛盾：" + str(result.get("reason") or "")[:150],
                    text=primary.summary[:200],
                ))
            elif verdict == "error":
                stats["errors"] += 1
            else:
                stats["unclear"] += 1
        stats["checked_units"] += checked
        verified = supports >= 1 and not contradicts
        if contradicts:
            draft.counter_evidence.extend(contradicts)
            draft.review_state = "needs_review"
            draft.review_reason = "关键证据核验出现直接矛盾，待人工复核"
        draft.coverage["verification"] = {
            "verified": verified,
            "checked_units": checked,
            "total_units": len(draft.units),
            "supports": supports,
            "contradicts": len(contradicts),
            "verdicts": verdicts,
            "model": model_name,
            "model_digest": model_digest,
            "prompt_version": self.profile.verify_prompt_version,
            "coverage_note": (
                f"已核验 {checked}/{len(draft.units)} 个关键支持单元；"
                "未核验单元不作为升级依据，仍保留在证据链中。"
            ),
        }
        finalize_with_verification(
            draft, verified=verified,
            coverage={"verification": draft.coverage["verification"]},
            direct_proof=(draft.assertion_type == "intent" and draft.intent_stage == "completed"),
        )

    def _unit_score(self, unit: Any, draft: AssertionDraft) -> float:
        """挑最能代表结论的关键支持单元，而不是按时间取最早几条。"""
        primary = unit.primary
        score = 0.0
        if draft.assertion_type in {"interest", "preference"}:
            for concept in primary.concepts:
                if concept.get("key") == draft.concept_key:
                    score += 6.0 * len(concept.get("hits") or [])
                    break
        if primary.self_authored:
            score += 2.0
        if primary.action_kind in {"input", "send", "complete"}:
            score += 1.0
        if any(word in primary.object_label for word in ("视频详情页", "消息列表")):
            score -= 1.0
        if draft.concept_name and draft.concept_name in (primary.text or ""):
            score += 2.0
        score += min(len(primary.summary) + len(primary.text), 1200) / 2400.0
        return score

    # ------------------------------------------------------------------ 范围/任务
    def scope_from_filters(self, filters: dict[str, Any] | None) -> AnalysisScope:
        return AnalysisScope.from_filters(
            filters, now=datetime.now(self.config.tz), config=self.config,
        )

    def scope_for_request(self, plan: Any, filters: dict[str, Any] | None) -> AnalysisScope:
        explicit = dict(filters or {})
        if any(explicit.get(key) for key in ("preset", "start", "end", "all_time")):
            return self.scope_from_filters(explicit)
        time_range = getattr(plan, "time", None)
        payload: dict[str, Any] = {}
        if time_range is not None:
            if time_range.preset in {"24h", "30m", "today", "yesterday", "all", "7d", "30d"}:
                payload["preset"] = time_range.preset
            else:
                payload["start"] = time_range.start
                payload["end"] = time_range.end
        payload["device_ids"] = list(getattr(plan, "device_ids", []) or [])
        return self.scope_from_filters(payload)

    def ensure_analysis(self, scope: AnalysisScope, *, requested_by: str = "api") -> dict[str, Any]:
        snapshot = self.source.snapshot()
        state = self.store.scope_state(scope.scope_key)
        watermark = self.store.watermark(scope.scope_key)
        if state and state["status"] in {"queued", "running"}:
            return {"status": state["status"], "job_id": state.get("last_job_id"),
                    "queued": False}
        if (
            watermark
            and int(watermark.get("source_state_version") or -1) == snapshot.state_version
            and str(watermark.get("source_run_id") or "") == snapshot.run_id
            and str(watermark.get("rules_version") or "") == self.profile.rules_version
            and str(watermark.get("prompt_version") or "") == self.profile.feature_prompt_version
            and state is not None and state.get("status") == "done"
            and _scope_window_current(scope, state.get("scope") or {})
        ):
            return {"status": "done", "queued": False, "watermark": watermark}
        job = self.store.enqueue_job(
            kind="incremental" if watermark else "build",
            scope=scope, snapshot=snapshot, requested_by=requested_by,
        )
        return {"status": job.get("status"), "job_id": job.get("job_id"), "queued": True}

    def ensure_initial_analysis(self) -> dict[str, Any] | None:
        if not self.profile.auto_build:
            return None
        if self.store.latest_watermark() is not None:
            return None
        scope = self.scope_from_filters({"preset": self.profile.initial_preset})
        result = self.ensure_analysis(scope, requested_by="startup")
        if result.get("queued"):
            LOGGER.info("已排队画像初始分析：%s", scope.scope_key)
        return result

    def run_job(self, job: dict[str, Any]) -> dict[str, Any]:
        scope = AnalysisScope.from_dict(job.get("scope") or {})
        result = self.analyze_scope(scope, job_id=str(job["job_id"]), requested_by=job.get("requested_by", "job"))
        self.store.finish_job(str(job["job_id"]), progress={
            "stage": "done", "summary": result,
        })
        return result

    # ------------------------------------------------------------------ 总览
    def overview(self, scope: AnalysisScope, *, auto: bool = True) -> dict[str, Any]:
        ensure = None
        if auto:
            ensure = self.ensure_analysis(scope)
        state = self.store.scope_state(scope.scope_key)
        watermark = self.store.watermark(scope.scope_key)
        rows = self.store.scope_rows(scope.scope_key)
        version_ids = [str(row["version_id"]) for row in rows if row.get("version_id")]
        steps = self.store.steps_for_versions(version_ids)
        previews = self.store.evidence_for_versions(version_ids, limit=3)
        for row in rows:
            row["steps"] = steps.get(str(row["version_id"]), [])
            row["evidence_preview"] = previews.get(str(row["version_id"]), [])
            row["generated_at"] = row.get("generated_at")
        buckets = _bucket_rows(rows)
        memories = self.store.list_memories(at_iso=scope.end or utc_now())
        snapshot = None
        source_error = None
        try:
            snapshot = self.source.snapshot()
        except SourceUnavailable as exc:
            source_error = str(exc)
        notices = self._notices(scope, state, watermark, snapshot, buckets)
        jobs = self.store.jobs(limit=5)
        job_id = (state or {}).get("last_job_id") or (ensure or {}).get("job_id")
        current_job = self.store.job(str(job_id)) if job_id else None
        return {
            "scope": scope.public(),
            "analysis": {
                "status": state["status"] if state else (ensure or {}).get("status", "unanalyzed"),
                "job_id": job_id,
                "updated_at": (state or {}).get("updated_at"),
                "progress": (
                    (current_job or {}).get("progress")
                    or (state or {}).get("watermark", {}).get("coverage", {})
                ),
                "job": current_job,
                "queue": self.store.queue_summary(),
            },
            "watermark": watermark,
            "source": snapshot.public() if snapshot else {"ok": False, "error": source_error},
            "source_error": source_error,
            "counts": {key: len(value) for key, value in buckets.items()},
            "supported": buckets["supported"],
            "candidates": buckets["candidates"],
            "needs_review": buckets["needs_review"],
            "needs_update": buckets["needs_update"],
            "removed": buckets["removed"],
            "negated": buckets["negated"],
            "memories": memories,
            "notices": notices,
            "jobs": jobs,
            "stats": self.store.stats(),
            "model_identity": self.vlm.model_identity() if self.vlm else {},
            "profile": self.profile.public_dict(),
        }

    def _notices(self, scope: AnalysisScope, state: dict[str, Any] | None,
                 watermark: dict[str, Any] | None, snapshot: SourceSnapshot | None,
                 buckets: dict[str, list[dict[str, Any]]]) -> list[str]:
        notices: list[str] = []
        if snapshot is not None:
            if scope.preset in {"24h", "30m", "today"} and not (
                snapshot.data_end and scope.contains(snapshot.data_end)
            ):
                notices.append(
                    f"当前范围（{scope.label}）没有覆盖源数据时段 "
                    f"{snapshot.data_start or '—'} ~ {snapshot.data_end or '—'}；"
                    "可切换“全部”或自定义历史范围查看已有记录。空范围不代表用户没有兴趣。"
                )
            if snapshot.run_id != snapshot.active_run_id:
                notices.append(
                    f"画像绑定固定源版本 {snapshot.run_id}（state_version {snapshot.state_version}，"
                    f"stable_seq {snapshot.stable_seq}）；活动版本 {snapshot.active_run_id} "
                    "尚未完成，不能把新版本的空区间当成当前结论。"
                )
            if snapshot.unprocessed_frames > 0:
                notices.append(
                    f"源库已导入 {snapshot.max_seq} 帧，聚合到 seq {snapshot.stable_seq}；"
                    f"{snapshot.unprocessed_frames} 帧尚未进入事实。"
                )
        if state is None:
            notices.append("该范围尚未完成画像分析；后台任务已排队，页面会自动刷新进度。")
        elif state.get("status") == "error":
            water = state.get("watermark") or {}
            notices.append("该范围画像分析失败；旧结论不会被标成最新，请查看任务错误。")
        if buckets["needs_update"]:
            notices.append(
                f"{len(buckets['needs_update'])} 条结论待更新；源证据失效或本次重算未再生成，"
                "暂不作为最新结论使用。"
            )
        if buckets["needs_review"]:
            notices.append(f"{len(buckets['needs_review'])} 条结论待复核（直接反证/核验矛盾/用户已移除）。")
        if not buckets["supported"] and not buckets["candidates"] and state and state.get("status") == "done":
            notices.append("该范围没有形成正式画像条目；这不等于用户没有兴趣，可能只是记录不足或未达门槛。")
        return notices

    # ------------------------------------------------------------------ 详情/修正
    def assertion_detail(self, version_id: str) -> dict[str, Any] | None:
        detail = self.store.version(version_id)
        if detail is None:
            return None
        try:
            data = self.source.load_current()
        except Exception:  # noqa: BLE001
            data = None
        events = {str(row["event_id"]): row for row in (data.event_rows if data else [])}
        facts = {}
        if data:
            for event_id, items in data.facts_by_event.items():
                for item in items:
                    facts[str(item["fact_id"])] = item
        for link in detail.get("evidence") or []:
            link["thumb_url"] = (
                f"/api/profile/evidence/{link['sha256']}/thumbnail?w=320"
                if link.get("sha256") else ""
            )
            link["image_url"] = (
                f"/api/profile/evidence/{link['sha256']}/image"
                if link.get("sha256") else ""
            )
            event = events.get(str(link.get("event_id"))) or {}
            fact = facts.get(str(link.get("fact_id"))) or {}
            payload = fact.get("fact") or {}
            link["event_summary"] = str(event.get("summary") or "")[:500]
            link["fact_text"] = (
                f"{payload.get('subject') or ''}{payload.get('action') or ''}"
                f"{payload.get('object') or ''}"
                f"{('，结果：' + str(payload.get('result'))) if payload.get('result') else ''}"
            ).strip()
            if data and link.get("frame_id"):
                frame = data.frames.get(str(link["frame_id"])) or {}
                link["frame_capture_time"] = frame.get("capture_time")
                text = data.evidence_text.get(str(link["frame_id"])) or {}
                link["frame_caption"] = (text.get("description") or text.get("ocr") or "")[:400]
        detail["scope_label"] = (detail.get("scope") or {}).get("label") or ""
        detail["evidence_count"] = len([
            item for item in detail.get("evidence") or [] if item.get("role") == "support"
        ])
        return detail

    def current_detail(self, assertion_id: str, scope_key: str) -> dict[str, Any] | None:
        version_id = self.store.current_version_id(assertion_id, scope_key)
        if not version_id:
            latest = self.store.latest_version(assertion_id)
            version_id = str(latest["version_id"]) if latest else ""
        return self.assertion_detail(version_id) if version_id else None

    def apply_override(self, assertion_id: str, action: str, *,
                       scope_key: str, new_text: str = "", note: str = "") -> dict[str, Any]:
        result = self.store.add_override(
            assertion_id, action, scope_key=scope_key, new_text=new_text, note=note,
        )
        detail = self.current_detail(assertion_id, scope_key)
        return {"result": result, "detail": detail}

    # ------------------------------------------------------------------ 记忆
    def add_memory(self, statement: str, *, effective_from: str | None = None,
                   effective_to: str | None = None, conversation_id: str | None = None,
                   message_id: str | None = None) -> dict[str, Any]:
        return self.store.add_memory(
            statement, effective_from=effective_from, effective_to=effective_to,
            conversation_id=conversation_id, message_id=message_id,
        )

    def list_memories(self, *, at_iso: str | None = None) -> list[dict[str, Any]]:
        return self.store.list_memories(at_iso=at_iso)

    def revoke_memory(self, memory_id: str, *, note: str = "") -> dict[str, Any]:
        return self.store.revoke_memory(memory_id, note=note)

    # ------------------------------------------------------------------ 问答上下文
    def answer_context(self, question: str, scope: AnalysisScope, result: Any = None) -> dict[str, Any]:
        state = self.store.scope_state(scope.scope_key)
        rows = self.store.scope_rows(scope.scope_key) if state else []
        q = str(question or "").strip()
        tokens = set(_tokens(q))
        hints = _question_hints(q)
        scored: list[tuple[float, dict[str, Any]]] = []
        corrections = [
            row for row in rows
            if row.get("user_state") == "negated"
            or row.get("scope_status") == "removed"
            or row.get("assertion_status") == "removed"
        ]
        correction_tokens = set()
        for row in corrections:
            correction_tokens.update(
                token for token in _tokens(str(row.get("canonical_name") or ""))
                if len(token) >= 2
            )
        correction_tokens = set()
        corrections = [
            row for row in rows
            if row.get("user_state") == "negated"
            or row.get("scope_status") == "removed"
            or row.get("assertion_status") == "removed"
        ]
        for row in corrections:
            correction_tokens.update(
                token for token in _tokens(str(row.get("canonical_name") or ""))
                if len(token) >= 2
            )
        correction_match = any(
            token in q for token in correction_tokens if len(token) >= 2
        )
        if correction_match:
            # 问题明显在问被否定/移除的条目时，只保留修正条目，避免其他
            # 同主题 pattern/候选把结论从旁路复活。
            rows = [row for row in rows if row in corrections]
        for row in rows:
            if row.get("validity") == "stale":
                continue
            removed = row.get("scope_status") == "removed" or row.get("assertion_status") == "removed"
            negated = row.get("user_state") == "negated"
            if corrections and not (removed or negated):
                row_tokens = {
                    token for token in _tokens(str(row.get("canonical_name") or ""))
                    if len(token) >= 2
                }
                # 用户否定/移除某主题后，同主题的 pattern/泛化条目不再拿来
                # 支撑“关注/有支持”，避免纠正后仍从旁路复活。
                if correction_tokens & row_tokens:
                    continue
            haystack = " ".join([
                str(row.get("canonical_name") or ""),
                str(row.get("text") or ""),
                " ".join(str(a) for a in (row.get("aliases") or [])),
            ])
            score = 0.0
            for token in tokens:
                if len(token) >= 2 and token in haystack:
                    score += 1.5
            if row.get("canonical_name") and str(row["canonical_name"]) in q:
                score += 3.0
            if row["assertion_type"] in hints["types"]:
                score += 2.5
            if hints["profile"] and row["maturity"] == "supported":
                score += 0.8
            if hints["profile"] and not tokens:
                score += 0.5
            if row["assertion_type"] == "intent" and hints["intent"]:
                score += 1.5
            if row["assertion_type"] == "preference" and hints["preference"]:
                score += 1.5
            if row["assertion_type"] == "pattern" and hints["pattern"]:
                score += 1.5
            if row["assertion_type"] == "interest" and hints["interest"]:
                score += 1.2
            if row["maturity"] == "candidate":
                score -= 0.2
            # 用户否定/移除只在明显问到该条目时进入上下文；总览不主动罗列。
            if (removed or negated) and not (row.get("canonical_name") and str(row["canonical_name"]) in q):
                name_tokens = {t for t in _tokens(str(row.get("canonical_name") or "")) if len(t) >= 2}
                if not (name_tokens & tokens):
                    continue
            if score > 0 or removed or negated:
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], -int(item[1].get("support_count") or 0)))
        if hints["profile"] and not tokens:
            selected = [row for row in rows if row["maturity"] == "supported"][:6]
        else:
            selected = [row for _, row in scored[:6]]
        items = []
        for index, row in enumerate(selected, start=1):
            removed = row.get("scope_status") == "removed" or row.get("assertion_status") == "removed"
            negated = row.get("user_state") == "negated"
            item_text = row.get("text") or ""
            if negated:
                # 不把原正面结论放进问答上下文，避免模型把它当成当前结论复述。
                item_text = "用户已否定该结论，不作为当前结论，也不能再写成“关注/有支持”。"
            elif removed:
                item_text = (
                    "用户已移除该条目，不作为当前结论；新证据仅生成待复核候选，"
                    "不能再写成“关注/有支持”。"
                )
            items.append({
                "marker": f"P{index}",
                "type": row["assertion_type"],
                "name": row.get("canonical_name") or row.get("object_label"),
                "text": item_text,
                "maturity": "negated" if negated else ("removed" if removed else row.get("maturity")),
                "scope_status": row.get("scope_status"),
                "assertion_status": row.get("assertion_status"),
                "support_level": row.get("support_level"),
                "intent_stage": row.get("intent_stage"),
                "user_state": row.get("user_state"),
                "review_state": row.get("review_state"),
                "review_reason": row.get("review_reason"),
                "support_count": row.get("support_count"),
                "version_id": row.get("version_id"),
                "version_no": row.get("version_no"),
                "assertion_id": row.get("assertion_id"),
                "scope_key": row.get("scope_key"),
                "scope": row.get("scope"),
                "verified": bool((row.get("verification") or {}).get("verified")),
                "alternatives": row.get("alternatives") or [],
                "counter_evidence": row.get("counter_evidence") or [],
                "coverage": row.get("coverage") or {},
                "steps": self.store.steps_for_versions([str(row["version_id"])]).get(
                    str(row["version_id"]), []
                ),
                "evidence_preview": self.store.evidence_for_versions(
                    [str(row["version_id"])], limit=3
                ).get(str(row["version_id"]), []),
            })
        memories = []
        for memory in self.store.list_memories(at_iso=scope.end or utc_now())[:3]:
            if hints["profile"] or any(token in memory["statement_text"] for token in tokens):
                memories.append(memory)
        notes = []
        if state is None:
            notes.append("该范围画像尚未完成分析；本次只按事件检索回答，不能把未生成画像当成没有兴趣。")
        elif state.get("status") in {"queued", "running"}:
            notes.append("画像分析仍在进行；以下只使用已完成且当前有效的结论。")
        pending = [
            row for row in rows
            if row.get("review_state") in {"needs_review", "needs_update"}
            or row.get("scope_status") == "needs_update"
        ]
        if pending:
            notes.append(f"有 {len(pending)} 条画像结论待复核/待更新，不能当作最新确定结论。")
        transient = False
        if not items and result is not None and getattr(result, "cards", None) and hints["profile_or_type"]:
            transient = True
            notes.append(
                "问题涉及未预生成或未达门槛的概念；本次按检索到的原始事件临时推理，"
                "结果不写入正式画像，也不能升级为确定结论。"
            )
        return {
            "scope_key": scope.scope_key,
            "scope": scope.public(),
            "state": state.get("status") if state else "unanalyzed",
            "watermark": self.store.watermark(scope.scope_key),
            "items": items,
            "memories": memories,
            "notes": notes,
            "transient": transient,
        }

    def save_query_refs(self, *, request_id: str, message_id: str | None,
                       citations: list[dict[str, Any]], answer_version: str,
                       scope: AnalysisScope | None = None,
                       question: str = "") -> int:
        snapshot = {
            "question": question,
            "scope": scope.public() if scope else {},
            "watermark": self.store.watermark(scope.scope_key) if scope else None,
        }
        return self.store.add_query_refs(
            request_id=request_id, message_id=message_id,
            citations=citations, answer_version=answer_version, snapshot=snapshot,
        )

    # ------------------------------------------------------------------ 源变化
    def check_source_changes(self) -> dict[str, Any]:
        try:
            snapshot = self.source.snapshot()
        except SourceUnavailable as exc:
            return {"ok": False, "error": str(exc)}
        latest = self.store.latest_watermark()
        same_source = (
            latest is not None
            and str(latest.get("source_run_id")) == snapshot.run_id
            and int(latest.get("source_state_version") or -1) == snapshot.state_version
        )
        invalidated = 0
        affected_scopes: set[str] = set()
        versions = self.store.current_versions()
        if versions:
            checks = self._source_validity(versions)
            for version_id, reason in checks.items():
                if self.store.invalidate_version(version_id, reason):
                    invalidated += 1
                    version = next((v for v in versions if v["version_id"] == version_id), None)
                    if version:
                        affected_scopes.add(str(version["scope_key"]))
        if same_source and not invalidated:
            return {"ok": True, "changed": False, "invalidated": 0, "snapshot": snapshot.public()}
        # 受影响范围先排队增量；无失效但源追加时也只重算水位落后的范围。
        queued = []
        for state in self.store.scope_states():
            scope_key = str(state["scope_key"])
            watermark = state.get("watermark") or {}
            if not watermark:
                continue
            stale = (
                str(watermark.get("source_run_id")) != snapshot.run_id
                or int(watermark.get("source_state_version") or -1) != snapshot.state_version
            )
            if scope_key in affected_scopes or invalidated == 0 and stale:
                scope = AnalysisScope.from_dict(state.get("scope") or {})
                job = self.store.enqueue_job(
                    kind="incremental", scope=scope, snapshot=snapshot,
                    requested_by="source_watcher",
                )
                queued.append({"scope_key": scope_key, "job_id": job.get("job_id")})
        return {
            "ok": True, "changed": True, "invalidated": invalidated,
            "queued": queued, "snapshot": snapshot.public(),
        }

    def _source_validity(self, versions: list[dict[str, Any]]) -> dict[str, str]:
        """按 run/fact/frame 内容身份核对当前版本证据；返回失效原因。"""
        fact_keys: set[tuple[str, str, str]] = set()
        frame_keys: set[tuple[str, str, str]] = set()
        for version in versions:
            for link in self.store.evidence_links(str(version["version_id"])):
                if link.get("role") != "support":
                    continue
                if link.get("evidence_type") == "fact" and link.get("fact_id"):
                    fact_keys.add((str(link["run_id"]), str(link["fact_id"]),
                                   str(link.get("content_hash") or "")))
                elif link.get("evidence_type") == "frame" and link.get("frame_id"):
                    frame_keys.add((str(link["run_id"]), str(link["frame_id"]),
                                    str(link.get("sha256") or "")))
        fact_status: dict[tuple[str, str], tuple[str, str]] = {}
        frame_status: dict[tuple[str, str], str] = {}
        if fact_keys or frame_keys:
            uri = f"file:{self.config.source_db}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=10)
            try:
                conn.execute("PRAGMA query_only=1")
                for run_id in sorted({key[0] for key in fact_keys}):
                    for row in conn.execute(
                        "SELECT fact_id,status,fact_json FROM facts WHERE run_id=?", (run_id,)
                    ):
                        fact_status[(run_id, str(row[0]))] = (
                            str(row[1]), hashlib.sha256(
                                json.dumps(json.loads(row[2]), ensure_ascii=False,
                                           sort_keys=True).encode("utf-8")
                            ).hexdigest(),
                        )
                for run_id in sorted({key[0] for key in frame_keys}):
                    for row in conn.execute(
                        "SELECT frame_id,sha256 FROM run_frames WHERE run_id=?", (run_id,)
                    ):
                        frame_status[(run_id, str(row[0]))] = str(row[1])
            finally:
                conn.close()
        reasons: dict[str, str] = {}
        for version in versions:
            for link in self.store.evidence_links(str(version["version_id"])):
                if link.get("role") != "support":
                    continue
                if link.get("evidence_type") == "fact" and link.get("fact_id"):
                    status = fact_status.get((str(link["run_id"]), str(link["fact_id"])))
                    if status is None:
                        reasons[str(version["version_id"])] = "支持事实在源版本中不存在"
                        break
                    if status[0] != "active":
                        reasons[str(version["version_id"])] = "支持事实已被纠正/失效"
                        break
                    if link.get("content_hash") and status[1] != link["content_hash"]:
                        reasons[str(version["version_id"])] = "支持事实内容已变化"
                        break
                if link.get("evidence_type") == "frame" and link.get("frame_id"):
                    sha = frame_status.get((str(link["run_id"]), str(link["frame_id"])))
                    if sha is None:
                        reasons[str(version["version_id"])] = "支持截图在源版本中不存在"
                        break
                    if sha != link.get("sha256"):
                        reasons[str(version["version_id"])] = "支持截图哈希已变化"
                        break
        return reasons

    def stats(self) -> dict[str, Any]:
        return {
            "store": self.store.stats(),
            "queue": self.store.queue_summary(),
            "verification": self.store.verification_stats(),
            "model_identity": self.vlm.model_identity() if self.vlm else {},
            "profile": self.profile.public_dict(),
        }

    def merge_concepts(self, from_id: str, into_id: str, *, basis: str) -> dict[str, Any]:
        return self.store.merge_concepts(from_id, into_id, basis=basis, source="user")

    def split_concept(self, concept_id: str, *, alias: str, new_name: str,
                      basis: str = "") -> dict[str, Any]:
        return self.store.split_concept(concept_id, alias=alias, new_name=new_name, basis=basis)


def _bucket_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "supported": [], "candidates": [], "needs_review": [],
        "needs_update": [], "removed": [], "negated": [],
    }
    for row in rows:
        if row.get("user_state") == "negated" and row.get("scope_status") != "removed":
            buckets["negated"].append(row)
            continue
        if row.get("review_state") == "needs_review" and row.get("scope_status") != "removed":
            buckets["needs_review"].append(row)
            continue
        if row.get("scope_status") == "removed":
            if row.get("review_state") == "needs_review":
                buckets["needs_review"].append(row)
            else:
                buckets["removed"].append(row)
            continue
        if (
            row.get("scope_status") == "needs_update"
            or row.get("validity") == "stale"
        ):
            buckets["needs_update"].append(row)
            continue
        if row.get("assertion_status") not in {"active", "needs_update"}:
            buckets["needs_update"].append(row)
            continue
        if row.get("maturity") == "supported":
            buckets["supported"].append(row)
        else:
            buckets["candidates"].append(row)
    return buckets


def _scope_window_current(scope: AnalysisScope, stored: dict[str, Any]) -> bool:
    """相对范围允许 5 分钟抖动；超出则重新分析，避免把旧窗口当当前范围。"""
    if scope.preset == "custom":
        return (
            str(stored.get("start") or "") == str(scope.start or "")
            and str(stored.get("end") or "") == str(scope.end or "")
        )
    try:
        stored_end = datetime.fromisoformat(str(stored.get("end") or "")).timestamp()
    except ValueError:
        return False
    if scope.end_ts is None:
        return True
    return abs(float(stored_end) - float(scope.end_ts)) <= 300


def _tokens(text: str) -> list[str]:
    try:
        from retrieval.tokenize import tokenize_query
        return [term for term in tokenize_query(text) if len(term) >= 2]
    except Exception:  # noqa: BLE001
        return []


def _question_hints(question: str) -> dict[str, Any]:
    q = str(question or "")
    types = set()
    if any(word in q for word in ("意图", "目标", "想做什么", "打算", "正在做", "在忙", "计划")):
        types.add("intent")
    if any(word in q for word in ("兴趣", "关注", "喜欢", "爱看", "常看", "主题", "内容")):
        types.add("interest")
    if any(word in q for word in ("偏好", "选择", "看重", "比较", "消费", "购买意向", "选什么")):
        types.add("preference")
    if any(word in q for word in ("习惯", "重复", "经常", "规律", "模式", "多久一次")):
        types.add("pattern")
    profile = any(word in q for word in ("画像", "我是", "我这个人", "了解我", "我的", "用户画像"))
    return {
        "types": types,
        "intent": "intent" in types,
        "interest": "interest" in types,
        "preference": "preference" in types,
        "pattern": "pattern" in types,
        "profile": profile,
        "profile_or_type": bool(profile or types),
    }


__all__ = ["ProfileService"]
