"""Single-device read projection and explicit feedback for layered memory."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from proactive.context_assembler import source_matches
from proactive.service import DecisionError
from proactive.tool_runner import evidence_draft, structured_draft
from retrieval.media import MediaUnavailable, ensure_thumbnail, original_path
from retrieval.source import SourceUnavailable
from web_app.live import register_live_routes


LOGGER = logging.getLogger(__name__)


class SuggestionFeedback(BaseModel):
    action: Literal["accept", "reject", "ignore"]
    reason: Literal["", "no_need", "wrong_direction", "busy", "other"] = ""


class LupeOverrideBody(BaseModel):
    key: str = Field(min_length=1, max_length=120)
    label: str = Field(default="", max_length=120)
    action: Literal["confirm", "modify", "negate", "remove", "revoke"]
    text: str = Field(default="", max_length=300)
    aliases: list[str] = Field(default_factory=list, max_length=16)


class HdcPush(BaseModel):
    format: Literal["markdown", "ics"]
    confirmed: Literal[True]


class HdcToggle(BaseModel):
    enabled: bool


class AnswerCorrection(BaseModel):
    kind: Literal["lupe_preference", "lupe_routine"]
    key: str = Field(min_length=1, max_length=120)
    action: Literal["modify", "negate", "disable"]
    text: str = Field(default="", max_length=300)


def _same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, detail={"error_code": "origin_mismatch", "message": "操作必须来自当前页面"})


def register_layered_routes(app: Any, ctx: Any) -> None:
    register_live_routes(app, ctx, origin_check=_same_origin)

    def proactive_source(*, readonly: bool = False):
        if ctx.layered is None or not ctx.layered.proactive_enabled:
            raise HTTPException(404, detail={"error_code": "proactive_disabled", "message": "未启用主动建议"})
        try:
            snapshot = ctx.source.snapshot()
            read = getattr(ctx.layered, "proactive_readonly", None)
            service = read(snapshot) if readonly and read else ctx.layered.proactive
            current = ctx.source.snapshot()
        except SourceUnavailable as exc:
            raise HTTPException(503, detail={"error_code": "source_unavailable", "message": "当前设备事件不可用"}) from exc
        if service is None or (snapshot.device_id, snapshot.run_id) != (current.device_id, current.run_id):
            raise HTTPException(503, detail={"error_code": "source_changed", "message": "当前设备事件正在切换，请重试"})
        return service, snapshot

    def executor(snapshot):
        from proactive.hdc_executor import HdcExecutor

        path = ctx.layered._directory(snapshot) / "hdc_execution.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        return HdcExecutor(path, ctx.layered.hdc)

    def accept_draft(service: Any, suggestion: dict[str, Any], snapshot: Any) -> dict[str, Any]:
        scope = {"device_id": snapshot.device_id, "run_id": snapshot.run_id}
        anchors = service.accepted_evidence(suggestion["id"], **scope)
        events = []
        if anchors:
            try:
                events = ctx.layered.scoped_events(snapshot)
                current = ctx.source.snapshot()
                if (snapshot.device_id, snapshot.run_id, snapshot.snapshot_id) != (
                    current.device_id, current.run_id, current.snapshot_id
                ):
                    events = []
            except (SourceUnavailable, OSError, sqlite3.Error):
                events = []
        draft = evidence_draft(suggestion["draft"], anchors, events, **scope)
        if draft["evidence"]:
            service.mark_evidence_used(
                suggestion["id"], **scope,
                event_ids=list(dict.fromkeys(item["event_id"] for item in draft["evidence"])),
                frame_ids=list(dict.fromkeys(item["frame_id"] for item in draft["evidence"])),
            )
        settings = getattr(ctx.layered, "settings", None)
        if settings and settings.get("layered.use_model") is True:
            from zoneinfo import ZoneInfo
            from short_term.sessionizer import parse_time

            times = {}
            if draft["kind"] == "calendar":
                zone = ZoneInfo(ctx.config.timezone)
                by_event = {event["event_id"]: event for event in events}
                for index, citation in enumerate(draft["evidence"], 1):
                    event = by_event.get(citation["event_id"], {})
                    stamp = parse_time(event.get("end") or event.get("start"))
                    if stamp is not None and stamp.utcoffset() is not None:
                        times[index] = stamp.astimezone(zone)
            draft = structured_draft(draft, ctx.layered.model("proactive_draft"), evidence_times=times)
        return draft

    @app.get("/api/memory/layered")
    def layered_memory(response: Response, detail: bool = False,
                       anchor: Literal["realtime", "latest_event"] = "realtime") -> dict[str, Any]:
        if detail:
            return layered_detail(response, anchor)
        response.headers["Cache-Control"] = "no-store"
        if ctx.layered is None:
            return {"enabled": False}
        data = (ctx.layered.context(anchor=anchor) if anchor != "realtime" else ctx.layered.context())
        if data:
            try:
                snapshot = ctx.source.snapshot()
                if not source_matches(data, snapshot.device_id, snapshot.run_id):
                    data = {}
            except SourceUnavailable:
                data = {}
        short = data.get("short") or {}
        long = data.get("long") or {}
        dominant = short.get("dominant_short_term_intent") or {}
        return {
            "enabled": True,
            "proactive": ctx.layered.proactive_enabled,
            "short": {
                "session_id": short.get("session_id"),
                "anchor": anchor, "as_of": short.get("as_of"), "data_end": short.get("data_end"),
                "summary": dominant.get("summary"),
                "confidence": dominant.get("confidence"),
                "event_ids": dominant.get("event_ids") or [],
                "evidence_frame_ids": dominant.get("evidence_frame_ids") or [],
            },
            "long": {"text": str(long.get("text") or "")[:800], "version": long.get("version")},
        }

    @app.get("/api/proactive/suggestions")
    @app.get("/api/mobile/proactive/suggestions", include_in_schema=False)
    def suggestions(response: Response, limit: int = Query(10, ge=1, le=50)) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        service, snapshot = proactive_source(readonly=True)
        return {"suggestions": service.pending(limit, device_id=snapshot.device_id)}

    @app.post("/api/proactive/suggestions/{decision_id}/feedback")
    @app.post("/api/mobile/proactive/suggestions/{decision_id}/feedback", include_in_schema=False)
    def feedback(decision_id: str, body: SuggestionFeedback, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        _same_origin(request)
        service, snapshot = proactive_source()
        try:
            suggestion = service.feedback(
                decision_id, body.action, reason=body.reason,
                device_id=snapshot.device_id, run_id=snapshot.run_id,
            )
        except DecisionError as exc:
            code = str(exc)
            status, text = {
                "not_found": (404, "建议不存在"),
                "already_resolved": (409, "建议已处理"),
                "invalid_feedback": (400, "反馈与操作不匹配"),
            }[code]
            raise HTTPException(status, detail={"error_code": code, "message": text}) from exc
        if suggestion.get("draft"):
            enabled = getattr(ctx.layered, "hdc", None) is not None
            stored = executor(snapshot).draft(decision_id) if enabled else {}
            suggestion["draft"] = stored or accept_draft(service, suggestion, snapshot)
            if enabled and not stored and suggestion["draft"].get("evidence"):
                execution = executor(snapshot)
                execution.remember(decision_id, suggestion["draft"])
                suggestion["draft"] = execution.draft(decision_id)
            if suggestion["draft"].get("evidence") and getattr(ctx.layered, "wake_event", None):
                ctx.layered.wake_event.set()
        if body.action != "accept" and getattr(ctx.layered, "wake_event", None):
            ctx.layered.wake_event.set()
        return {"suggestion": suggestion}

    @app.post("/api/proactive/suggestions/{decision_id}/hdc")
    def hdc_push(decision_id: str, body: HdcPush, request: Request, response: Response) -> dict:
        _same_origin(request)
        _no_store(response)
        hdc_bridge()
        service, snapshot = proactive_source()
        scope = {"device_id": snapshot.device_id, "run_id": snapshot.run_id}
        anchors = service.accepted_evidence(decision_id, **scope)
        if not anchors:
            raise HTTPException(409, detail="请先接受具有可核实证据的草稿")
        execution = executor(snapshot)
        draft = execution.draft(decision_id)
        if not execution.content(draft, body.format):
            raise HTTPException(409, detail="没有对应格式的已核实草稿")
        latest = evidence_draft(draft, anchors, ctx.layered.scoped_events(snapshot), **scope)
        current = _snapshot()
        if (snapshot.snapshot_id != current.snapshot_id
                or latest["evidence"] != draft["evidence"] or latest["sections"] != draft["sections"]):
            raise HTTPException(409, detail="草稿证据已更新，请复核源记录")
        return execution.push(decision_id, draft, body.format)

    @app.post("/api/proactive/evaluate")
    def evaluate_proactive(request: Request, response: Response) -> dict[str, Any]:
        _same_origin(request)
        _no_store(response)
        proactive_source()
        outcome = ctx.layered.evaluate_proactive()
        return {"evaluation": dict(outcome, simulation=True)}

    @app.get("/api/proactive/metrics")
    def metrics() -> dict[str, Any]:
        service, snapshot = proactive_source()
        return service.metrics(device_id=snapshot.device_id)

    # ------------------------------------------------------------------ 新版工作台接口
    def _no_store(response: Response) -> None:
        response.headers["Cache-Control"] = "no-store"

    def _layered_or_404():
        if ctx.layered is None:
            raise HTTPException(404, detail={"error_code": "layered_disabled", "message": "未启用分层记忆"})
        return ctx.layered

    def _snapshot():
        try:
            return ctx.source.snapshot()
        except SourceUnavailable as exc:
            raise HTTPException(503, detail={"error_code": "source_unavailable", "message": "当前设备事件不可用"}) from exc

    def _session_view(item: dict[str, Any]) -> dict[str, Any]:
        dominant = item.get("dominant_short_term_intent") or {}
        return {
            "session_id": item.get("session_id"), "status": item.get("status"), "domain": item.get("domain"),
            "apps": item.get("apps") or [], "start": item.get("start"), "end": item.get("end"),
            "mode": item.get("mode"), "prompt_version": item.get("prompt_version"), "topic_tag": item.get("topic_tag"),
            "event_ids": (item.get("event_ids") or [])[:60],
            "entry_traces": (item.get("entry_traces") or [])[:20],
            "dominant": dominant or None,
            "combinations": (item.get("combinations") or [])[:8],
        }

    @app.get("/api/memory/layered/detail")
    def layered_detail(response: Response, anchor: Literal["realtime", "latest_event"] = "realtime") -> dict[str, Any]:
        _no_store(response)
        if ctx.layered is None:
            return {"enabled": False}
        data = (ctx.layered.context(anchor=anchor) if anchor != "realtime" else ctx.layered.context())
        snapshot = None
        try:
            snapshot = ctx.source.snapshot()
            if data and not source_matches(data, snapshot.device_id, snapshot.run_id):
                data = {}
        except SourceUnavailable:
            data = {}
        short = data.get("short") or {}
        long = data.get("long") or {}
        recent: list[dict[str, Any]] = []
        pinned = False
        if snapshot is not None:
            try:
                _, evolution = ctx.layered.stores(snapshot)
                recent = [_session_view(item) for item in short.get("recent") or []]
                if evolution.path.is_file():
                    with closing(evolution._connect(readonly=True)) as conn:
                        pinned = evolution._head(conn)[2]
            except (OSError, sqlite3.Error, ValueError):
                recent = []
        active_ids = {item.get("session_id") for item in short.get("sessions") or []}
        return {
            "enabled": True,
            "proactive": ctx.layered.proactive_enabled,
            "device_id": data.get("device_id") or (snapshot.device_id if snapshot else None),
            "short": {
                "as_of": short.get("as_of"), "anchor": anchor, "data_end": short.get("data_end"),
                "session_id": short.get("session_id"),
                "dominant": short.get("dominant_short_term_intent"),
                "sessions": [_session_view(item) for item in short.get("sessions") or []],
                "recent": [item for item in recent if item["session_id"] not in active_ids],
            },
            "long": {
                "version": long.get("version"), "text": long.get("text") or "",
                "assertions": long.get("assertions") or [], "operations": long.get("operations") or [],
                "reason": long.get("reason") or "", "input_count": long.get("input_count"),
                "created_at": long.get("created_at"), "utility": long.get("utility"), "pinned": pinned,
            },
        }

    @app.get("/api/memory/routines")
    def routines(response: Response):
        _no_store(response)
        return {"routines": _layered_or_404().routines(_snapshot()).list()}

    @app.post("/api/memory/routines/{routine_id}/{action}")
    def routine_override(routine_id: str, action: Literal["confirm", "disable", "revoke"], request: Request):
        _same_origin(request)
        try:
            _layered_or_404().routines(_snapshot()).override(routine_id, action)
        except KeyError as exc:
            raise HTTPException(404, detail="例程不存在") from exc
        return {"ok": True}

    @app.get("/api/memory/profile/history")
    def profile_history(response: Response, limit: int = Query(20, ge=1, le=50)) -> dict[str, Any]:
        _no_store(response)
        layered = _layered_or_404()
        snapshot = _snapshot()
        _, evolution = layered.stores(snapshot)
        head, pinned = None, False
        try:
            items = evolution.history(limit=limit)
            if evolution.path.is_file():
                with closing(evolution._connect(readonly=True)) as conn:
                    head, _, pinned = evolution._head(conn)
        except (OSError, sqlite3.Error) as exc:
            raise HTTPException(503, detail={"error_code": "profile_unavailable", "message": "画像演化库暂不可读"}) from exc
        versions = []
        for item in items:
            counts: dict[str, int] = {}
            for op in item.get("operations") or []:
                counts[op.get("op", "?")] = counts.get(op.get("op", "?"), 0) + 1
            versions.append({
                **{key: item.get(key) for key in ("version", "created_at", "reason", "input_count", "utility", "text")},
                "op_counts": counts,
                "operations": [op for op in item.get("operations") or [] if op.get("op") != "Ignore"][:40],
                "ignored": counts.get("Ignore", 0),
                "assertion_count": len([row for row in item.get("assertions") or [] if row.get("status") == "active"]),
            })
        return {"head": head, "pinned": pinned, "versions": versions}

    @app.post("/api/memory/profile/rollback/{version}")
    def profile_rollback(version: int, request: Request) -> dict[str, Any]:
        _same_origin(request)
        layered = _layered_or_404()
        snapshot = _snapshot()
        _, evolution = layered.stores(snapshot)
        try:
            state = evolution.rollback(version, manual=layered.manual(snapshot, datetime.now(timezone.utc)))
        except ValueError as exc:
            raise HTTPException(404, detail={"error_code": "version_not_found", "message": str(exc)}) from exc
        return {"version": state.get("version"), "pinned": True}

    @app.post("/api/memory/profile/resume")
    def profile_resume(request: Request) -> dict[str, Any]:
        _same_origin(request)
        layered = _layered_or_404()
        _, evolution = layered.stores(_snapshot())
        evolution.resume()
        return {"pinned": False}

    @app.post("/api/memory/profile/overrides")
    def lupe_override(body: LupeOverrideBody, request: Request) -> dict[str, Any]:
        _same_origin(request)
        layered = _layered_or_404()
        store = layered.overrides(_snapshot())
        try:
            if body.action == "revoke":
                return {"revoked": store.revoke(body.key)}
            return {"override": store.add(body.key, body.label, body.action, body.text, body.aliases)}
        except ValueError as exc:
            raise HTTPException(400, detail={"error_code": "invalid_override", "message": str(exc)}) from exc

    @app.get("/api/requests/{request_id}/layered-refs")
    def answer_layered_refs(request_id: str, response: Response) -> dict:
        _no_store(response)
        snapshot = _snapshot()
        return {"refs": [row for row in ctx.store.layered_query_refs(request_id)
                         if (row["device_id"], row["run_id"]) == (snapshot.device_id, snapshot.run_id)]}

    @app.post("/api/requests/{request_id}/layered-correction")
    def answer_layered_correction(request_id: str, body: AnswerCorrection, request: Request) -> dict:
        _same_origin(request)
        layered = _layered_or_404()
        snapshot = _snapshot()
        ref = next((row for row in ctx.store.layered_query_refs(request_id)
                    if (row["device_id"], row["run_id"], row["kind"], row["ref_key"])
                    == (snapshot.device_id, snapshot.run_id, body.kind, body.key)), None)
        if not ref:
            raise HTTPException(404, detail="当前来源中找不到本次回答引用的画像")
        if body.kind == "lupe_routine":
            if body.action not in {"disable", "negate"}:
                raise HTTPException(400, detail="例程支持停用或否定")
            try:
                layered.routines(snapshot).override(body.key, "disable")
            except KeyError as exc:
                raise HTTPException(404, detail="例程已不存在") from exc
            return {"ok": True}
        if body.action == "modify" and not body.text.strip():
            raise HTTPException(400, detail="请填写修改后的偏好")
        action = "remove" if body.action == "disable" else body.action
        return {"override": layered.overrides(snapshot).add(body.key, ref["label"], action, body.text)}

    @app.get("/api/memory/timeline")
    def timeline(
        response: Response, limit: int = Query(40, ge=1, le=200), offset: int = Query(0, ge=0),
        app_name: str = Query("", alias="app", max_length=60), q: str = Query("", max_length=80),
        owner: bool = False, persistent: bool = False,
    ) -> dict[str, Any]:
        _no_store(response)
        layered = _layered_or_404()
        snapshot = _snapshot()
        try:
            rows = layered.scoped_events(snapshot) or [
                item for item in layered.history()
                if item.get("run_id") == snapshot.run_id and item.get("device_id") == snapshot.device_id
            ]
        except (SourceUnavailable, OSError, sqlite3.Error) as exc:
            raise HTTPException(503, detail={"error_code": "timeline_unavailable", "message": "情景记忆暂不可读"}) from exc
        apps: dict[str, int] = {}
        for row in rows:
            if row.get("app"):
                apps[row["app"]] = apps.get(row["app"], 0) + 1
        keyword = q.strip().casefold()
        selected = []
        for row in reversed(rows):
            if app_name and app_name not in (row.get("apps") or [row.get("app")]):
                continue
            if owner and row.get("subject") != "机主":
                continue
            if persistent and not row.get("persistent_event_ids"):
                continue
            terms = [row.get("summary") or "", *(row.get("entities") or []), *(row.get("concepts") or [])]
            if keyword and keyword not in " ".join(terms).casefold():
                continue
            selected.append(row)
        page = selected[offset:offset + limit]
        return {
            "total": len(selected), "offset": offset, "limit": limit, "device_id": snapshot.device_id,
            "apps": sorted(apps.items(), key=lambda item: -item[1])[:30],
            "events": [{
                key: row.get(key) for key in (
                    "id", "event_id", "start", "end", "app", "apps", "subject", "action", "action_kind",
                    "status", "summary", "entry_trace", "intent_hint", "completion", "has_comparison",
                    "attribution_conflict", "disclaimer", "concepts",
                )
            } | {
                "entities": row.get("entities") or [],
                "frame_ids": list(dict.fromkeys([*(row.get("owner_frame_ids") or []),
                                                  *(row.get("frame_ids") or [])])),
                "frame_count": len(row.get("frame_ids") or []),
                "persistent": bool(row.get("persistent_event_ids")),
                "episode_count": len(row.get("episode_ids") or []),
            } for row in page],
        }

    def _frame_sha(frame_id: str) -> str:
        try:
            data = ctx.source.load_current()
        except SourceUnavailable as exc:
            raise HTTPException(503, detail={"error_code": "source_unavailable", "message": "当前设备事件不可用"}) from exc
        frame = data.frames.get(frame_id)
        if not frame or not frame.get("sha256"):
            raise HTTPException(404, detail={"error_code": "not_found", "message": "截图不存在"})
        return str(frame["sha256"])

    @app.get("/api/memory/frames/{frame_id}/thumbnail")
    def frame_thumbnail(frame_id: str, w: int = Query(320, ge=64, le=960)) -> FileResponse:
        try:
            path = ensure_thumbnail(ctx.config, ctx.source, _frame_sha(frame_id), w)
        except MediaUnavailable as exc:
            raise HTTPException(404, detail={"error_code": "evidence_unavailable", "message": str(exc)}) from exc
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/memory/frames/{frame_id}/image")
    def frame_image(frame_id: str) -> FileResponse:
        try:
            path = original_path(ctx.source, _frame_sha(frame_id))
        except MediaUnavailable as exc:
            raise HTTPException(404, detail={"error_code": "evidence_unavailable", "message": str(exc)}) from exc
        return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})

    def hdc_bridge():
        bridge = getattr(_layered_or_404(), "hdc", None)
        if bridge is None:
            raise HTTPException(404, detail="hdc 桥接未启用")
        return bridge

    @app.get("/api/hdc/status")
    def hdc_status(response: Response, refresh: bool = False) -> dict:
        _no_store(response)
        bridge = hdc_bridge()
        return bridge.probe() if refresh else bridge.status()

    @app.post("/api/hdc/toggle")
    def hdc_toggle(body: HdcToggle, request: Request) -> dict:
        _same_origin(request)
        bridge = hdc_bridge()
        bridge.enabled = body.enabled
        ctx._hdc_wake.set()
        return bridge.status()

    @app.post("/api/hdc/capture")
    def hdc_capture(request: Request, response: Response) -> dict:
        _same_origin(request)
        _no_store(response)
        hdc_bridge()
        return ctx.capture_hdc()

    @app.post("/api/hdc/mobile")
    def hdc_mobile(request: Request) -> dict:
        _same_origin(request)
        from memory_core.hdc_bridge import HdcError

        bridge = hdc_bridge()
        listener = ctx.mobile_listener
        if listener.host not in {"127.0.0.1", "localhost"}:
            raise HTTPException(409, detail="请先将移动只读服务配置为本地监听")
        try:
            target = bridge.target()
            current = listener.status()
            if not current["running"]:
                listener.start()
            port = listener.status()["port"]
            rule = f"tcp:{port}"
            forwards = bridge.command("fport", "ls", target=target)
            if not any(line.split()[-3:] == [rule, rule, "[Reverse]"]
                       and line.split()[0] == target for line in forwards.splitlines()):
                bridge.command("rport", rule, rule, target=target)
        except HdcError as exc:
            LOGGER.info("手机只读页反向转发失败：%s", exc)
            raise HTTPException(503, detail="手机转发不可用，请确认 hdc 连接") from exc
        LOGGER.info("已确认手机只读页反向转发：tcp:%d", port)
        return {"url": f"http://127.0.0.1:{port}/static/harmony_preview.html"}

    @app.get("/api/proactive/status")
    def proactive_status(response: Response) -> dict[str, Any]:
        _no_store(response)
        result: dict[str, Any] = {"enabled": bool(ctx.layered and ctx.layered.proactive_enabled)}
        if ctx.layered is None:
            return result
        settings = ctx.layered.settings
        result["configured"] = {
            "threshold": float(settings.get("proactive.threshold", 0.72)),
            "cooldown_seconds": int(settings.get("proactive.cooldown_seconds", 1200)),
        }
        device: dict[str, Any] = {}
        bridge = getattr(ctx.layered, "hdc", None)
        if bridge:
            device = bridge.device_state()
        if not device and settings.get("proactive.device_state"):
            device = ctx.layered._read_device_state()
        result["device_state"] = {key: device.get(key) for key in (
            "foreground_app", "dnd", "do_not_disturb", "screen_on", "charging", "network", "updated_at", "timestamp",
        ) if key in device}
        if not result["enabled"]:
            return result
        try:
            service, snapshot = proactive_source()
            result["metrics"] = service.metrics(device_id=snapshot.device_id)
            result["gate"] = service.settings()
            result["calibration"] = service.calibration(device_id=snapshot.device_id)
            result["device_id"] = snapshot.device_id
        except HTTPException:
            result["metrics"] = None
        return result

    @app.get("/api/eval/po4isr/auto")
    def po4isr_auto_status(response: Response) -> dict:
        _no_store(response)
        return _layered_or_404().po4isr_status(_snapshot())

    @app.post("/api/eval/po4isr/rollback")
    def po4isr_rollback(request: Request) -> dict:
        _same_origin(request)
        short, _ = _layered_or_404().stores(_snapshot())
        return short.rollback_prompts()

    @app.get("/api/system/evaluation")
    def system_evaluation(response: Response) -> dict[str, Any]:
        _no_store(response)
        from web_app.evaluation import readiness, recent_reports

        jobs = getattr(ctx, "evaluation_jobs", None)
        base = {"reports": recent_reports(ctx) if hasattr(ctx, "config") else [],
                "job": jobs.active() if jobs else None}
        if ctx.layered is None:
            return {"enabled": False, **base}
        settings = ctx.layered.settings
        result: dict[str, Any] = {**base, "enabled": True, "settings": {
            "use_model": settings.get("layered.use_model") is True,
            "sync_episodic": settings.get("layered.sync_episodic") is True,
            "profile_samples": int(settings.get("layered.profile_samples", 1) or 1),
            "poll_seconds": settings.get("layered.poll_seconds", 15),
            "proactive": ctx.layered.proactive_enabled,
            "model": str(settings.get("layered.model") or ctx.layered.config.vlm_model),
        }}
        try:
            snapshot = ctx.source.snapshot()
            short_store, evolution = ctx.layered.stores(snapshot)
            result["po4isr"] = short_store.evaluation_summary()
            if hasattr(ctx.layered, "po4isr_status"):
                result["po4isr_auto"] = ctx.layered.po4isr_status(snapshot)
            history = evolution.history(limit=12)
            result["lupe"] = {
                "versions": len(history),
                "latest_version": history[0]["version"] if history else None,
                "utility": [{"version": item["version"], "utility": item.get("utility")} for item in history],
            }
            result["ready"] = readiness(ctx, snapshot, short_store)
            result["lupe"]["latest"] = next((
                item["data"] for item in result["reports"]
                if isinstance(item["data"], dict) and item["data"].get("kind") == "lupe"
                and (item["data"].get("device_id"), item["data"].get("run_id")) == (snapshot.device_id, snapshot.run_id)
            ), None)
        except (SourceUnavailable, OSError, sqlite3.Error, ValueError):
            result["error"] = "评测数据暂不可读"
        return result
