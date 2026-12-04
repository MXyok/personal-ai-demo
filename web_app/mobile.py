"""Read-only mobile projections. Uses the configured source snapshot; no model calls."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import HTTPException, Query, Response

from proactive.context_assembler import source_matches
from retrieval.source import SourceUnavailable


def register_mobile_routes(app: Any, ctx: Any) -> None:
    def frame_public(frame: dict[str, Any]) -> dict[str, Any]:
        sha = str(frame.get("sha256") or "")
        return {
            "frame_id": frame.get("frame_id"), "sha256": sha,
            "capture_time": frame.get("capture_time"),
            "thumbnail": f"/api/profile/evidence/{sha}/thumbnail",
            "image": f"/api/profile/evidence/{sha}/image",
        }

    def fact_text(item: dict[str, Any]) -> str:
        fact = item.get("fact") or {}
        for key in ("text", "description", "statement", "content", "summary"):
            if isinstance(fact.get(key), str) and fact[key]:
                return fact[key]
        return " · ".join(str(fact.get(key)) for key in ("subject", "action", "object", "result") if fact.get(key))

    @app.get("/api/mobile/profile")
    def mobile_profile(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        layered = getattr(ctx, "layered", None)
        if layered is None:
            return {"enabled": False, "long": {}, "short": {}}
        try:
            view = layered.context()
            snapshot = ctx.source.snapshot()
        except SourceUnavailable as exc:
            raise HTTPException(503, detail="当前设备事件不可用") from exc
        if view and not source_matches(view, snapshot.device_id, snapshot.run_id):
            raise HTTPException(409, detail="来源版本已变化，请刷新")
        long, short = view.get("long") or {}, view.get("short") or {}
        intent = short.get("dominant_short_term_intent") or {}
        return {
            "enabled": True, "device_id": snapshot.device_id, "run_id": snapshot.run_id,
            "snapshot_id": snapshot.snapshot_id, "data_end": snapshot.data_end,
            "long": {key: long.get(key) for key in ("version", "text", "assertions", "created_at")},
            "short": {"session_id": short.get("session_id"), "as_of": short.get("as_of"),
                      "summary": intent.get("summary"), "confidence": intent.get("confidence")},
        }

    @app.get("/api/mobile/events")
    def mobile_events(cursor: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=60),
                      preset: str = "all", q: str = Query("", max_length=200),
                      run_id: str = "", snapshot_id: str = "") -> dict[str, Any]:
        data = ctx.source.load_current()
        if run_id and run_id != data.snapshot.run_id:
            raise HTTPException(409, detail="来源版本已变化，请刷新")
        if snapshot_id and snapshot_id != data.snapshot.snapshot_id:
            raise HTTPException(409, detail="来源水位已变化，请刷新")
        now = datetime.now(ZoneInfo(ctx.config.timezone))
        cutoff = None
        if preset == "24h":
            cutoff = now - timedelta(hours=24)
        elif preset == "today":
            cutoff = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif preset not in {"all", "yesterday"}:
            raise HTTPException(422, detail="无效时间范围")
        items = []
        hourly = [0] * 24
        for event in data.event_rows:
            event_id = str(event["event_id"])
            members = [data.frames[fid] for fid in data.event_members.get(event_id, []) if fid in data.frames]
            scoped = []
            for frame in members:
                try:
                    observed = datetime.fromisoformat(str(frame.get("capture_utc") or frame["capture_time"]).replace("Z", "+00:00")).astimezone(now.tzinfo)
                except (ValueError, KeyError):
                    continue
                if cutoff and not (cutoff <= observed <= now):
                    continue
                if preset == "yesterday" and observed.date() != (now - timedelta(days=1)).date():
                    continue
                scoped.append(frame)
            if not scoped:
                continue
            scoped_ids = {str(frame["frame_id"]) for frame in scoped}
            facts = [fact for fact in data.facts_by_event.get(event_id, [])
                     if fact.get("observed_frame_id") in scoped_ids
                     or any(fid in scoped_ids for fid in data.fact_frame_ids.get(fact["fact_id"], []))]
            texts = [fact_text(fact) for fact in facts]
            summary_search = str(event.get("summary") or "") if len(scoped) == len(members) else ""
            if q and q.casefold() not in (summary_search + " ".join(texts)).casefold():
                continue
            first = scoped[0]
            hour = datetime.fromisoformat(str(first.get("capture_utc") or first["capture_time"]).replace("Z", "+00:00")).astimezone(now.tzinfo).hour
            hourly[hour] += 1
            items.append({
                "event_id": event_id, "run_id": data.snapshot.run_id,
                "summary": event.get("summary") or "事件摘要生成中",
                "status": event.get("status"), "first_seen": first.get("capture_time"),
                "last_seen": scoped[-1].get("capture_time"),
                "frame_count": len(scoped), "fact_count": len(facts),
                "facts": [text for text in texts if text],
                "thumbnail": frame_public(first)["thumbnail"],
            })
        items.reverse()
        page = items[cursor:cursor + limit]
        return {"source": data.snapshot.public(), "total": len(items), "cursor": cursor,
                "next_cursor": cursor + len(page) if cursor + len(page) < len(items) else -1,
                "hourly": hourly, "events": page, "preset": preset}

    @app.get("/api/mobile/events/{run_id}/{event_id}")
    def mobile_event(run_id: str, event_id: str) -> dict[str, Any]:
        data = ctx.source.load_event_detail(run_id, event_id)
        if data is None:
            raise HTTPException(404, detail="事件不存在")
        frames = [frame_public(frame) for frame in data["frames"] if frame.get("assignment_status") == "confirmed"]
        return {"event_id": event_id, "run_id": run_id,
                "summary": data["event"].get("summary", ""),
                "facts": [fact_text(fact) for fact in data["facts"] if fact.get("status") == "active"],
                "frames": frames, "continues_chain": data["continues_chain"]}
