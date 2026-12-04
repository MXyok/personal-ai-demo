"""Server-managed event source selection and live import controls."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import yaml
from fastapi import HTTPException, Request
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.responses import JSONResponse

from memory_core.formal_watch import FormalMicroBatch
from memory_core.live_ingest import atomic_write
from retrieval.config import RetrievalConfig
from src.config import Settings
from web_app.live import same_origin


class SelectSource(BaseModel):
    source_id: str


class SetImport(BaseModel):
    enabled: bool


def stream_info(db: Path, preferred: str | None = None) -> dict | None:
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT s.stream_id,s.device_id,s.status,r.status AS run_status "
                "FROM streams s JOIN runs r ON r.run_id=s.active_run_id ORDER BY s.stream_id"
            ).fetchall()
    except sqlite3.Error:
        return None
    if preferred:
        return next((dict(row) for row in rows if preferred in (row["device_id"], row["stream_id"])), None)
    return dict(rows[0]) if len(rows) == 1 else None


class SourceControls:
    def __init__(self, base_path: Path):
        self.base_path = base_path
        self.base = RetrievalConfig.load(base_path)
        self.base_db = self.base.source_db.resolve()
        self.capture_root = (self.base.root / "data/live_capture").resolve()
        control_key = hashlib.sha256(str(base_path).encode()).hexdigest()[:16]
        self.directory = self.base.raw.path("layered.data_dir", "data/layered") / "web-controls" / control_key
        self.restart_pending = False
        self.lock = threading.Lock()
        self.state_file = self.directory / "selection.json"
        self.state = json.loads(self.state_file.read_text(encoding="utf-8")) if self.state_file.is_file() else {}

    def sources(self) -> dict:
        options = {}
        candidates = [self.base_db, self.capture_root / "events.sqlite3"]
        for pattern in ("phone-*/events.sqlite3", "replay-*/events.sqlite3"):
            candidates.extend(sorted(self.capture_root.glob(pattern)))
        for candidate in candidates:
            db = candidate.resolve()
            if (db != self.base_db and not db.is_relative_to(self.capture_root)) or not db.is_file():
                continue
            info = stream_info(db, self.base.default_device_id if db == self.base_db else None)
            if info is None:
                continue
            ident = hashlib.sha256(str(db).encode()).hexdigest()[:16]
            options[ident] = {
                "id": ident, "label": db.parent.name, "device_id": info["device_id"],
                "stream_id": info["stream_id"], "db": db,
                "writable": (info["status"] == "active" and info["run_status"] == "active"
                             and not (db == self.base_db and (self.base.source_run_id or self.base.is_acceptance_fixture))),
            }
        return options

    def selected(self, options=None):
        options = self.sources() if options is None else options
        return options.get(self.state.get("source")) or next(
            (item for item in options.values() if item["db"] == self.base_db), None
        )

    def _save(self, state):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_write(self.state_file, json.dumps(state).encode())
        self.state = state

    def effective_config(self) -> Path:
        selected = self.selected()
        if selected is None or selected["db"] == self.base_db:
            return self.base_path
        db = selected["db"]
        folder = db.parent
        settings = self.base.raw.as_dict()
        settings["retrieval"].update(
            source_db=str(db), source_run_id=None, source_label=selected["label"], is_acceptance_fixture=False,
            default_device_id=selected["device_id"], state_db=str(folder / "retrieval.sqlite3"),
            thumbnails_dir=str(folder / "thumbnails"),
        )
        scope = self.directory / selected["id"]
        capture = settings["layered"]
        capture["formal_watch"].update(enabled=False, input_root=str(scope / "input"),
                                        manifest_dir=str(scope / "manifests"), stream_id=selected["stream_id"],
                                        device_id=selected["device_id"])
        capture["live_ingest"].update(enabled=False, incoming_dir=str(scope / "incoming"))
        settings.setdefault("episodic", {})["db"] = str(scope / "episodic.sqlite3")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.directory / "effective.yaml"
        atomic_write(path, yaml.safe_dump(settings, allow_unicode=True).encode())
        return path

    @staticmethod
    def batch(config: RetrievalConfig, current: dict) -> FormalMicroBatch:
        db = current["db"]
        settings = Settings(config.raw.as_dict(), root=config.root, source=config.raw.source)
        settings.set("events.store", str(db))
        for name in ("evidence", "derived", "export"):
            settings.set(f"events.{name}_root", str(db.parent / ("exports" if name == "export" else name)))
        settings.set("layered.formal_watch.stream_id", current["stream_id"])
        settings.set("layered.formal_watch.device_id", current["device_id"])
        return FormalMicroBatch(replace(config, raw=settings))

    def register(self, app, request_restart) -> None:
        ctx = app.state.ctx
        current = self.selected()

        if ctx.layered is not None:
            preference = self.state.get("imports", {}).get(current["id"]) if current else False
            enabled = bool(ctx.layered.microbatch) if preference is None else preference
            ctx.layered.microbatch = self.batch(ctx.config, current) if current and current["writable"] and enabled else None

        @app.get("/api/workbench/source")
        def source_status():
            sources = [{k: v for k, v in item.items() if k != "db"} for item in self.sources().values()]
            return JSONResponse({
                "sources": sources, "current": current["id"] if current else None,
                "enabled": bool(ctx.layered and ctx.layered.microbatch),
                "can_import": bool(current and current["writable"] and ctx.layered),
                "switching": self.restart_pending,
            }, headers={"Cache-Control": "no-store"})

        @app.put("/api/workbench/source")
        def select(body: SelectSource, request: Request):
            same_origin(request)
            with self.lock:
                if self.restart_pending:
                    raise HTTPException(409, "数据源正在切换")
                if body.source_id not in self.sources():
                    raise HTTPException(404, "数据源不可用")
                if current and body.source_id == current["id"]:
                    return {"switching": False}
                if ctx.phone.snapshot()["connected"]:
                    raise HTTPException(409, "请先断开手机，再切换数据源")
                with closing(sqlite3.connect(ctx.config.state_db.as_uri() + "?mode=ro", uri=True)) as conn:
                    if conn.execute("SELECT 1 FROM query_requests WHERE status IN ('queued','running') LIMIT 1").fetchone():
                        raise HTTPException(409, "请等待当前问答结束，再切换数据源")
                self._save({**self.state, "source": body.source_id})
                self.restart_pending = True
                return JSONResponse({"switching": True}, status_code=202,
                                    background=BackgroundTask(request_restart))

        @app.put("/api/workbench/live-import")
        def set_import(body: SetImport, request: Request):
            same_origin(request)
            with self.lock:
                if self.restart_pending:
                    raise HTTPException(409, "数据源正在切换")
                if ctx.layered is None or current is None:
                    raise HTTPException(409, "当前数据源不可用于实时入库")
                verified = self.sources().get(current["id"])
                if body.enabled and (verified is None or not verified["writable"]):
                    raise HTTPException(409, "当前数据源没有可追加的活动时间流")
                batch = ctx.layered.microbatch
                if body.enabled and batch is None:
                    batch = self.batch(ctx.config, verified)
                imports = dict(self.state.get("imports", {}))
                imports[current["id"]] = body.enabled
                self._save({**self.state, "imports": imports})
                ctx.layered.microbatch = batch if body.enabled else None
                ctx.layered.wake_event.set()
                return {"enabled": body.enabled}
