"""Managed side listeners and read-only service status for the main workbench."""

from __future__ import annotations

import logging
import socket
import subprocess
import sys
import threading
from ipaddress import ip_address
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictInt

from episodic_memory.config import EpisodicConfig
from episodic_memory.storage import sync_counts
from retrieval.source import SourceUnavailable

LOGGER = logging.getLogger(__name__)
PREVIEW = "/static/harmony_preview.html"
MOBILE_ROUTES = {
    "/api/mobile/events": "GET",
    "/api/mobile/events/{run_id}/{event_id}": "GET",
    "/api/mobile/status": "GET",
    "/api/mobile/profile": "GET",
    "/api/mobile/proactive/suggestions": "GET",
    "/api/mobile/proactive/suggestions/{decision_id}/feedback": "POST",
    "/api/profile/overview": "GET",
    "/api/profile/assertions/{version_id}": "GET",
    "/api/profile/evidence/{sha256}/thumbnail": "GET",
    "/api/profile/evidence/{sha256}/image": "GET",
}


class PortBody(BaseModel):
    port: StrictInt | None = Field(default=None, ge=1024, le=65535)


def _url(host: str, port: int) -> str:
    return f"http://{'[' + host + ']' if ':' in host else host}:{port}"


def _probe_host(host: str) -> str:
    return {"0.0.0.0": "127.0.0.1", "::": "::1", "localhost": "127.0.0.1"}.get(host, host)


def _addresses(host: str, port: int, request: Request) -> list[str]:
    if host not in {"0.0.0.0", "::"}:
        return [_url(host, port)]
    names = [request.url.hostname, socket.gethostname()]
    addresses = []
    for name in names:
        if not name:
            continue
        if name == request.url.hostname and name not in {"localhost", "127.0.0.1", "::1"}:
            # A reverse proxy may supply the externally reachable host name.
            addresses.append(_url(name, port))
        if name == socket.gethostname():
            try:
                family = socket.AF_INET6 if host == "::" else socket.AF_INET
                for entry in socket.getaddrinfo(name, None, family, socket.SOCK_STREAM):
                    address = entry[4][0]
                    if not ip_address(address).is_loopback:
                        addresses.append(_url(address, port))
            except OSError:
                pass
    return list(dict.fromkeys(addresses)) or [_url(_probe_host(host), port)]


def _listen(host: str, port: int) -> socket.socket:
    listener = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform != "win32":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(128)
        return listener
    except OSError as exc:
        listener.close()
        raise HTTPException(409, detail=f"无法绑定 {host}:{port}，请检查端口占用和监听配置") from exc


def _local_json(base: str, path: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=0.7, trust_env=False) as client:
            response = client.get(base + path)
            response.raise_for_status()
            value = response.json()
            return value if isinstance(value, dict) else None
    except (httpx.HTTPError, ValueError):
        return None


class MobileListener:
    def __init__(self, config: Any) -> None:
        raw = config.raw
        self.enabled = raw.get("mobile.enabled", True) is True if raw else True
        self.auto_start = raw.get("mobile.auto_start", False) is True if raw else False
        self.host = str(raw.get("mobile.host", "127.0.0.1")) if raw else "127.0.0.1"
        self.default_port = int(raw.get("mobile.standalone_port", 8769)) if raw else 8769
        self.port = self.default_port
        self.server: uvicorn.Server | None = None
        self.thread: threading.Thread | None = None
        self.app: FastAPI | None = None
        self.lock = threading.RLock()

    def status(self) -> dict[str, Any]:
        with self.lock:
            alive = bool(self.thread and self.thread.is_alive())
            running = bool(alive and self.server and self.server.started)
            return {
                "enabled": self.enabled, "running": running,
                "state": "running" if running else "starting" if alive else "stopped",
                "host": self.host, "port": self.port, "configured_port": self.default_port,
            }

    def start(self, port: int | None = None) -> dict[str, Any]:
        port = self.default_port if port is None else port
        if not 1024 <= port <= 65535:
            raise HTTPException(422, detail="端口必须在 1024 至 65535 之间")
        with self.lock:
            if not self.enabled or self.app is None:
                raise HTTPException(409, detail="移动端独立服务未启用")
            if self.thread and self.thread.is_alive():
                if port != self.port:
                    raise HTTPException(409, detail="请先停止当前独立端口")
                return self.status()
            listener = _listen(self.host, port)
            self.port = port
            self.server = server = uvicorn.Server(uvicorn.Config(
                self.app, host=self.host, port=port, access_log=False, timeout_graceful_shutdown=2,
            ))

            def serve() -> None:
                with listener:
                    server.run(sockets=[listener])

            self.thread = threading.Thread(target=serve, name="mobile-readonly", daemon=True)
            self.thread.start()
            # Readiness is reported separately so status requests remain immediate.
            return self.status()

    def stop(self) -> dict[str, Any]:
        # The worker never needs this lock. Hold it across the join so a new
        # start cannot reuse the port until the old listener has closed.
        with self.lock:
            if self.thread and self.thread.is_alive():
                self.server.should_exit = True
                self.thread.join(timeout=4)
            return self.status()


class EpisodicListener:
    def __init__(self, config: Any) -> None:
        self.config = EpisodicConfig.load(config.raw.source if config.raw else None)
        self.host = str(self.config.get("web.host", "127.0.0.1"))
        self.port = int(self.config.get("web.port", 8770))
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()

    @property
    def base(self) -> str:
        return _url(_probe_host(self.host), self.port)

    def owned(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> None:
        with self.lock:
            if self.owned():
                return
            health = _local_json(self.base, "/api/health")
            if health and (health.get("service") == "episodic_memory" or "warmup" in health):
                return
            with _listen(self.host, self.port):
                pass
            root = self.config.root
            args = [sys.executable, str(root / "em.py")]
            if self.config.settings.source:
                args += ["--config", str(self.config.settings.source)]
            args += ["web", "--host", self.host, "--port", str(self.port), "--no-warmup", "--sync-formal"]
            log_dir = root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with (log_dir / "episodic-managed.log").open("ab") as log:
                self.process = subprocess.Popen(
                    args, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                )

    def stop(self, *, explicit: bool = False) -> None:
        with self.lock:
            if not self.owned():
                if explicit:
                    health = _local_json(self.base, "/api/health")
                    if health and (health.get("service") == "episodic_memory" or "warmup" in health):
                        raise HTTPException(409, detail="外部启动的情景记忆服务须由原进程管理")
                return
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)

    def status(self, request: Request) -> dict[str, Any]:
        health = _local_json(self.base, "/api/health")
        health = health if health and (health.get("service") == "episodic_memory" or "warmup" in health) else None
        running = bool(health and health.get("ok"))
        stats = _local_json(self.base, "/api/stats") if running else None
        owned = self.owned()
        last_exit = self.process.poll() if self.process is not None and not owned else None
        return {
            "running": running, "managed": owned, "external": running and not owned,
            "state": "running" if running else "starting" if owned else "stopped",
            "last_exit": last_exit, "port": self.port, "host": self.host, "health": health,
            "url": _addresses(self.host, self.port, request)[0],
            "sync": sync_counts(self.config.db_path), "service_stats": stats,
        }


def _preview() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "harmony_preview.html",
                        media_type="text/html", headers={"Cache-Control": "no-store"})


def register_service_routes(app: FastAPI, ctx: Any, origin_check) -> None:
    mobile = ctx.mobile_listener = MobileListener(ctx.config)
    episodic = ctx.episodic_listener = EpisodicListener(ctx.config)

    @app.get("/api/mobile/status")
    def mobile_status(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            source = ctx.source.snapshot()
            snapshot = {key: getattr(source, key, None) for key in (
                "snapshot_id", "device_id", "run_id", "state_version", "captured_at",
                "data_end", "frame_count", "event_count", "stable_seq",
            )}
        except (SourceUnavailable, OSError):
            snapshot = None
        return {
            "main": {"running": True, "port": app.state.main_port},
            "standalone": mobile.status() | {"addresses": _addresses(mobile.host, mobile.port, request)},
            "light_touch": bool(ctx.config.raw and ctx.config.raw.get("hdc.light_touch") is True),
            "routes": [{"path": path, "method": method} for path, method in MOBILE_ROUTES.items()],
            "source": snapshot,
        }

    @app.post("/api/mobile/service/start")
    def mobile_start(request: Request, body: PortBody = PortBody()) -> dict[str, Any]:
        origin_check(request)
        return mobile.start(body.port)

    @app.post("/api/mobile/service/stop")
    def mobile_stop(request: Request) -> dict[str, Any]:
        origin_check(request)
        return mobile.stop()

    @app.get("/api/mobile/service/check")
    def mobile_check(request: Request) -> dict[str, Any]:
        current = mobile.status()
        if current["running"]:
            base = _url(_probe_host(mobile.host), current["port"])
        else:
            host, port = request.scope.get("server") or ("127.0.0.1", 80)
            base = _url(_probe_host(host), port or 80)
        results = []
        with httpx.Client(timeout=1.2, trust_env=False) as client:
            for path in ("/api/mobile/events?limit=1", "/api/mobile/profile", "/api/mobile/proactive/suggestions?limit=1"):
                try:
                    res = client.get(base + path)
                    results.append({"path": path.split("?")[0], "ok": res.is_success, "status": res.status_code})
                except httpx.HTTPError:
                    results.append({"path": path.split("?")[0], "ok": False, "status": None})
        return {"target": "standalone" if current["running"] else "main", "results": results}

    @app.get("/api/episodic/status")
    def episodic_status(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return episodic.status(request)

    @app.post("/api/episodic/service/start")
    def episodic_start(request: Request) -> dict[str, Any]:
        origin_check(request)
        episodic.start()
        return episodic.status(request)

    @app.post("/api/episodic/service/stop")
    def episodic_stop(request: Request) -> dict[str, Any]:
        origin_check(request)
        episodic.stop(explicit=True)
        return episodic.status(request)

    standalone = FastAPI(title="鸿蒙 / 移动端接入", docs_url=None, redoc_url=None, openapi_url=None)
    standalone.add_api_route("/", _preview, methods=["GET"], include_in_schema=False)
    standalone.add_api_route(PREVIEW, _preview, methods=["GET"], include_in_schema=False)

    @standalone.exception_handler(SourceUnavailable)
    async def source_unavailable(_request: Request, _exc: SourceUnavailable) -> JSONResponse:
        return JSONResponse({"message": "当前设备事件不可用"}, status_code=503)

    endpoints = {route.path: route.endpoint for route in app.routes if getattr(route, "methods", None)}
    overview = endpoints["/api/profile/overview"]

    def readonly_overview(preset: str | None = None, start: str | None = None, end: str | None = None,
                         devices: str | None = None) -> dict[str, Any]:
        return overview(preset=preset, start=start, end=end, devices=devices, auto=False)

    for path, method in MOBILE_ROUTES.items():
        endpoint = readonly_overview if path == "/api/profile/overview" else endpoints[path]
        standalone.add_api_route(path, endpoint, methods=[method])
    mobile.app = standalone
