"""测试辅助：本地假 HTTP 服务（模拟远程 OCR / VLM），避免单测依赖真实服务。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # 静默
        return

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(length) if length else b""

    def _dispatch(self) -> None:
        path = self.path.split("?")[0]
        body = self._read_body()
        server = self.server  # type: ignore[assignment]
        server.calls.append({"method": self.command, "path": path, "body": body,
                             "headers": dict(self.headers)})
        route = server.routes.get((self.command, path))
        if route is None:
            payload, status = {"detail": "not found"}, 404
        else:
            payload, status = route(body, self.headers)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch()


class FakeServer:
    """上下文管理器：启动一个本地 HTTP 服务，按 (method, path) 分发响应。"""

    def __init__(self, routes: dict[tuple[str, str], Callable[[bytes, dict], tuple[dict, int]]]):
        self.routes = routes
        self.calls: list[dict] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.routes = routes  # type: ignore[attr-defined]
        self._httpd.calls = self.calls  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "FakeServer":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def calls_to(self, path: str) -> list[dict]:
        return [call for call in self.calls if call["path"] == path]


def ocr_payload(text: str = "测试文字", width: int = 100, height: int = 200) -> dict:
    """构造与真实 PP-OCRv5 服务同构的返回体。"""
    lines = [line for line in text.splitlines() if line.strip()]
    return {
        "success": True,
        "filename": "image.jpg",
        "width": width,
        "height": height,
        "format": "jpeg",
        "elapsed_ms": 12.3,
        "model": {"name": "PP-OCRv5", "device": "gpu:0", "rec": "PP-OCRv5_server_rec"},
        "text": text,
        "line_count": len(lines),
        "lines": [
            {
                "text": line,
                "score": 0.95,
                "bbox": [10, 10 + index * 20, 90, 26 + index * 20],
                "poly": [[10, 10 + index * 20], [90, 10 + index * 20],
                         [90, 26 + index * 20], [10, 26 + index * 20]],
            }
            for index, line in enumerate(lines)
        ],
    }


def vlm_payload(content: str, *, done_reason: str = "stop", eval_count: int = 150,
                prompt_eval_count: int = 1200) -> dict:
    return {
        "model": "qwen3-vl-8b-local:latest",
        "created_at": "2026-11-09T23:00:00+08:00",
        "message": {"role": "assistant", "content": content},
        "done_reason": done_reason,
        "done": True,
        "total_duration": 20_000_000_000,
        "load_duration": 1_000_000,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration": 500_000_000,
        "eval_count": eval_count,
        "eval_duration": 18_000_000_000,
    }


def openai_vlm_payload(content: str, *, done_reason: str = "stop", eval_count: int = 150) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": done_reason}],
        "usage": {"prompt_tokens": 42, "completion_tokens": eval_count},
    }
