"""共享模型调度服务的客户端。

Web 问答和事件聚合都通过同一调度入口；本客户端只负责协议和流式读取，
不实现第二套优先级队列。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Iterator


def queue_summary(queue: dict[str, Any], recent: list[dict[str, Any]]) -> dict[str, Any]:
    counts = queue.get("status_counts") or {}
    pending = queue.get("pending_sample") or []
    running = []
    for task in queue.get("running") or []:
        elapsed = None
        if task.get("started_at"):
            try:
                started = datetime.fromisoformat(task["started_at"].replace("Z", "+00:00"))
                elapsed = round(max(0.0, (datetime.now(timezone.utc) - started).total_seconds()), 1)
            except (ValueError, TypeError):
                pass
        running.append({"kind": task.get("kind"), "priority": task.get("priority"), "elapsed_seconds": elapsed})
    terminal = [row for row in recent if row.get("status") in {"done", "error", "canceled", "interrupted"}]
    fields = ("kind", "priority", "status", "wait_ms", "run_ms", "finished_at")
    return {
        "ok": True, "running": running, "pending_total": counts.get("pending", 0),
        "interactive_pending": sum(row["priority"] >= 10 for row in pending),
        "background_pending": sum(row["priority"] < 10 for row in pending),
        "pending_counts_partial": counts.get("pending", 0) > len(pending),
        "completed": counts.get("done", 0), "failed": counts.get("error", 0) + counts.get("interrupted", 0),
        "canceled": counts.get("canceled", 0),
        "recent": [{field: row.get(field) for field in fields} for row in terminal[:5]],
    }


class SchedulerError(RuntimeError):
    def __init__(self, message: str, *, code: str = "", status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class SchedulerClient:
    def __init__(self, base_url: str, *, timeout: float = 120.0) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.timeout = float(timeout)
        self._client = None

    def _http(self):
        if self._client is None:
            import httpx

            # 本地调度服务不能走环境里的 HTTP(S)_PROXY。
            self._client = httpx.Client(
                timeout=httpx.Timeout(self.timeout, connect=min(10.0, self.timeout)), trust_env=False
            )
        return self._client

    def health(self) -> dict[str, Any]:
        try:
            response = self._http().get(f"{self.base_url}/healthz")
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    def stats(self, *, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self._http().get(f"{self.base_url}/stats")
            if response.status_code != 404:
                response.raise_for_status()
                return response.json()
            # Older shared schedulers still expose queue state and terminal timings.
            response = self._http().get(f"{self.base_url}/v1/jobs", params={"limit": 50})
            response.raise_for_status()
            data = response.json()
            return queue_summary(data.get("queue") or fallback or {}, data.get("jobs") or [])
        except Exception as exc:  # noqa: BLE001
            return queue_summary(fallback, []) if fallback else {"ok": False, "error": str(exc)}

    def chat(
        self,
        payload: dict[str, Any],
        *,
        priority: str = "interactive",
        kind: str = "retrieval_answer",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        response = self._http().post(
            f"{self.base_url}/v1/chat",
            json={"payload": payload, "priority": priority, "kind": kind, "request_id": request_id},
        )
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text[:500]
            raise SchedulerError(f"调度服务返回 HTTP {response.status_code}：{detail}",
                                 status=response.status_code)
        return response.json()

    def stream_chat(
        self,
        payload: dict[str, Any],
        *,
        priority: str = "interactive",
        kind: str = "retrieval_answer",
        request_id: str | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """流式调用，返回最终 payload（含完整 content 与统计）。"""
        result: dict[str, Any] = {}
        buffer: list[str] = []
        with self._http().stream(
            "POST",
            f"{self.base_url}/v1/chat/stream",
            json={"payload": payload, "priority": priority, "kind": kind, "request_id": request_id},
        ) as response:
            if response.status_code >= 400:
                response.read()
                raise SchedulerError(f"调度服务流式返回 HTTP {response.status_code}：{response.text[:500]}",
                                     status=response.status_code)
            for line in response.iter_lines():
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("error"):
                    raise SchedulerError(f"模型服务错误：{item['error']}")
                delta = str((item.get("message") or {}).get("content") or "")
                if delta:
                    buffer.append(delta)
                    if on_delta is not None:
                        on_delta(delta)
                if item.get("done"):
                    result = item
        final = dict(result)
        final.setdefault("message", {})["content"] = "".join(buffer)
        return final

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


__all__ = ["SchedulerClient", "SchedulerError"]
