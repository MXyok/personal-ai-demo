"""画像后台任务：增量分析、源变化检查、重启恢复、进度水位。

单线程分析 worker + 独立源检查线程；模型调用经共享调度服务，任务在独立短事务
中领取/完成。Web 启动时恢复 interrupted 任务；首次构建不阻塞问答。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from user_profile.config import ProfileConfig
from user_profile.service import ProfileService
from user_profile.store import ProfileStore

LOGGER = logging.getLogger("retrieval.user_profile.jobs")


class ProfileJobRunner:
    def __init__(self, service: ProfileService, store: ProfileStore,
                 config: ProfileConfig) -> None:
        self.service = service
        self.store = store
        self.config = config
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._watcher: threading.Thread | None = None
        self._booted = False
        self._last_check: dict[str, Any] = {}

    def start(self) -> None:
        if not self.config.enabled:
            return
        self._thread = threading.Thread(target=self._run, name="profile-job-runner", daemon=True)
        self._thread.start()
        if self.config.watcher_seconds > 0:
            self._watcher = threading.Thread(
                target=self._watch, name="profile-source-watcher", daemon=True
            )
            self._watcher.start()

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        try:
            recovered = self.store.recover_interrupted_jobs()
            if recovered:
                LOGGER.warning("画像任务：恢复 %s 个中断任务", recovered)
        except Exception:  # noqa: BLE001
            LOGGER.exception("恢复画像任务失败")
        while not self._stop.is_set():
            try:
                if not self._booted:
                    self._booted = True
                    self.service.ensure_initial_analysis()
                job = self.store.claim_next_job()
                if job is None:
                    self._stop.wait(max(0.5, self.config.job_poll_seconds))
                    continue
                LOGGER.info("画像任务开始：%s %s", job.get("job_id"), job.get("kind"))
                started = time.monotonic()
                try:
                    summary = self.service.run_job(job)
                    LOGGER.info(
                        "画像任务完成：%s %.1fs supported=%s candidates=%s",
                        job.get("job_id"), time.monotonic() - started,
                        summary.get("supported"), summary.get("candidates"),
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("画像任务失败：%s", job.get("job_id"))
                    result = self.store.fail_job(str(job["job_id"]), str(exc))
                    LOGGER.warning("画像任务状态：%s", result)
            except Exception:  # noqa: BLE001
                LOGGER.exception("画像 worker 循环异常")
                self._stop.wait(2.0)

    # ------------------------------------------------------------------ watcher
    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                result = self.service.check_source_changes()
                self._last_check = {
                    **result,
                    "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                if result.get("changed"):
                    LOGGER.info("画像源变化：invalidated=%s queued=%s",
                                result.get("invalidated"), result.get("queued"))
            except Exception:  # noqa: BLE001
                LOGGER.exception("画像源检查失败")
            self._stop.wait(max(2.0, self.config.watcher_seconds))

    def status(self) -> dict[str, Any]:
        return {
            "running": bool(self._thread and self._thread.is_alive()),
            "queue": self.store.queue_summary(),
            "last_source_check": self._last_check,
        }


__all__ = ["ProfileJobRunner"]
