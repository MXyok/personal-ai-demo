"""实时进度显示。

终端（TTY）下优先使用 Rich 的动态进度条；非 TTY（例如 nohup 后台运行、写入日志）
时退化为逐条进度日志，保证进展可追踪。进度数据全部来自真实执行状态。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import TextIO

from .utils import format_duration, format_eta

try:  # Rich 可选：缺失时自动降级
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        TextColumn,
    )

    _RICH_AVAILABLE = True
except Exception:  # noqa: BLE001 - pragma: no cover
    _RICH_AVAILABLE = False
    Progress = None  # type: ignore[assignment]


@dataclass
class ProgressStats:
    total: int = 0
    done: int = 0
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    elapsed: float = 0.0

    @property
    def avg_seconds(self) -> float:
        return self.elapsed / self.done if self.done else 0.0

    @property
    def percent(self) -> float:
        return 100.0 * self.done / self.total if self.total else 0.0


class ProgressReporter:
    """一次阶段执行（如 Stage 1/2）的进度上报器。"""

    def __init__(
        self,
        stage_no: int,
        stage_total: int,
        title: str,
        total: int,
        *,
        stream: TextIO | None = None,
        mode: str = "auto",          # auto | bar | log
        bar_width: int = 24,
    ) -> None:
        self.stage_no = stage_no
        self.stage_total = stage_total
        self.title = title
        self.total = total
        self.stream = stream or sys.stderr
        self.mode = mode
        self.bar_width = bar_width
        self.stats = ProgressStats(total=total)
        self._started = time.perf_counter()
        self._current = ""
        self._use_rich = False
        self._progress = None
        self._task_id = None

        if mode == "auto":
            self._use_rich = _RICH_AVAILABLE and self._is_tty()
        elif mode == "bar":
            self._use_rich = _RICH_AVAILABLE and self._is_tty()
        else:
            self._use_rich = False

    # ------------------------------------------------------------------ 内部
    def _is_tty(self) -> bool:
        try:
            return bool(self.stream.isatty())
        except Exception:  # noqa: BLE001
            return False

    def _send(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:  # noqa: BLE001 - 输出失败不影响任务
            pass

    # ------------------------------------------------------------------ 对外
    def start(self) -> None:
        header = (
            "=" * 60
            + f"\nSTAGE {self.stage_no}/{self.stage_total}: {self.title}\n"
            + "=" * 60
            + f"\nTotal Images: {self.total}\n"
        )
        if not self._use_rich:
            self._send(header + "\n")
            return

        console = Console(file=self.stream, highlight=False, stderr=True)
        self._progress = Progress(
            TextColumn("[bold cyan]{task.fields[stage]}"),
            BarColumn(bar_width=self.bar_width, complete_style="green", finished_style="green"),
            TextColumn("{task.completed:>5}/{task.total} {task.percentage:>3.0f}%"),
            TextColumn("ok={task.fields[ok]} fail={task.fields[fail]} skip={task.fields[skip]}"),
            TextColumn("avg={task.fields[avg]} eta={task.fields[eta]}"),
            TextColumn("[dim]{task.fields[current]}[/dim]"),
            console=console,
            transient=False,
        )
        self._progress.__enter__()
        self._task_id = self._progress.add_task(
            self.title,
            total=self.total,
            stage=f"STAGE {self.stage_no}/{self.stage_total}",
            ok=0,
            fail=0,
            skip=0,
            avg="--",
            eta="--:--:--",
            current="",
        )

    def update(self, name: str, status: str = "ok", seconds: float = 0.0) -> None:
        """记录一张图片的处理结果。``status`` 取 ok / failed / skipped。"""
        self.stats.done += 1
        if status == "ok":
            self.stats.ok += 1
        elif status == "skipped":
            self.stats.skipped += 1
        else:
            self.stats.failed += 1
        self.stats.elapsed = time.perf_counter() - self._started
        self._current = name

        if self._use_rich and self._progress is not None:
            self._progress.update(
                self._task_id,
                advance=1,
                ok=self.stats.ok,
                fail=self.stats.failed,
                skip=self.stats.skipped,
                avg=f"{self.stats.avg_seconds:.2f}s",
                eta=format_eta(self.stats.done, self.stats.total, self.stats.avg_seconds),
                current=self._clip(name),
            )
            return

        line = (
            f"[{self.title} {self.stats.done}/{self.stats.total} {self.stats.percent:5.1f}%] "
            f"ok={self.stats.ok} fail={self.stats.failed} skip={self.stats.skipped} "
            f"avg={self.stats.avg_seconds:.2f}s elapsed={format_duration(self.stats.elapsed)} "
            f"eta={format_eta(self.stats.done, self.stats.total, self.stats.avg_seconds)} "
            f"| {name}"
        )
        self._send(line + "\n")

    def _clip(self, name: str, limit: int = 46) -> str:
        text = name if len(name) <= limit else "…" + name[-(limit - 1):]
        return text

    def finish(self, note: str | None = None) -> ProgressStats:
        self.stats.elapsed = time.perf_counter() - self._started
        summary = (
            f"\n{self.title} 完成：{self.stats.done}/{self.stats.total} "
            f"（ok={self.stats.ok} fail={self.stats.failed} skip={self.stats.skipped}，"
            f"耗时 {format_duration(self.stats.elapsed)}）"
        )
        if self._use_rich and self._progress is not None:
            eta = format_eta(self.stats.done, self.stats.total, self.stats.avg_seconds)
            self._progress.update(self._task_id, eta="00:00:00", current="")
            self._progress.__exit__(None, None, None)
            self._progress = None
            self._send(summary + "\n")
        else:
            self._send(summary + "\n")
        if note:
            self._send(f"{note}\n")
        return self.stats
