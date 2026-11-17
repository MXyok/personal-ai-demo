"""锁屏截图筛选工具：按 SSIM 阈值把锁屏界面从图库中剔除。

工作流程：扫描图库 → 与参考截图逐张算 SSIM（可复用已有分数 CSV）→
把 ``ssim > threshold`` 的图片删除 / 移到隔离目录 / 只做 dry-run 预演 →
输出删除清单与筛选报告。

本模块只负责“筛选”这一件事，不依赖 src/ 下的流水线；进度与日志由调用方
（run.py）通过回调注入，便于命令行、测试脚本复用。
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from tools.ssim import (
    SUPPORTED_SUFFIXES,
    read_scores_csv,
    score_many,
    write_scores_csv,
)

VALID_ACTIONS = ("delete", "move", "dry-run")


@dataclass
class FilterReport:
    """一次筛选的结果汇总。"""

    total: int = 0
    kept: int = 0
    removed: int = 0
    failed: int = 0
    threshold: float = 0.48
    action: str = "delete"
    scores_source: str = ""
    elapsed: float = 0.0
    removed_items: list[dict] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.kept + self.removed + self.failed == self.total


class LockScreenFilter:
    """按 SSIM 阈值筛选锁屏截图。"""

    def __init__(
        self,
        *,
        reference: str | Path,
        raw_dir: str | Path,
        threshold: float = 0.48,
        action: str = "delete",
        destination: str | Path | None = None,
        scores_csv: str | Path | None = None,
        reuse_scores: bool = True,
        report_path: str | Path | None = None,
        removed_csv: str | Path | None = None,
        scale: float = 1.0,
        jobs: int = 1,
        window: int = 11,
        sigma: float = 1.5,
        color: bool = False,
        recursive: bool = False,
    ) -> None:
        if action not in VALID_ACTIONS:
            raise ValueError(f"action 必须是 {VALID_ACTIONS} 之一，实际为 {action!r}")
        if action == "move" and destination is None:
            raise ValueError("action=move 时必须提供 destination")

        self.reference = Path(reference)
        self.raw_dir = Path(raw_dir)
        self.threshold = float(threshold)
        self.action = action
        self.destination = Path(destination) if destination else None
        self.scores_csv = Path(scores_csv) if scores_csv else None
        self.reuse_scores = bool(reuse_scores)
        self.report_path = Path(report_path) if report_path else None
        self.removed_csv = Path(removed_csv) if removed_csv else None
        self.scale = float(scale)
        self.jobs = int(jobs)
        self.window = int(window)
        self.sigma = float(sigma)
        self.color = bool(color)
        self.recursive = bool(recursive)

        if not self.reference.is_file():
            raise FileNotFoundError(f"参考图不存在：{self.reference}")
        if not self.raw_dir.is_dir():
            raise FileNotFoundError(f"图库目录不存在：{self.raw_dir}")
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("threshold 必须在 0~1 之间")

    # ------------------------------------------------------------------ 扫描
    def iter_images(self) -> Iterator[Path]:
        """按路径稳定排序枚举图库内的图片（跳过隐藏文件与结果目录）。"""
        iterator = self.raw_dir.rglob("*") if self.recursive else self.raw_dir.glob("*")
        for path in sorted(iterator):
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                yield path

    # ------------------------------------------------------------------ 分数
    def _load_cached_scores(self) -> dict[str, float]:
        if not self.scores_csv or not self.reuse_scores:
            return {}
        return read_scores_csv(self.scores_csv)

    def _write_removed_csv(self, items: list[dict]) -> None:
        if not self.removed_csv:
            return
        self.removed_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.removed_csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "ssim", "action"])
            for item in items:
                writer.writerow([item["path"], f"{item['ssim']:.6f}", self.action])

    # ------------------------------------------------------------------ 执行
    def run(
        self,
        *,
        force_rescore: bool = False,
        on_scored: Callable[[dict], None] | None = None,
        on_removed: Callable[[int, int, dict], None] | None = None,
    ) -> FilterReport:
        """执行筛选；``force_rescore`` 为 True 时忽略缓存分数重新计算。"""
        started = time.perf_counter()
        images = list(self.iter_images())
        report = FilterReport(total=len(images), threshold=self.threshold, action=self.action)
        if not images:
            report.elapsed = time.perf_counter() - started
            self._write_report(report)
            return report

        scores: dict[str, float] = {} if force_rescore else self._load_cached_scores()
        reusable = bool(scores) and not force_rescore and self.reuse_scores
        missing = [path for path in images if str(path) not in scores]

        if missing:
            results = score_many(
                self.reference,
                missing,
                scale=self.scale,
                color=self.color,
                window=self.window,
                sigma=self.sigma,
                jobs=self.jobs,
                on_result=on_scored,
            )
            scored_ok = 0
            for result in results:
                if result["error"] is None:
                    scores[result["path"]] = float(result["ssim"])
                    scored_ok += 1
            report.scores_source = (
                f"复用 {self.scores_csv} + 新算 {scored_ok} 张"
                if reusable else f"新算 {scored_ok} 张"
            )
            # 把当前图库的分数写回缓存，下次执行（如 run.py --stage all 重复跑）不再重算。
            if self.scores_csv:
                write_scores_csv(
                    self.scores_csv,
                    [
                        {"path": str(path), "ssim": scores[str(path)],
                         "resized": False, "width": 0, "height": 0, "error": None}
                        for path in images
                        if str(path) in scores
                    ],
                )
        else:
            report.scores_source = str(self.scores_csv) if reusable else "全部命中缓存"

        # 先挑出候选并落删除清单，再真正删除：即使中途被打断也有据可查。
        candidates: list[dict] = []
        for path in images:
            score = scores.get(str(path))
            if score is None:
                report.failed += 1
                continue
            if score > self.threshold:
                candidates.append({"path": str(path), "ssim": score})
            else:
                report.kept += 1

        self._write_removed_csv(candidates)
        total_candidates = len(candidates)

        for index, item in enumerate(candidates, 1):
            path = Path(item["path"])
            try:
                if self.action == "delete":
                    path.unlink()
                elif self.action == "move":
                    relative = path.relative_to(self.raw_dir)
                    target = self.destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(target))
                # dry-run：只统计，不动文件
                report.removed += 1
                report.removed_items.append(item)
            except OSError:
                report.failed += 1
            if on_removed is not None:
                on_removed(index, total_candidates, item)

        report.elapsed = time.perf_counter() - started
        self._write_report(report)
        return report

    # ------------------------------------------------------------------ 报告
    def _write_report(self, report: FilterReport) -> None:
        if not self.report_path:
            return
        payload = {
            "reference": str(self.reference),
            "raw_dir": str(self.raw_dir),
            "threshold": self.threshold,
            "action": self.action,
            "destination": str(self.destination) if self.destination else None,
            "scores_csv": str(self.scores_csv) if self.scores_csv else None,
            "scores_source": report.scores_source,
            "total": report.total,
            "kept": report.kept,
            "removed": report.removed,
            "failed": report.failed,
            "elapsed_seconds": round(report.elapsed, 2),
            "removed_items": report.removed_items,
        }
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
