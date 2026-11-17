"""严格两阶段流水线：先全部 OCR，再逐张 VLM 分析。

流水线阶段：

1. 扫描图片清单；
2. Stage 1：对清单中每一张图片执行 OCR（完成后才允许进入下一阶段）；
3. 校验 OCR 阶段是否“全部图片都有明确状态”；
4. Stage 2：只对 OCR 成功的图片逐张执行 VLM，逐张落盘；
5. 校验最终结果。

任何单张图片的失败都只记录状态，不中断整个批次。
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.checkpoint import (
    STATUS_FAILED,
    STATUS_OK,
    STATUS_PENDING,
    STATUS_SKIPPED,
    FileEntry,
    Manifest,
)
from src.config import Settings
from src.ocr_engine import OCREngine
from src.progress import ProgressReporter
from src.scanner import ImageRecord, scan_images, summarize
from src.utils import (
    atomic_write_text,
    ensure_dir,
    format_duration,
    now_iso,
    sha256_file,
    sha256_text,
    timestamp_tag,
    truncate,
)
from src.vlm_engine import VLMEngine
from tools.ocr import OCRError
from tools.vlm import VLMError

LOGGER = logging.getLogger("pipeline")

# ---------------------------------------------------------------------------
# 多进程工作进程
#
# 每个子进程只初始化一次引擎（OCR / VLM），随后处理父进程投递的图片。
# 所有进程都使用同一份 Settings，也就是同一个服务地址（endpoint），不按地址
# 分流、不轮换代理，因此并发请求的来源 IP 与串行时一致。
# ---------------------------------------------------------------------------
_WORKER: dict[str, Any] = {}


def _init_ocr_worker(settings: Settings) -> None:
    _WORKER["engine"] = OCREngine(settings)


def _init_vlm_worker(settings: Settings) -> None:
    _WORKER["engine"] = VLMEngine(settings)


def _ocr_worker(record: ImageRecord) -> dict[str, Any]:
    engine: OCREngine = _WORKER["engine"]  # type: ignore[assignment]
    started = time.perf_counter()
    try:
        result = engine.extract(record)
        markdown = engine.render_markdown(record, result)
        return {
            "ok": True,
            "rel_path": record.rel_path,
            "markdown": markdown,
            "line_count": result.line_count,
            "elapsed": time.perf_counter() - started,
        }
    except Exception as exc:  # noqa: BLE001 - 单张失败只记录状态，不中断批次
        return {
            "ok": False,
            "rel_path": record.rel_path,
            "error": f"{exc.__class__.__name__}: {exc}",
            "elapsed": time.perf_counter() - started,
        }


def _vlm_worker(record: ImageRecord, ocr_text: str, ocr_rel: str) -> dict[str, Any]:
    engine: VLMEngine = _WORKER["engine"]  # type: ignore[assignment]
    started = time.perf_counter()
    try:
        result = engine.analyze(record, ocr_text)
        content = engine.render(record, result, ocr_rel)
        return {
            "ok": True,
            "rel_path": record.rel_path,
            "content": content,
            "chars": len(result.text),
            "tokens": result.output_tokens,
            "notes": engine.quality_notes(result),
            "elapsed": time.perf_counter() - started,
        }
    except Exception as exc:  # noqa: BLE001 - 单张失败只记录状态，不中断批次
        return {
            "ok": False,
            "rel_path": record.rel_path,
            "error": f"{exc.__class__.__name__}: {exc}",
            "elapsed": time.perf_counter() - started,
        }


@dataclass
class StageReport:
    stage: str
    total: int = 0
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    elapsed: float = 0.0
    problems: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.ok + self.skipped + self.failed == self.total

    def summary(self) -> str:
        return (
            f"{self.stage}: 总数={self.total} 成功={self.ok} 失败={self.failed} "
            f"跳过={self.skipped} 耗时={format_duration(self.elapsed)}"
        )


class Pipeline:
    """两阶段处理器。"""

    def __init__(self, settings: Settings, *, stream=None) -> None:
        self.settings = settings
        self.root = settings.root
        self.raw_dir = settings.path("paths.raw_img")
        self.ocr_dir = ensure_dir(settings.path("paths.ocr_result"))
        self.vlm_dir = ensure_dir(settings.path("paths.vlm_result"))
        self.manifest = Manifest(settings.path("paths.manifest")).load()
        self.records: list[ImageRecord] = []
        self.selected: list[ImageRecord] = []
        self.ocr_pending: list[str] = []
        self.stream = stream
        self.ocr_engine: OCREngine | None = None
        self.vlm_engine: VLMEngine | None = None
        # 引擎是否由本对象创建：外部注入的引擎可能不可序列化，只能走串行路径。
        self._owns_ocr_engine = False
        self._owns_vlm_engine = False
        self.recursive = bool(settings.get("pipeline.recursive", True))

    # ------------------------------------------------------------------ 扫描
    def scan(self) -> list[ImageRecord]:
        self.records = scan_images(self.raw_dir, recursive=self.recursive)
        LOGGER.info("扫描完成：%s", summarize(self.records))
        return self.records

    # ------------------------------------------------------------------ 映射
    def ocr_path(self, record: ImageRecord) -> Path:
        return self.ocr_dir / f"{record.rel_no_suffix}.md"

    def vlm_path(self, record: ImageRecord) -> Path:
        return self.vlm_dir / f"{record.rel_no_suffix}.md"

    def relative_output(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    # ------------------------------------------------------------------ 校验
    def _valid_result(self, path: Path, min_bytes: int = 40) -> bool:
        try:
            return path.is_file() and path.stat().st_size >= min_bytes
        except OSError:
            return False

    def ocr_done(self, record: ImageRecord) -> bool:
        entry = self.manifest.get(record.rel_path)
        if not entry or entry.ocr_status != STATUS_OK:
            return False
        if entry.sha256 and record.sha256 and entry.sha256 != record.sha256:
            LOGGER.info("原图已变化，重新 OCR：%s", record.rel_path)
            return False
        return self._valid_result(self.ocr_path(record))

    def vlm_done(self, record: ImageRecord) -> bool:
        entry = self.manifest.get(record.rel_path)
        if not entry or entry.vlm_status != STATUS_OK:
            return False
        if entry.sha256 and record.sha256 and entry.sha256 != record.sha256:
            LOGGER.info("原图已变化，重新 VLM：%s", record.rel_path)
            return False
        ocr_file = self.ocr_path(record)
        if not self._valid_result(ocr_file):
            return False
        if not self._valid_result(self.vlm_path(record), min_bytes=40):
            return False
        # VLM 结果的输入指纹 = 原图哈希 + OCR 结果哈希；任一变化都要求重跑，
        # 否则“换了一张图但 OCR 文字恰好相同”会被误判为已完成。
        expected = self.vlm_input_fingerprint(record, sha256_file(ocr_file))
        if entry.vlm_input_fingerprint:
            if entry.vlm_input_fingerprint != expected:
                LOGGER.info("原图或 OCR 结果已变化，重新 VLM：%s", record.rel_path)
                return False
            return True
        if entry.ocr_fingerprint and sha256_file(ocr_file) != entry.ocr_fingerprint:
            LOGGER.info("OCR 结果已变化，重新 VLM：%s", record.rel_path)
            return False
        return True

    @staticmethod
    def vlm_input_fingerprint(record: ImageRecord, ocr_fingerprint: str) -> str:
        return sha256_text(f"{record.sha256}:{ocr_fingerprint}")

    # ------------------------------------------------------------------ 备份
    def backup_existing(self, stage: str) -> Path | None:
        """强制重跑前，把将被覆盖的结果文件复制到 data/backup_<时间戳>/。"""
        backup_root = ensure_dir(self.root / "data" / f"backup_{timestamp_tag()}")
        targets = [self.ocr_dir] if stage == "ocr" else [self.ocr_dir, self.vlm_dir]
        moved = 0
        for directory in targets:
            if not directory.is_dir():
                continue
            dest = backup_root / directory.name
            for item in directory.rglob("*.md"):
                relative = item.relative_to(directory)
                target = dest / relative
                ensure_dir(target.parent)
                shutil.copy2(item, target)
                moved += 1
        LOGGER.warning("--force 已备份 %d 个结果文件到 %s", moved, backup_root)
        return backup_root if moved else None

    # ------------------------------------------------------------------ 并发
    def _stage_workers(self, section: str, total: int) -> int:
        """并发进程数：<=1 或图片不足两张时退回串行；上限 64，防止误配置。"""
        try:
            configured = int(self.settings.get(f"{section}.max_concurrency", 1) or 1)
        except (TypeError, ValueError):
            configured = 1
        if configured <= 1 or total <= 1:
            return 1
        return max(1, min(configured, total, 64))

    def _announce_workers(self, stage: str, workers: int, endpoint: str) -> None:
        message = f"{stage} 并发：{workers} 个进程，统一请求 {endpoint}（同一 IP，不做分流）"
        LOGGER.info(message)
        print(message, file=self.stream or sys.stdout)

    # ------------------------------------------------------------------ OCR
    def run_ocr_stage(self, *, resume: bool = True, force: bool = False, limit: int = 0) -> StageReport:
        records = self._select(limit)
        report = StageReport(stage="OCR", total=len(records))
        # 外部注入的引擎（测试、自定义实现）可能不可序列化，保持串行路径。
        if self.ocr_engine is None:
            self.ocr_engine = OCREngine(self.settings)
            self._owns_ocr_engine = True
        workers = 1 if not self._owns_ocr_engine else self._stage_workers("ocr", len(records))
        reporter = ProgressReporter(
            1, 2, "STAGE 1/2: OCR EXTRACTION", len(records),
            stream=self.stream, mode=str(self.settings.get("pipeline.progress", "auto")),
        )
        reporter.start()
        started = time.perf_counter()

        if workers > 1:
            self._announce_workers("OCR", workers, str(self.settings.get("ocr.endpoint", "")))
            self._run_ocr_parallel(records, report, reporter, workers, resume=resume, force=force)
            report.elapsed = time.perf_counter() - started
            reporter.finish()
            self.manifest.compact()
            LOGGER.info("阶段一结束：%s", report.summary())
            return report

        for index, record in enumerate(records, 1):
            # 注意：断点判断必须发生在覆盖 manifest 里的旧哈希之前，否则“原图已变化”
            # 永远检测不到，旧结果会被误判为有效。
            entry = self.manifest.get_or_create(record.rel_path)
            t0 = time.perf_counter()

            if resume and not force and record.readable and entry.ocr_status == STATUS_OK and self.ocr_done(record):
                entry.sha256 = record.sha256
                entry.size = record.size_bytes
                entry.mtime = record.mtime
                entry.ocr_status = STATUS_OK
                self.manifest.save(entry)
                reporter.update(record.rel_path, "skipped", 0.0)
                report.skipped += 1
                continue

            entry.sha256 = record.sha256
            entry.size = record.size_bytes
            entry.mtime = record.mtime

            if not record.readable:
                entry.ocr_status = STATUS_FAILED
                entry.ocr_error = f"图片不可读：{record.error}"
                entry.ocr_at = now_iso()
                self.manifest.save(entry)
                report.failed += 1
                report.problems.append(f"{record.rel_path}: {entry.ocr_error}")
                LOGGER.error("OCR 失败（图片不可读）%s：%s", record.rel_path, record.error)
                reporter.update(record.rel_path, "failed", time.perf_counter() - t0)
                continue

            try:
                result = self.ocr_engine.extract(record)
                markdown = self.ocr_engine.render_markdown(record, result)
                target = self.ocr_path(record)
                atomic_write_text(target, markdown)
                entry.ocr_status = STATUS_OK
                entry.ocr_error = ""
                entry.ocr_file = self.relative_output(target)
                entry.ocr_fingerprint = sha256_file(target)
                entry.ocr_attempts += 1
                entry.ocr_elapsed = round(time.perf_counter() - t0, 3)
                entry.ocr_at = now_iso()
                self.manifest.save(entry)
                report.ok += 1
                LOGGER.info(
                    "OCR 成功 %s（%s 行，%.2fs）",
                    record.rel_path, result.line_count, entry.ocr_elapsed,
                )
                reporter.update(record.rel_path, "ok", entry.ocr_elapsed)
            except (OCRError, OSError, ValueError) as exc:
                entry.ocr_status = STATUS_FAILED
                entry.ocr_error = truncate(f"{exc.__class__.__name__}: {exc}", 500)
                entry.ocr_attempts += 1
                entry.ocr_at = now_iso()
                entry.ocr_elapsed = round(time.perf_counter() - t0, 3)
                self.manifest.save(entry)
                report.failed += 1
                report.problems.append(f"{record.rel_path}: {entry.ocr_error}")
                LOGGER.exception("OCR 失败 %s", record.rel_path)
                reporter.update(record.rel_path, "failed", entry.ocr_elapsed)

        report.elapsed = time.perf_counter() - started
        reporter.finish()
        self.manifest.compact()
        LOGGER.info("阶段一结束：%s", report.summary())
        return report

    def _run_ocr_parallel(self, records: Sequence[ImageRecord], report: StageReport,
                          reporter: ProgressReporter, workers: int, *,
                          resume: bool, force: bool) -> None:
        """多进程并发 OCR：父进程只做断点判断、落盘和 manifest 更新。"""
        pending: list[ImageRecord] = []
        for record in records:
            # 断点判断必须先于覆盖 manifest 里的旧哈希。
            entry = self.manifest.get_or_create(record.rel_path)
            if (resume and not force and record.readable
                    and entry.ocr_status == STATUS_OK and self.ocr_done(record)):
                entry.sha256 = record.sha256
                entry.size = record.size_bytes
                entry.mtime = record.mtime
                entry.ocr_status = STATUS_OK
                self.manifest.save(entry)
                reporter.update(record.rel_path, "skipped", 0.0)
                report.skipped += 1
                continue

            entry.sha256 = record.sha256
            entry.size = record.size_bytes
            entry.mtime = record.mtime

            if not record.readable:
                entry.ocr_status = STATUS_FAILED
                entry.ocr_error = f"图片不可读：{record.error}"
                entry.ocr_at = now_iso()
                self.manifest.save(entry)
                report.failed += 1
                report.problems.append(f"{record.rel_path}: {entry.ocr_error}")
                LOGGER.error("OCR 失败（图片不可读）%s：%s", record.rel_path, record.error)
                reporter.update(record.rel_path, "failed", 0.0)
                continue
            pending.append(record)

        if not pending:
            return
        LOGGER.info("OCR 待处理 %d 张，使用 %d 个进程", len(pending), workers)
        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(pending)),
            initializer=_init_ocr_worker,
            initargs=(self.settings,),
        )
        try:
            futures = {pool.submit(_ocr_worker, record): record for record in pending}
            for future in as_completed(futures):
                record = futures[future]
                entry = self.manifest.get_or_create(record.rel_path)
                try:
                    payload = future.result()
                except Exception as exc:  # noqa: BLE001 - 子进程崩溃或结果不可反序列化
                    payload = {"ok": False, "error": f"{exc.__class__.__name__}: {exc}", "elapsed": 0.0}
                elapsed = round(float(payload.get("elapsed") or 0.0), 3)
                if payload.get("ok"):
                    target = self.ocr_path(record)
                    atomic_write_text(target, payload["markdown"])
                    entry.ocr_status = STATUS_OK
                    entry.ocr_error = ""
                    entry.ocr_file = self.relative_output(target)
                    entry.ocr_fingerprint = sha256_file(target)
                    entry.ocr_attempts += 1
                    entry.ocr_elapsed = elapsed
                    entry.ocr_at = now_iso()
                    self.manifest.save(entry)
                    report.ok += 1
                    LOGGER.info(
                        "OCR 成功 %s（%s 行，%.2fs，并发）",
                        record.rel_path, payload.get("line_count", 0), elapsed,
                    )
                    reporter.update(record.rel_path, "ok", elapsed)
                else:
                    entry.ocr_status = STATUS_FAILED
                    entry.ocr_error = truncate(str(payload.get("error") or "未知错误"), 500)
                    entry.ocr_attempts += 1
                    entry.ocr_at = now_iso()
                    entry.ocr_elapsed = elapsed
                    self.manifest.save(entry)
                    report.failed += 1
                    report.problems.append(f"{record.rel_path}: {entry.ocr_error}")
                    LOGGER.error("OCR 失败 %s：%s", record.rel_path, entry.ocr_error)
                    reporter.update(record.rel_path, "failed", elapsed)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ 校验 OCR
    def validate_ocr_stage(self, records: Sequence[ImageRecord] | None = None) -> StageReport:
        """确认全部图片都有明确的 OCR 状态（ok / failed / skipped）。"""
        target = list(records) if records is not None else (self.selected or self.records or self.scan())
        report = StageReport(stage="OCR 阶段校验", total=len(target))
        pending: list[str] = []
        for record in target:
            entry = self.manifest.get(record.rel_path)
            if entry is None or entry.ocr_status == STATUS_PENDING:
                pending.append(record.rel_path)
                continue
            if entry.ocr_status == STATUS_OK and not self._valid_result(self.ocr_path(record)):
                pending.append(record.rel_path + "（结果文件缺失）")
                continue
            if entry.ocr_status == STATUS_OK:
                report.ok += 1
            elif entry.ocr_status == STATUS_FAILED:
                report.failed += 1
                report.problems.append(f"{record.rel_path}: {entry.ocr_error}")
            else:
                report.skipped += 1
        report.problems.extend(f"未完成 OCR：{item}" for item in pending[:50])
        self.ocr_pending = pending
        LOGGER.info("OCR 阶段校验：%s", report.summary())
        return report

    # ------------------------------------------------------------------ VLM
    def run_vlm_stage(self, *, resume: bool = True, force: bool = False, limit: int = 0) -> StageReport:
        records = self._select(limit)
        report = StageReport(stage="VLM", total=len(records))
        # 外部注入的引擎（测试、自定义实现）可能不可序列化，保持串行路径。
        if self.vlm_engine is None:
            self.vlm_engine = VLMEngine(self.settings)
            self._owns_vlm_engine = True
        workers = 1 if not self._owns_vlm_engine else self._stage_workers("vlm", len(records))
        reporter = ProgressReporter(
            2, 2, "STAGE 2/2: VLM KNOWLEDGE EXTRACTION", len(records),
            stream=self.stream, mode=str(self.settings.get("pipeline.progress", "auto")),
        )
        reporter.start()
        started = time.perf_counter()

        if workers > 1:
            self._announce_workers("VLM", workers, str(self.settings.get("vlm.endpoint", "")))
            self._run_vlm_parallel(records, report, reporter, workers, resume=resume, force=force)
            report.elapsed = time.perf_counter() - started
            reporter.finish()
            self.manifest.compact()
            LOGGER.info("阶段二结束：%s", report.summary())
            return report

        for record in records:
            entry = self.manifest.get_or_create(record.rel_path)
            ocr_file = self.ocr_path(record)
            t0 = time.perf_counter()

            if entry.ocr_status != STATUS_OK or not self._valid_result(ocr_file):
                entry.vlm_status = STATUS_SKIPPED
                entry.vlm_error = f"OCR 未成功（状态={entry.ocr_status}），跳过 VLM"
                entry.vlm_at = now_iso()
                self.manifest.save(entry)
                report.skipped += 1
                LOGGER.warning("跳过 VLM %s：%s", record.rel_path, entry.vlm_error)
                reporter.update(record.rel_path, "skipped", 0.0)
                continue

            if resume and not force and self.vlm_done(record):
                reporter.update(record.rel_path, "skipped", 0.0)
                report.skipped += 1
                continue

            try:
                ocr_markdown = ocr_file.read_text(encoding="utf-8")
                ocr_text = OCREngine.extract_complete_text(ocr_markdown) or ocr_markdown
                result = self.vlm_engine.analyze(record, ocr_text)
                target = self.vlm_path(record)
                content = self.vlm_engine.render(record, result, self.relative_output(ocr_file))
                atomic_write_text(target, content)
                entry.vlm_status = STATUS_OK
                entry.vlm_error = ""
                entry.vlm_file = self.relative_output(target)
                entry.vlm_fingerprint = sha256_file(target)
                entry.vlm_input_fingerprint = self.vlm_input_fingerprint(record, sha256_file(ocr_file))
                entry.vlm_attempts += 1
                entry.vlm_elapsed = round(time.perf_counter() - t0, 3)
                entry.vlm_at = now_iso()
                self.manifest.save(entry)
                report.ok += 1
                notes = self.vlm_engine.quality_notes(result)
                if notes:
                    LOGGER.warning("VLM 质检 %s：%s", record.rel_path, "；".join(notes))
                LOGGER.info(
                    "VLM 成功 %s（%d 字符，%s tokens，%.1fs）",
                    record.rel_path, len(result.text), result.output_tokens, entry.vlm_elapsed,
                )
                reporter.update(record.rel_path, "ok", entry.vlm_elapsed)
            except (VLMError, OSError, ValueError) as exc:
                entry.vlm_status = STATUS_FAILED
                entry.vlm_error = truncate(f"{exc.__class__.__name__}: {exc}", 500)
                entry.vlm_attempts += 1
                entry.vlm_at = now_iso()
                entry.vlm_elapsed = round(time.perf_counter() - t0, 3)
                self.manifest.save(entry)
                report.failed += 1
                report.problems.append(f"{record.rel_path}: {entry.vlm_error}")
                LOGGER.exception("VLM 失败 %s", record.rel_path)
                reporter.update(record.rel_path, "failed", entry.vlm_elapsed)

        report.elapsed = time.perf_counter() - started
        reporter.finish()
        self.manifest.compact()
        LOGGER.info("阶段二结束：%s", report.summary())
        return report

    def _run_vlm_parallel(self, records: Sequence[ImageRecord], report: StageReport,
                          reporter: ProgressReporter, workers: int, *,
                          resume: bool, force: bool) -> None:
        """多进程并发 VLM：父进程读取 OCR 文本、落盘并维护 manifest。"""
        pending: list[tuple[ImageRecord, str, str]] = []
        for record in records:
            entry = self.manifest.get_or_create(record.rel_path)
            ocr_file = self.ocr_path(record)

            if entry.ocr_status != STATUS_OK or not self._valid_result(ocr_file):
                entry.vlm_status = STATUS_SKIPPED
                entry.vlm_error = f"OCR 未成功（状态={entry.ocr_status}），跳过 VLM"
                entry.vlm_at = now_iso()
                self.manifest.save(entry)
                report.skipped += 1
                LOGGER.warning("跳过 VLM %s：%s", record.rel_path, entry.vlm_error)
                reporter.update(record.rel_path, "skipped", 0.0)
                continue

            if resume and not force and self.vlm_done(record):
                reporter.update(record.rel_path, "skipped", 0.0)
                report.skipped += 1
                continue

            try:
                ocr_markdown = ocr_file.read_text(encoding="utf-8")
            except OSError as exc:
                entry.vlm_status = STATUS_FAILED
                entry.vlm_error = truncate(f"读取 OCR 结果失败：{exc}", 500)
                entry.vlm_at = now_iso()
                self.manifest.save(entry)
                report.failed += 1
                report.problems.append(f"{record.rel_path}: {entry.vlm_error}")
                reporter.update(record.rel_path, "failed", 0.0)
                continue
            ocr_text = OCREngine.extract_complete_text(ocr_markdown) or ocr_markdown
            pending.append((record, ocr_text, self.relative_output(ocr_file)))

        if not pending:
            return
        LOGGER.info("VLM 待处理 %d 张，使用 %d 个进程", len(pending), workers)
        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(pending)),
            initializer=_init_vlm_worker,
            initargs=(self.settings,),
        )
        try:
            futures = {
                pool.submit(_vlm_worker, record, ocr_text, ocr_rel): record
                for record, ocr_text, ocr_rel in pending
            }
            for future in as_completed(futures):
                record = futures[future]
                entry = self.manifest.get_or_create(record.rel_path)
                ocr_file = self.ocr_path(record)
                try:
                    payload = future.result()
                except Exception as exc:  # noqa: BLE001 - 子进程崩溃或结果不可反序列化
                    payload = {"ok": False, "error": f"{exc.__class__.__name__}: {exc}", "elapsed": 0.0}
                elapsed = round(float(payload.get("elapsed") or 0.0), 3)
                if payload.get("ok"):
                    target = self.vlm_path(record)
                    atomic_write_text(target, payload["content"])
                    entry.vlm_status = STATUS_OK
                    entry.vlm_error = ""
                    entry.vlm_file = self.relative_output(target)
                    entry.vlm_fingerprint = sha256_file(target)
                    entry.vlm_input_fingerprint = self.vlm_input_fingerprint(record, sha256_file(ocr_file))
                    entry.vlm_attempts += 1
                    entry.vlm_elapsed = elapsed
                    entry.vlm_at = now_iso()
                    self.manifest.save(entry)
                    report.ok += 1
                    notes = list(payload.get("notes") or [])
                    if notes:
                        LOGGER.warning("VLM 质检 %s：%s", record.rel_path, "；".join(notes))
                    LOGGER.info(
                        "VLM 成功 %s（%s 字符，%s tokens，%.1fs，并发）",
                        record.rel_path, payload.get("chars", 0), payload.get("tokens"),
                        elapsed,
                    )
                    reporter.update(record.rel_path, "ok", elapsed)
                else:
                    entry.vlm_status = STATUS_FAILED
                    entry.vlm_error = truncate(str(payload.get("error") or "未知错误"), 500)
                    entry.vlm_attempts += 1
                    entry.vlm_at = now_iso()
                    entry.vlm_elapsed = elapsed
                    self.manifest.save(entry)
                    report.failed += 1
                    report.problems.append(f"{record.rel_path}: {entry.vlm_error}")
                    LOGGER.error("VLM 失败 %s：%s", record.rel_path, entry.vlm_error)
                    reporter.update(record.rel_path, "failed", elapsed)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ 总校验
    def validate_final(self, records: Sequence[ImageRecord] | None = None) -> StageReport:
        target = list(records) if records is not None else (self.selected or self.records or self.scan())
        report = StageReport(stage="最终校验", total=len(target))
        missing_ocr: list[str] = []
        missing_vlm: list[str] = []
        empty: list[str] = []
        for record in target:
            entry = self.manifest.get(record.rel_path)
            ocr_file = self.ocr_path(record)
            vlm_file = self.vlm_path(record)
            if not self._valid_result(ocr_file):
                missing_ocr.append(record.rel_path)
            if entry and entry.ocr_status == STATUS_OK:
                if not self._valid_result(vlm_file, min_bytes=40):
                    missing_vlm.append(record.rel_path)
                if vlm_file.is_file() and vlm_file.stat().st_size == 0:
                    empty.append(record.rel_path)
            if entry and entry.ocr_status != STATUS_OK:
                report.failed += 1
            elif entry and entry.vlm_status == STATUS_OK:
                report.ok += 1
            elif entry and entry.vlm_status == STATUS_FAILED:
                report.failed += 1
            else:
                report.skipped += 1
        report.problems = (
            [f"缺 OCR 结果：{item}" for item in missing_ocr[:50]]
            + [f"缺 VLM 结果：{item}" for item in missing_vlm[:50]]
            + [f"空 VLM 结果：{item}" for item in empty[:50]]
        )
        LOGGER.info("最终校验：%s", report.summary())
        return report

    # ------------------------------------------------------------------ 调度
    def _select(self, limit: int) -> list[ImageRecord]:
        records = self.records or self.scan()
        selected = records[:limit] if limit and limit > 0 else records
        if limit and limit > 0:
            self.selected = selected
        return selected

    def run(
        self,
        stage: str = "all",
        *,
        resume: bool = True,
        force: bool = False,
        limit: int = 0,
    ) -> dict[str, StageReport]:
        results: dict[str, StageReport] = {}
        if not self.records:
            self.scan()
        self._select(limit)

        if stage == "validate":
            results["validate"] = self.validate_final()
            return results

        if stage in ("all", "ocr"):
            if force:
                self.backup_existing("ocr")
            results["ocr"] = self.run_ocr_stage(resume=resume, force=force, limit=limit)
            results["ocr_validate"] = self.validate_ocr_stage()

        if stage == "vlm":
            # 启动 VLM 前的硬性闸门：必须确认“全部图片”的 OCR 都已结束
            check = self.validate_ocr_stage(self.records)
            pending = getattr(self, "ocr_pending", [])
            if pending:
                raise SystemExit(
                    "OCR 阶段尚未完成，拒绝启动 VLM。缺失 "
                    f"{len(pending)} 张，例如：{', '.join(pending[:10])}\n"
                    "请先运行：python run.py --stage ocr"
                )
            LOGGER.info("OCR 阶段已全部完成：%s", check.summary())

        if stage in ("all", "vlm"):
            if stage == "vlm" and force:
                self.backup_existing("vlm")
            results["vlm"] = self.run_vlm_stage(resume=resume, force=force, limit=limit)
            results["final_validate"] = self.validate_final()

        return results
