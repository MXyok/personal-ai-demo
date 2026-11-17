#!/usr/bin/env python3
"""统一命令行入口：锁屏筛选 → OCR → VLM 语义描述。

常用命令::

    python3 run.py --check                      # 环境与远程服务自检
    python3 run.py --stage all                  # 锁屏筛选 → OCR → VLM（一条命令跑完）
    python3 run.py --stage filter               # 只做锁屏筛选（默认删除 SSIM>0.48）
    python3 run.py --stage filter --filter-action dry-run   # 只预演，不动文件
    python3 run.py --stage ocr                  # 只做 OCR
    python3 run.py --stage vlm                  # 只做 VLM（要求 OCR 已全部完成）
    python3 run.py --stage validate             # 检查数据完整性
    python3 run.py --stage all --resume         # 断点续跑（默认行为）
    python3 run.py --stage all --force          # 强制重跑（先自动备份已有结果）
    python3 run.py --stage all --limit 3        # 只处理前 3 张（小规模验证）
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.scanner import scan_images, summarize  # noqa: E402
from src.utils import ensure_dir, format_duration  # noqa: E402
from tools.lock_filter import FilterReport, LockScreenFilter  # noqa: E402

LOGGER = logging.getLogger("run")


def setup_logging(settings: Settings, *, verbose: bool = False) -> Path:
    log_path = settings.path("paths.log")
    ensure_dir(log_path.parent)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    root.addHandler(console)
    return log_path


def check_environment(settings: Settings) -> int:
    """检查 Python 环境、远程 OCR / VLM 服务与数据目录。"""
    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Python      : {sys.version.split()[0]} ({platform.python_implementation()})")
    print(f"OS          : {platform.platform()}")
    print(f"Working dir : {Path.cwd()}")
    print(f"Config      : {settings.source or '内置默认值'}")

    packages = {}
    for name in ("PIL", "requests", "yaml", "rich"):
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "installed")
        except Exception:  # noqa: BLE001
            packages[name] = "MISSING"
    print("Packages    : " + ", ".join(f"{key}={value}" for key, value in packages.items()))
    print(
        "Concurrency : "
        f"OCR {settings.get('ocr.max_concurrency', 1)} 进程 / "
        f"VLM {settings.get('vlm.max_concurrency', 1)} 进程（各自请求同一服务地址）"
    )

    for key in ("paths.raw_img", "paths.ocr_result", "paths.vlm_result"):
        print(f"{key:<12}: {settings.path(key)}")

    status = 0
    try:
        from tools.ocr import OCRService

        ocr_cfg = settings.section("ocr")
        service = OCRService(
            ocr_cfg.get("endpoint"),
            timeout=float(ocr_cfg.get("timeout", 120)),
            max_retries=0,
            scale=float(ocr_cfg.get("scale", 1.0)),
        )
        health = service.health()
        model_info = health.get("model")
        if isinstance(model_info, dict):
            model_info = model_info.get("rec") or model_info.get("det") or model_info
        print(
            f"OCR service : {service.endpoint} status={health.get('status')} "
            f"ready={health.get('ready')} device={health.get('device')} model={model_info}"
        )
        if not health.get("ready", True):
            print("  ! OCR 服务未就绪（ready=false）")
            status = 1
    except Exception as exc:  # noqa: BLE001
        print(f"OCR service : 不可用 -> {exc}")
        status = 1

    try:
        from tools.vlm import VLMService

        vlm_cfg = settings.section("vlm")
        service = VLMService(
            vlm_cfg.get("endpoint"),
            vlm_cfg.get("model"),
            timeout=60,
            max_retries=0,
            scale=float(vlm_cfg.get("scale", 0.5)),
        )
        models = service.list_models()
        print(f"VLM service : {service.endpoint} 模型 {len(models)} 个")
        print(f"VLM model   : {service.model} -> " + ("已就绪" if service.model in models else "缺失"))
        if service.model not in models:
            status = 1
    except Exception as exc:  # noqa: BLE001
        print(f"VLM service : 不可用 -> {exc}")
        status = 1

    try:
        records = scan_images(settings.path("paths.raw_img"), recursive=bool(settings.get("pipeline.recursive", True)))
        print(f"Raw images  : {summarize(records)}")
    except Exception as exc:  # noqa: BLE001
        print(f"Raw images  : 扫描失败 -> {exc}")
        status = 1

    print("=" * 60)
    print("结论：" + ("环境检查通过，可以开始处理。" if status == 0 else "环境存在问题，请先修复上面的报错。"))
    return status


def run_filter_stage(settings: Settings, *, force_rescore: bool = False) -> FilterReport:
    """阶段 0：按 SSIM 把锁屏截图从图库中筛出。

    分数默认复用 ``filter.scores_csv`` 的历史结果，缺失时用 ``tools.ssim`` 补算；
    ``force_rescore=True`` 时忽略缓存全部重算。
    """
    cfg = settings.section("filter")
    action = str(cfg.get("action", "delete"))
    destination = settings.path("filter.destination") if action == "move" else None
    flt = LockScreenFilter(
        reference=settings.path("filter.reference"),
        raw_dir=settings.path("paths.raw_img"),
        threshold=float(cfg.get("threshold", 0.48)),
        action=action,
        destination=destination,
        scores_csv=settings.path("filter.scores_csv") if cfg.get("scores_csv") else None,
        reuse_scores=bool(cfg.get("reuse_scores", True)),
        report_path=settings.path("filter.report"),
        removed_csv=settings.path("filter.removed_csv"),
        scale=float(cfg.get("scale", 1.0)),
        jobs=int(cfg.get("jobs", 8)),
        window=int(cfg.get("window", 11)),
        sigma=float(cfg.get("sigma", 1.5)),
        color=bool(cfg.get("color", False)),
        recursive=bool(cfg.get("recursive", False)),
    )

    print("=" * 60)
    print("STAGE 0/3: LOCK SCREEN FILTER (SSIM)")
    print("=" * 60)
    print(f"参考截图：{flt.reference}")
    print(f"图库目录：{flt.raw_dir}")
    print(f"阈值    ：SSIM > {flt.threshold}（动作：{flt.action}）")

    counters = {"scored": 0, "removed": 0}

    def on_scored(result: dict) -> None:
        counters["scored"] += 1
        if counters["scored"] % 200 == 0:
            print(f"\r  打分 {counters['scored']} 张 ...", end="", flush=True)

    def on_removed(index: int, total: int, item: dict) -> None:
        if index % 200 == 0 or index == total:
            print(f"\r  处理 {index}/{total}（{100.0 * index / total:.1f}%）", end="", flush=True)

    report = flt.run(force_rescore=force_rescore, on_scored=on_scored, on_removed=on_removed)
    if counters["scored"] or counters["removed"]:
        print()

    verb = {"delete": "删除", "move": "移出", "dry-run": "预演"}[flt.action]
    print(f"  总数={report.total} 保留={report.kept} {verb}={report.removed} 失败={report.failed}")
    print(f"  分数来源：{report.scores_source or '（无）'}")
    if report.removed_items:
        print(f"  清单：{settings.path('filter.removed_csv')}")
    print(f"  报告：{settings.path('filter.report')}")
    print(f"  耗时：{format_duration(report.elapsed)}")
    return report


def check_services(settings: Settings, *, need_ocr: bool, need_vlm: bool) -> list[str]:
    """启动前轻量健康检查：服务不可用时立刻失败，避免整批任务卡在超时重试上。"""
    problems: list[str] = []
    if need_ocr:
        from tools.ocr import OCRService

        cfg = settings.section("ocr")
        try:
            service = OCRService(
                cfg.get("endpoint"),
                timeout=8,
                max_retries=0,
                scale=float(cfg.get("scale", 1.0)),
            )
            health = service.health()
            if not health.get("ready", True):
                problems.append(f"OCR 服务未就绪：{service.endpoint}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"OCR 服务不可用（{cfg.get('endpoint')}）：{exc}")
    if need_vlm:
        from tools.vlm import VLMService

        cfg = settings.section("vlm")
        try:
            service = VLMService(
                cfg.get("endpoint"),
                cfg.get("model"),
                timeout=10,
                max_retries=0,
                scale=float(cfg.get("scale", 0.5)),
            )
            if service.model not in service.list_models():
                problems.append(f"VLM 模型缺失：{service.model}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"VLM 服务不可用（{cfg.get('endpoint')}）：{exc}")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="截图锁屏筛选 + OCR + VLM 知识提取系统",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stage", choices=["all", "filter", "ocr", "vlm", "events", "validate"], default="all",
                        help="执行阶段：all=筛选+OCR+VLM，filter=仅筛锁屏，ocr=仅 OCR，vlm=仅 VLM，events=事件聚合（正式 SQLite 或原型片段），validate=检查数据完整性")
    parser.add_argument("--event-op",
                        choices=["ingest", "run", "resume", "rebuild", "review", "finalize", "export", "verify"],
                        default=None,
                        help="events 阶段正式操作：ingest=只导入预检，run=导入并运行，resume=续跑，rebuild=从流首重算新版本，review=提交复核，finalize=显式结束，export=重试导出，verify=一致性核验")
    parser.add_argument("--stream-id", default=None, help="events 正式模式的时间流 ID（每台设备一个）")
    parser.add_argument("--device-id", default=None, help="首次创建时间流时的设备 ID；省略时使用 stream_id")
    parser.add_argument("--input-manifest", default=None, help="events 导入清单 JSONL；与 --input-dir 二选一")
    parser.add_argument("--input-dir", default=None, help="按目录扫描截图并自动定位 OCR/描述；与 --input-manifest 二选一")
    parser.add_argument("--input-root", default=None, help="清单相对路径根目录及路径越界检查根")
    parser.add_argument("--batch-id", default=None, help="显式批次 ID；默认由清单哈希生成")
    parser.add_argument("--run-id", default=None, help="指定运行版本；省略时使用活动版本")
    parser.add_argument("--review-file", default=None, help="复核解决方案 JSON（review_id、state_version、action 等）")
    parser.add_argument("--allow-model-change", action="store_true",
                        help="显式确认模型替换：允许模型名称/身份变化后生成新版本")
    parser.add_argument("--no-continue", action="store_true", help="review 只解决复核项，不立即继续消费")
    parser.add_argument("--expect-final", action="store_true", help="verify 按最终完成版本要求全部不变量")
    parser.add_argument("--event-set", choices=["development","validation"], default="development", help="原型片段集（仅旧片段模式）")
    parser.add_argument("--clip", action="append", help="原型片段目录名（仅旧片段模式），可重复；默认所有固定片段")
    parser.add_argument("--config", default=None, help="配置文件路径（默认 config/config.yaml）")
    parser.add_argument("--check", action="store_true", help="只做环境与远程服务自检")
    parser.add_argument("--resume", action="store_true", help="断点续跑：跳过已有有效结果（默认开启）")
    parser.add_argument("--no-resume", action="store_true", help="关闭断点续跑，已完成的也会重新处理")
    parser.add_argument("--force", action="store_true", help="强制重新处理（覆盖前自动备份到 data/backup_*）")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 张图片（0 表示全部）")
    parser.add_argument("--jobs", type=int, default=None,
                        help="OCR/VLM 多进程并发数（覆盖 config 中的 ocr.max_concurrency / vlm.max_concurrency；1 表示串行）")
    parser.add_argument("--progress", choices=["auto", "bar", "log"], default=None, help="进度显示方式")
    parser.add_argument("--model", default=None, help="覆盖 VLM 模型名，例如 qwen3-vl-8b-local:latest")
    parser.add_argument("--ocr-endpoint", default=None, help="覆盖 OCR 服务地址")
    parser.add_argument("--vlm-endpoint", default=None, help="覆盖 VLM 服务地址")
    parser.add_argument("--vlm-scale", type=float, default=None, help="VLM 输入图片缩放比例，0.5=分辨率减半")
    parser.add_argument("--ocr-scale", type=float, default=None, help="OCR 输入图片缩放比例，1.0=原分辨率")
    parser.add_argument("--num-predict", type=int, default=None, help="VLM 单张最大生成 token 数")
    parser.add_argument("--filter-threshold", type=float, default=None, help="锁屏筛选阈值，SSIM 高于该值即剔除")
    parser.add_argument("--filter-action", choices=["delete", "move", "dry-run"], default=None,
                        help="筛出图片的处理方式：delete=删除，move=移到隔离目录，dry-run=只预演")
    parser.add_argument("--filter-destination", default=None, help="action=move 时的隔离目录")
    parser.add_argument("--ssim-scores", default=None, help="复用已有 SSIM 分数 CSV 的路径")
    parser.add_argument("--recompute-ssim", action="store_true", help="忽略已有分数，重新计算全部 SSIM")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="跳过 OCR/VLM 服务的启动前健康检查")
    parser.add_argument("--verbose", action="store_true", help="控制台输出 DEBUG/INFO 日志")
    return parser


def apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    overrides = {
        "ocr.endpoint": args.ocr_endpoint,
        "vlm.endpoint": args.vlm_endpoint,
        "vlm.model": args.model,
        "vlm.scale": args.vlm_scale,
        "ocr.scale": args.ocr_scale,
        "vlm.num_predict": args.num_predict,
        "pipeline.progress": args.progress,
        "filter.threshold": args.filter_threshold,
        "filter.action": args.filter_action,
        "filter.destination": args.filter_destination,
        "filter.scores_csv": args.ssim_scores,
    }
    for key, value in overrides.items():
        if value is not None:
            settings.set(key, value)
    if args.jobs is not None:
        jobs = max(1, int(args.jobs))
        settings.set("ocr.max_concurrency", jobs)
        settings.set("vlm.max_concurrency", jobs)
    return settings


def _formal_event_mode(args: argparse.Namespace) -> bool:
    """正式事件模式由新参数触发；仅有 --stage events/--clip 时保留原型片段语义。"""
    return bool(
        args.event_op
        or args.stream_id
        or args.input_manifest
        or args.input_dir
        or args.review_file
        or args.run_id
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.load(args.config)
    apply_overrides(settings, args)
    log_path = setup_logging(settings, verbose=args.verbose)
    formal_events = args.stage == "events" and _formal_event_mode(args)
    stream = sys.stderr if formal_events else sys.stdout
    print(f"配置文件：{settings.source or '内置默认值'}", file=stream)
    print(f"日志文件：{log_path}", file=stream)

    if args.check:
        return check_environment(settings)

    resume = True
    if args.no_resume:
        resume = False
    elif args.resume:
        resume = True
    else:
        resume = bool(settings.get("pipeline.resume", True))

    limit = args.limit or int(settings.get("pipeline.limit", 0) or 0)
    if args.force and resume:
        print("提示：--force 会重新处理，已有结果会先自动备份。")

    if not args.skip_preflight and args.stage in ("all", "ocr", "vlm"):
        problems = check_services(
            settings,
            need_ocr=args.stage in ("all", "ocr"),
            need_vlm=args.stage in ("all", "vlm"),
        )
        if problems:
            print("启动前检查未通过：", file=sys.stderr)
            for problem in problems:
                print(f"  ! {problem}", file=sys.stderr)
            print("请先恢复服务（可用 python run.py --check 定位），"
                  "或加 --skip-preflight 跳过检查。", file=sys.stderr)
            return 2

    if args.stage == "events":
        if formal_events:
            if args.clip:
                print("错误：--clip 属于原型片段模式，不能与 --stream-id/--input-manifest 等正式参数混用。",
                      file=sys.stderr)
                return 2
            if args.input_manifest and args.input_dir:
                print("错误：--input-manifest 与 --input-dir 只能二选一。", file=sys.stderr)
                return 2
            from tools.event_cli import run_event_cli

            return run_event_cli(settings, args)
        from tools.events import run_event_stage

        settings.select_event_set(args.event_set)
        run_event_stage(settings, args.clip, resume=resume and not args.force, limit=limit)
        from tools.event_summary_audit import publish_summaries
        publish_summaries(settings,args.clip,limit)
        return 0

    pipeline_reports: dict[str, object] = {}
    filter_report: FilterReport | None = None

    if args.stage in ("all", "filter"):
        filter_report = run_filter_stage(settings, force_rescore=args.recompute_ssim)

    if args.stage in ("all", "ocr", "vlm", "validate"):
        pipeline = Pipeline(settings)
        try:
            pipeline_reports = pipeline.run(
                stage="all" if args.stage == "all" else args.stage,
                resume=(False if args.force else resume),
                force=args.force,
                limit=limit,
            )
        except SystemExit as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 2

    print("")
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total_elapsed = 0.0
    if filter_report is not None:
        verb = {"delete": "删除", "move": "移出", "dry-run": "预演"}.get(filter_report.action, filter_report.action)
        print(f"{'filter':<16} 总数={filter_report.total:<6} 保留={filter_report.kept:<6} "
              f"{verb}={filter_report.removed:<6} 失败={filter_report.failed:<5} "
              f"耗时={format_duration(filter_report.elapsed)}")
        total_elapsed += filter_report.elapsed
    for name, report in pipeline_reports.items():
        print(f"{name:<16} 总数={report.total:<6} 成功={report.ok:<6} "
              f"失败={report.failed:<5} 跳过={report.skipped:<5} 耗时={format_duration(report.elapsed)}")
        total_elapsed += report.elapsed
        if name in ("ocr_validate", "final_validate") and report.problems:
            for problem in report.problems[:10]:
                print(f"  ! {problem}")
    print("-" * 60)
    print(f"总耗时：{format_duration(total_elapsed)}")
    if filter_report is not None:
        print(f"筛选报告：{settings.path('filter.report')}")
        print(f"删除清单：{settings.path('filter.removed_csv')}")
    print(f"OCR 结果：{settings.path('paths.ocr_result')}")
    print(f"VLM 结果：{settings.path('paths.vlm_result')}")
    print(f"状态记录：{settings.path('paths.manifest')}")
    print(f"日志：{log_path}")

    failed = sum(report.failed for key, report in pipeline_reports.items() if key in ("ocr", "vlm"))
    if filter_report is not None:
        failed += filter_report.failed
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
