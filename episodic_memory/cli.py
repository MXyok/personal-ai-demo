"""统一命令行入口：接入、理解、索引、检索、事件与演示。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from episodic_memory.config import EpisodicConfig
from episodic_memory.orchestration import AskResult, Orchestrator
from episodic_memory.util import format_ts, now_iso

DEMO_QUESTIONS = [
    "我之前对机器人公司 EmboMiX 的调研过程是什么？",
    "2026-11-10 上午我做了什么？",
    "2026-11-10 我主要在忙什么？",
    "我在微信里和谁聊过华为相关的事情，后来又做了什么？",
]


def setup_logging(config: EpisodicConfig, verbose: bool = False) -> Path:
    log_path = config.path("log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(file_handler)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    root.addHandler(console)
    return log_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="v2 情景记忆：多索引 + 多轮迭代检索 + 事件动态重建",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--verbose", action="store_true", help="控制台输出 INFO 日志")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="初始化数据库")
    sub.add_parser("status", help="查看接入/索引/调用状态")

    ingest = sub.add_parser("ingest", help="接入截图归档（可复用已有 OCR/VLM 结果）")
    ingest.add_argument("--limit", type=int, default=0, help="最多新增 N 张（0=全部）")
    ingest.add_argument("--since", default=None, help="只接入该时间之后的截图（ISO）")
    ingest.add_argument("--manifest", default=None, help="JSONL 清单（screenshot_id/timestamp/image_path）")
    ingest.add_argument("--structure", type=int, default=0,
                        help="接入后对 N 张存量描述调用 LLM 结构化（0=不做）")

    understand = sub.add_parser("understand", help="对缺少语义记录的截图调用 VLM")
    understand.add_argument("--limit", type=int, default=0, help="最多处理 N 张")

    structure = sub.add_parser("structure", help="对已有描述做 LLM 结构化")
    structure.add_argument("--limit", type=int, default=0, help="最多处理 N 张")
    structure.add_argument("--since", default=None, help="只处理该时间之后（ISO）")

    index = sub.add_parser("index", help="构建/补齐多索引")
    index.add_argument("--rebuild", action="store_true", help="清空并重建全部派生索引")
    index.add_argument("--no-vectors", action="store_true", help="只建关键词/实体/时间索引")
    index.add_argument("--limit", type=int, default=0, help="重建时最多处理 N 张（调试）")

    ask = sub.add_parser("ask", help="提问：多轮检索 → 事件重建 → 回答")
    ask.add_argument("question", help="自然语言问题")
    ask.add_argument("--max-rounds", type=int, default=0, help="最多检索轮数（0=配置值）")
    ask.add_argument("--start", default=None, help="时间范围起点（ISO）")
    ask.add_argument("--end", default=None, help="时间范围终点（ISO）")
    ask.add_argument("--json", action="store_true", dest="as_json", help="输出完整 JSON")

    run = sub.add_parser("run", help="端到端：接入 → 索引 → 提问")
    run.add_argument("question", help="自然语言问题")
    run.add_argument("--limit", type=int, default=0, help="最多接入 N 张截图（0=全部）")
    run.add_argument("--max-rounds", type=int, default=0)
    run.add_argument("--json", action="store_true", dest="as_json")

    web = sub.add_parser("web", help="启动网页端（提问、事件时间线、证据截图）")
    web.add_argument("--host", default=None, help="监听地址（默认取配置 web.host）")
    web.add_argument("--port", type=int, default=None, help="端口（默认取配置 web.port）")
    web.add_argument("--sync-formal", action="store_true", help="启动时按需同步正式事件投影")
    web.add_argument("--no-warmup", action="store_true", help="启动时不预热向量模型")

    watch = sub.add_parser("watch", help="持续轮询新截图并增量接入/索引（Ctrl-C 退出）")
    watch.add_argument("--interval", type=float, default=30.0, help="轮询间隔秒数")

    demo = sub.add_parser("demo", help="运行演示问题并生成报告")
    demo.add_argument("--limit", type=int, default=0, help="最多接入 N 张截图（0=全部）")
    demo.add_argument("--max-rounds", type=int, default=0)
    demo.add_argument("--question", action="append", default=None, help="自定义问题，可重复")
    demo.add_argument("--out", default=None, help="报告输出目录")
    demo.add_argument("--skip-ingest", action="store_true", help="跳过接入与索引构建")

    evaluate = sub.add_parser("evaluate", help="按人工用例批跑并计算 Recall@K / Precision@K")
    evaluate.add_argument("--cases", required=True, help="用例 JSON：问题 + 期望截图 ID/关键词")
    evaluate.add_argument("--top-k", type=int, default=20)
    evaluate.add_argument("--out", default=None, help="结果 JSON 输出路径")
    evaluate.add_argument("--max-rounds", type=int, default=0)

    revise = sub.add_parser("revise", help="修订已固化事件（保留修订历史）")
    revise.add_argument("--event-id", required=True)
    revise.add_argument("--title", default=None)
    revise.add_argument("--summary", default=None)
    revise.add_argument("--confidence", type=float, default=None)
    revise.add_argument("--reason", default="")

    events = sub.add_parser("events", help="检索已固化的长期事件")
    events.add_argument("query")
    events.add_argument("--top-k", type=int, default=10)

    search = sub.add_parser("search", help="直接查看某个查询在各索引的命中")
    search.add_argument("query", help="检索词")
    search.add_argument("--top-k", type=int, default=10)

    from memory_core.cli import add_parser

    add_parser(sub)
    return parser


def _time_range(args: argparse.Namespace) -> dict[str, str] | None:
    start = getattr(args, "start", None)
    end = getattr(args, "end", None)
    if not start or not end:
        return None
    return {"start": start, "end": end}


def _print_result(result: AskResult) -> None:
    print("=" * 70)
    print(f"问题：{result.question}")
    print("=" * 70)
    print(result.answer)
    print()
    print(f"是否充分：{'是' if result.sufficient else '否'}")
    print(f"轮次：{len(result.rounds)}；证据：{len(result.hits)}；"
          f"耗时：{result.elapsed_s:.1f}s；调用：{result.calls.get('calls')} 次")
    if result.gaps:
        print("缺失：" + "；".join(result.gaps))
    for event in result.events:
        print(f"\n[{format_ts(event['start_epoch'], None)} ~ "
              f"{format_ts(event['end_epoch'], None)}] {event['title']}")
        print(f"  {event['summary']}")
    for record in result.rounds:
        print(f"\n第 {record.round_no} 轮：新增 {record.stats.get('new')}，"
              f"扩展 {record.stats.get('expanded')}，累计 {record.stats.get('total')}")
        for spec in record.queries:
            print(f"  - {spec.query} [{','.join(spec.indexes)}]")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "layered":
        from memory_core.cli import run

        return run(args)
    config = EpisodicConfig.load(args.config)
    log_path = setup_logging(config, verbose=args.verbose)
    print(f"配置：{config.settings.source or '默认'}")
    print(f"日志：{log_path}")
    if args.command == "web":
        from episodic_memory.web import serve

        if args.sync_formal:
            from memory_core.episodic_sync import sync_confirmed
            from memory_core.service import LayeredMemory

            memory = LayeredMemory(args.config)
            try:
                sync_confirmed(memory.source.load_current(), memory.source, config)
            finally:
                memory.close()
        serve(config, args.host, args.port, warmup=not args.no_warmup)
        return 0

    orchestrator = Orchestrator(config)
    started = time.perf_counter()
    try:
        if args.command == "init":
            print(f"数据库已初始化：{config.db_path}")
            return 0

        if args.command == "status":
            print(json.dumps(orchestrator.status(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "ingest":
            stats = orchestrator.ingestor.ingest(
                limit=args.limit, since=args.since, manifest=args.manifest,
                understanding=orchestrator.understanding,
                progress=lambda counters: print(f"  已接入 {counters['inserted']} 张…"),
            )
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            if args.structure:
                summary = orchestrator.understanding.structure_existing(limit=args.structure)
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            print("下一步：python em.py index --rebuild")
            return 0

        if args.command == "understand":
            stats = orchestrator.understanding.build_pending(
                limit=args.limit,
                progress=lambda index, total, counters:
                print(f"  理解 {index}/{total} 完成={counters['completed']} 失败={counters['failed']}"),
            )
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            return 0

        if args.command == "structure":
            summary = orchestrator.understanding.structure_existing(
                limit=args.limit, since=args.since)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        if args.command == "index":
            if args.rebuild:
                stats = orchestrator.index.rebuild(include_vectors=not args.no_vectors,
                                                   limit=args.limit,
                                                   progress=lambda done, total:
                                                   print(f"  向量 {done}/{total}…"))
            else:
                stats = orchestrator.index.sync(include_vectors=not args.no_vectors)
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            return 0

        if args.command == "ask":
            result = orchestrator.ask(args.question, max_rounds=args.max_rounds or None,
                                      time_range=_time_range(args))
            if args.as_json:
                print(json.dumps(result.public(), ensure_ascii=False, indent=2))
            else:
                _print_result(result)
            return 0

        if args.command == "run":
            status = orchestrator.ensure_ready(limit=args.limit, build_vectors=True)
            print(json.dumps({"status": status}, ensure_ascii=False, indent=2))
            result = orchestrator.ask(args.question, max_rounds=args.max_rounds or None)
            if args.as_json:
                print(json.dumps(result.public(), ensure_ascii=False, indent=2))
            else:
                _print_result(result)
            return 0

        if args.command == "watch":
            layered = orchestrator.layered
            formal = layered.microbatch if layered is not None else None

            print(f"开始轮询 {config.screenshots_root}（每 {args.interval}s）…")
            try:
                while True:
                    stats = orchestrator.ingestor.ingest(
                        understanding=orchestrator.understanding)
                    if stats["inserted"]:
                        sync = orchestrator.index.sync(include_vectors=False)
                        print(f"新增 {stats['inserted']}，索引补齐 {sync}")
                    if formal is not None:
                        try:
                            processed = formal.step()
                            if processed:
                                print(f"正式事件处理 {processed} 帧")
                        except Exception as exc:
                            logging.warning("正式事件微批失败 (%s)", type(exc).__name__)
                    if layered is not None:
                        try:
                            layered.refresh()
                        except Exception as exc:
                            logging.warning("分层记忆刷新失败 (%s)", type(exc).__name__)
                    time.sleep(max(2.0, args.interval))
            except KeyboardInterrupt:
                print("已停止轮询")
            return 0

        if args.command == "demo":
            if not args.skip_ingest:
                status = orchestrator.ensure_ready(limit=args.limit, build_vectors=True)
                print(f"索引状态：{json.dumps(status['index'], ensure_ascii=False)}")
            questions = args.question or DEMO_QUESTIONS
            results = []
            for question in questions:
                print(f"\n>>> {question}")
                results.append(orchestrator.ask(question, max_rounds=args.max_rounds or None))
            paths = orchestrator.write_reports(results, args.out)
            print("\n报告：")
            for name, path in paths.items():
                print(f"  {name}: {path}")
            print(f"总耗时：{time.perf_counter() - started:.1f}s")
            return 0

        if args.command == "evaluate":
            import json as _json

            from episodic_memory.evaluation import evaluate_cases, write_evaluation

            raw = _json.loads(Path(args.cases).read_text(encoding="utf-8"))
            cases = raw.get("cases") if isinstance(raw, dict) else raw
            summary = evaluate_cases(orchestrator, cases or [], top_k=args.top_k,
                                     max_rounds=args.max_rounds or None)
            target = args.out or str(config.path("evaluation.output_dir") / "evaluation.json")
            path = write_evaluation(summary, target)
            printable = {key: value for key, value in summary.items() if key != "rows"}
            print(_json.dumps(printable, ensure_ascii=False, indent=2))
            print(f"明细：{path}")
            return 0

        if args.command == "revise":
            updated = orchestrator.memory.revise(
                args.event_id, title=args.title, summary=args.summary,
                confidence=args.confidence, reason=args.reason)
            if updated is None:
                print("事件不存在", file=sys.stderr)
                return 2
            print(json.dumps({"event_id": updated["event_id"], "title": updated["title"],
                              "summary": updated["summary"], "confidence": updated["confidence"],
                              "revisions": len((updated.get("meta") or {}).get("revisions") or [])},
                             ensure_ascii=False, indent=2))
            return 0

        if args.command == "events":
            stored = orchestrator.memory.search(args.query, top_k=args.top_k)
            for event in stored:
                print(f"{event['start_time'][:19]}  {event['title']}  "
                      f"（置信度 {event['confidence']:.2f}，得分 {event['search_score']:.3f}）")
                print(f"  {event['summary'][:160]}")
            if not stored:
                print("没有匹配的长期事件")
            return 0

        if args.command == "search":
            hits = orchestrator.index.search_semantic(args.query, top_k=args.top_k)
            keyword = orchestrator.index.ssearch_keyword(args.query, top_k=args.top_k)
            fused = orchestrator.index.fuse([hits, keyword])
            for item in fused[: args.top_k]:
                shot = orchestrator.repo.get_screenshot(item["screenshot_id"])
                understanding = orchestrator.repo.get_understanding(item["screenshot_id"]) or {}
                print(f"{item['score']:.4f} {', '.join(item['channels']):<24}"
                      f" {format_ts(float(shot['captured_epoch']), None) if shot else '?'}"
                      f" {understanding.get('app_name') or '':<12}"
                      f" {understanding.get('content_summary', '')[:80]}")
            return 0
    finally:
        orchestrator.close()

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
