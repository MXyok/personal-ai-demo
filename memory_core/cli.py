"""分层记忆的维护和离线评估命令。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser("layered", help="分层证据、会话和画像维护")
    actions = parser.add_subparsers(dest="layered_action", required=True)
    sync = actions.add_parser("sync", help="同步当前正式事件，更新分层记忆")
    sync.add_argument("--model", action="store_true", default=None, help="使用现有模型调度")
    sync.add_argument("--data-dir", help="覆盖派生库目录")
    replay = actions.add_parser("reanalyze", help="用模型重新归纳近期事件窗口")
    replay.add_argument("--limit", type=int, default=24)
    context = actions.add_parser("context", help="显示当前分层上下文")
    context.add_argument("--anchor", choices=["realtime", "latest_event"], default="realtime")
    cursor = actions.add_parser("events", help="读取事件证据游标")
    cursor.add_argument("--after", type=int, default=0)
    cursor.add_argument("--limit", type=int, default=100)
    locate = actions.add_parser("lookup", help="依据正式帧 ID 读取证据映射")
    locate.add_argument("frame_id")
    evaluate = actions.add_parser("profile-eval", help="使用冻结预测器进行滚动离线评估")
    evaluate.add_argument("--cutoff-every", type=int, default=10)
    proactive = actions.add_parser("proactive-eval", help="对带用户需求标签的主动介入数据计算四象限指标")
    proactive.add_argument("cases")
    export = actions.add_parser("grpo-export", help="导出严格按时间切分的画像训练数据")
    export.add_argument("output")


def run(args: argparse.Namespace) -> int:
    from memory_core.service import LayeredMemory
    from retrieval.source import SourceUnavailable

    action = args.layered_action
    if action == "proactive-eval":
        from proactive.service import evaluate, load_cases

        path = Path(args.cases)
        try:
            rows = load_cases(path.read_text(encoding="utf-8-sig"), jsonl=path.suffix.lower() == ".jsonl")
        except (OSError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps(evaluate(rows), ensure_ascii=False, indent=2))
        return 0
    service = LayeredMemory(args.config, data_dir=getattr(args, "data_dir", None))
    try:
        if action == "sync":
            output = service.refresh(use_model=args.model, observe=False)
        elif action == "reanalyze":
            output = service.reanalyze(limit=args.limit)
        elif action == "context":
            output = service.context(anchor=args.anchor)
        elif action == "events":
            output = service.bridge().events(after=max(0, args.after), limit=max(1, min(1000, args.limit)))
        elif action == "lookup":
            output = service.bridge().lookup(args.frame_id)
        elif action == "profile-eval":
            from user_profile.predictor_eval import FrozenPredictor, rolling_evaluate

            output = rolling_evaluate(
                service.history(), predictor=FrozenPredictor(service.model("profile_predictor")),
                cutoff_every=max(1, args.cutoff_every),
            )
        else:
            from user_profile.grpo_export import export_jsonl

            output = {"exported": export_jsonl(service.history(), args.output)}
        print(json.dumps(output, ensure_ascii=False, indent=2, default=str))
        return 0
    except (OSError, ValueError, SourceUnavailable) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 1
    finally:
        service.close()
