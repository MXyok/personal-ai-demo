"""检索索引 CLI：构建、增量、重建和状态。

    .venv_retrieval/bin/python -m tools.retrieval_index --config config/config.yaml --once
    .venv_retrieval/bin/python -m tools.retrieval_index --config config/config.yaml --rebuild
    .venv_retrieval/bin/python -m tools.retrieval_index --config config/config.yaml --stats
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.config import RetrievalConfig  # noqa: E402
from retrieval.index import RetrievalIndex  # noqa: E402
from retrieval.source import SourceReader  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检索单元/向量索引")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--once", action="store_true", help="增量同步一次后退出")
    parser.add_argument("--rebuild", action="store_true", help="清空派生索引并重建")
    parser.add_argument("--stats", action="store_true", help="只输出索引状态")
    parser.add_argument("--watch", action="store_true", help="常驻轮询")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = RetrievalConfig.load(args.config)
    source = SourceReader(
        config.source_db,
        evidence_root=config.source_db.parent / "evidence",
        configured_device_id=config.default_device_id,
        configured_run_id=config.source_run_id,
    )
    index = RetrievalIndex(config, source)
    if args.stats:
        print(json.dumps(index.state(), ensure_ascii=False, indent=2))
        return 0
    if args.watch:
        index.wait_initial()
        index.start_watcher()
        print("索引轮询已启动；Ctrl-C 退出。")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0
    started = time.time()
    result = index.sync(force=True, rebuild=args.rebuild)
    payload = {
        "ok": True,
        "elapsed_seconds": round(time.time() - started, 2),
        "sync": result.public(),
        "snapshot": result.snapshot.public() if result.snapshot else None,
        "state": index.state(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if result.unit_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
