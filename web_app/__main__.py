"""``python -m web_app --config config/config.yaml --host 0.0.0.0 --port 8765``"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用户近期行为检索与问答 Web")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()

    # 保留启动时的监听地址，切换数据源时重新创建应用。
    from retrieval.config import RetrievalConfig

    config = RetrievalConfig.load(config_path)
    host = args.host or str(config.web.get("host") or "0.0.0.0")
    port = int(args.port or config.web.get("port") or 8765)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    import uvicorn

    from web_app.source_controls import SourceControls

    app_module = None
    while True:
        controls = SourceControls(config_path)
        effective = controls.effective_config()
        os.environ["RETRIEVAL_CONFIG"] = str(effective)
        if app_module is None:
            from web_app import app as app_module

            application = app_module.app
        else:
            application = app_module.create_app(effective)
        application.state.main_port = port
        server = uvicorn.Server(uvicorn.Config(
            application, host=host, port=port, log_level=args.log_level, timeout_graceful_shutdown=10,
        ))

        def request_restart() -> None:
            server.should_exit = True

        controls.register(application, request_restart)
        server.run()
        if not controls.restart_pending or server.force_exit:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
