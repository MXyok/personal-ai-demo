#!/usr/bin/env bash
# 确保索引存在/增量同步；启动 Web 前可先执行本脚本。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/.venv_retrieval/bin/python" -m tools.retrieval_index \
  --config "${RETRIEVAL_CONFIG:-$ROOT/config/config.yaml}" "$@"
