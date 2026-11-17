"""从 ModelScope 下载 Qwen/Qwen3-Embedding-0.6B 并记录可复核身份。

* 使用官方 SDK ``snapshot_download``，默认本地目录 ``models/Qwen3-Embedding-0.6B``；
* 下载前查询 ModelScope 仓库文件 API，记录每个文件的提交 Revision；
* 下载后计算每个文件的 SHA-256，并写 ``download_manifest.json``；
* 不自动切换 Hugging Face/镜像；失败即失败。

运行::

    .venv_retrieval/bin/python -m tools.fetch_embedding \
        --config config/config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
API_BASE = f"https://www.modelscope.cn/api/v1/models/{MODEL_ID}"
WEIGHT_FILES = ("config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json",
                "vocab.json", "merges.txt", "generation_config.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_file_metadata(revision: str) -> list[dict[str, Any]]:
    import requests

    response = requests.get(f"{API_BASE}/repo/files", params={"Revision": revision}, timeout=60)
    response.raise_for_status()
    data = response.json()
    if not data.get("Success"):
        raise RuntimeError(f"ModelScope 文件 API 失败：{data}")
    return list((data.get("Data") or {}).get("Files") or [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ModelScope 下载 Qwen3-Embedding-0.6B")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default="master")
    parser.add_argument("--local-dir", default=None)
    args = parser.parse_args(argv)
    from retrieval.config import RetrievalConfig

    config = RetrievalConfig.load(args.config)
    local_dir = Path(args.local_dir).resolve() if args.local_dir else config.embedding_model_path
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"ModelScope 模型：{args.model_id}")
    print(f"本地目录     ：{local_dir}")
    print(f"请求 revision：{args.revision}")

    metadata = fetch_file_metadata(args.revision)
    by_name = {item.get("Path"): item for item in metadata}
    print(f"文件 API     ：{len(metadata)} 个条目")

    import modelscope
    from modelscope import snapshot_download

    started = time.time()
    downloaded = snapshot_download(
        model_id=args.model_id,
        local_dir=str(local_dir),
        revision=args.revision,
    )
    elapsed = time.time() - started
    print(f"下载完成     ：{downloaded}（{elapsed:.1f}s）")

    files: list[dict[str, Any]] = []
    for path in sorted(local_dir.rglob("*")):
        if not path.is_file() or path.name == "download_manifest.json":
            continue
        if ".cache" in path.parts or path.name.startswith("."):
            continue
        rel = str(path.relative_to(local_dir))
        info = by_name.get(rel, {})
        item = {
            "path": rel,
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
            "modelscope_revision": info.get("Revision") or "",
            "modelscope_sha256": info.get("Sha256") or "",
            "committed_at": info.get("CommittedDate"),
            "commit_message": (info.get("CommitMessage") or "")[:300],
        }
        files.append(item)
        print(f"  {rel:<28} {item['size']:>12}  {item['sha256'][:16]}…  {item['modelscope_revision'][:10]}")

    weight_items = [item for item in files if item["path"] in WEIGHT_FILES]
    commit_counter = Counter(item["modelscope_revision"] for item in weight_items if item["modelscope_revision"])
    resolved_commit = commit_counter.most_common(1)[0][0] if commit_counter else ""
    all_commits = sorted({item["modelscope_revision"] for item in files if item["modelscope_revision"]})

    config_json: dict[str, Any] = {}
    if (local_dir / "config.json").is_file():
        config_json = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    dimension = int(config_json.get("hidden_size") or config_json.get("dim") or 1024)

    manifest = {
        "model_id": args.model_id,
        "source": "modelscope",
        "model_page": f"https://www.modelscope.cn/models/{args.model_id}",
        "api_base": API_BASE,
        "local_dir": str(local_dir),
        "requested_revision": args.revision,
        "resolved_commit": resolved_commit,
        "resolved_commits": all_commits,
        "resolved_commit_note": (
            "resolved_commit 取权重/配置/tokenizer 文件在 ModelScope 文件 API 中的共同提交 SHA；"
            "README 等文件可能来自更新提交，逐文件 revision 见 files。"
        ),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "download_seconds": round(elapsed, 1),
        "sdk": {"modelscope": modelscope.__version__, "python": sys.version.split()[0]},
        "dimension": dimension,
        "normalize": "l2",
        "pooling": "last_token",
        "files": files,
        "total_bytes": sum(item["size"] for item in files),
    }
    manifest_path = local_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n提交身份     ：{resolved_commit or '（无法解析）'}")
    print(f"维度         ：{dimension}")
    print(f"清单         ：{manifest_path}")
    if not resolved_commit:
        print("警告：未能解析提交 SHA，不能声称已固定版本。", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
