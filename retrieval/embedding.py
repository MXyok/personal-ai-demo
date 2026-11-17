"""Qwen/Qwen3-Embedding-0.6B 本地离线编码。

模型权重由 ``tools/fetch_embedding.py`` 从 ModelScope 下载到配置的绝对目录，
运行时只从该目录加载：

* 设置 ``HF_HUB_OFFLINE=1`` / ``TRANSFORMERS_OFFLINE=1``；
* ``local_files_only=True``，绝不把仓库 ID 交给会隐式联网的加载器；
* 模型不可用时 ``available=False``，调用方只能退化为词项检索并明确显示，
  **不得**用随机向量或伪模型结果冒充语义结果。

Qwen3-Embedding 使用 last-token pooling；查询侧加固定 instruct 前缀，文档侧不加。
向量统一 L2 归一化，检索使用点积。
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

from retrieval.config import RetrievalConfig  # noqa: E402
from retrieval.tokenize import TOKENIZER_VERSION  # noqa: E402

DEFAULT_DIM = 1024


class EmbeddingUnavailable(RuntimeError):
    """模型不可用；不允许用替身向量继续语义检索。"""


class EmbeddingService:
    """线程安全的本地 embedding 服务（进程内单例）。"""

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.model_path = config.embedding_model_path
        self.model_id = str(config.embedding.get("model") or "Qwen/Qwen3-Embedding-0.6B")
        self.device = str(config.embedding.get("device") or "cpu")
        self._requested_device = self.device
        self.dtype_name = str(config.embedding.get("dtype") or "float32")
        self.max_length = int(config.embedding.get("max_length", 512))
        self.batch_size = int(config.embedding.get("batch_size", 8))
        self.query_instruction = str(
            config.embedding.get("query_instruction")
            or "Given a user's question, retrieve screenshots and behavior records that answer it."
        )
        self.local_files_only = bool(config.embedding.get("local_files_only", True))
        self._lock = threading.RLock()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._dim = DEFAULT_DIM
        self._revision = ""
        self._loaded_at = ""
        self._error: str | None = None
        self._manifest: dict[str, Any] = {}
        self._load_manifest()

    # ------------------------------------------------------------------ 元数据
    def _load_manifest(self) -> None:
        manifest_path = self.model_path / "download_manifest.json"
        if manifest_path.is_file():
            try:
                self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._manifest = {}
        self._revision = str(
            self.config.embedding.get("revision")
            or self._manifest.get("resolved_commit")
            or self._manifest.get("revision")
            or ""
        )
        dim = self._manifest.get("dimension")
        if isinstance(dim, int) and dim > 0:
            self._dim = dim

    def identity(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "revision": self._revision,
            "dimension": self._dim,
            "normalize": "l2",
            "pooling": "last_token",
            "query_instruction": self.query_instruction,
            "max_length": self.max_length,
            "dtype": self.dtype_name,
            "device": self.device,
            "requested_device": self._requested_device,
            "tokenizer": TOKENIZER_VERSION,
            "model_path": str(self.model_path),
            "source": "modelscope",
            "local_files_only": self.local_files_only,
        }

    def identity_id(self) -> str:
        ident = self.identity()
        return (
            f"{ident['model']}@{ident['revision'] or 'unknown'}|dim={ident['dimension']}"
            f"|norm=l2|pool=last|{ident['tokenizer']}|maxlen={ident['max_length']}"
        )

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def dimension(self) -> int:
        return self._dim

    def state(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "error": self._error,
            "loaded_at": self._loaded_at,
            "model_path": str(self.model_path),
            "dimension": self._dim,
            "revision": self._revision,
            "identity": self.identity_id(),
            "load_seconds": self._manifest.get("load_seconds"),
            "device": self.device,
            "requested_device": self._requested_device,
        }

    # ------------------------------------------------------------------ 加载
    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self._load()

    def _load(self) -> None:
        import time

        started = time.perf_counter()
        if not self.model_path.is_dir():
            self._error = f"本地模型目录不存在：{self.model_path}（先运行 tools/fetch_embedding.py）"
            raise EmbeddingUnavailable(self._error)
        required = ["config.json", "tokenizer_config.json"]
        missing = [name for name in required if not (self.model_path / name).is_file()]
        if missing:
            self._error = f"本地模型目录缺少文件：{', '.join(missing)}"
            raise EmbeddingUnavailable(self._error)
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # noqa: BLE001
            self._error = f"transformers/torch 不可用：{exc}"
            raise EmbeddingUnavailable(self._error) from exc

        torch.set_num_threads(max(1, min(16, os.cpu_count() or 4)))
        dtype = torch.float32
        if self.dtype_name in {"float16", "fp16"}:
            dtype = torch.float16
        elif self.dtype_name in {"bfloat16", "bf16"}:
            dtype = torch.bfloat16
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=self.local_files_only,
                trust_remote_code=False,
            )
            tokenizer.padding_side = "left"
            model = AutoModel.from_pretrained(
                str(self.model_path),
                local_files_only=self.local_files_only,
                trust_remote_code=False,
                dtype=dtype,
            )
            model.eval()
            if self.device.startswith("cuda") and not torch.cuda.is_available():
                # 配置要求 GPU 但当前环境不可用时明确降级到 CPU；不伪报 GPU。
                self.device = "cpu"
            if self.device not in {"cpu", ""}:
                model.to(self.device)
        except Exception as exc:  # noqa: BLE001
            self._error = f"加载本地 Qwen3-Embedding 失败（未联网下载）：{exc}"
            raise EmbeddingUnavailable(self._error) from exc

        dim = int(getattr(model.config, "hidden_size", DEFAULT_DIM))
        self._dim = dim
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._loaded_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._error = None
        self._manifest["load_seconds"] = round(time.perf_counter() - started, 2)

    # ------------------------------------------------------------------ 编码
    def _encode(self, texts: Sequence[str], *, prefix: str = "") -> np.ndarray:
        self.ensure_loaded()
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model
        assert torch is not None and tokenizer is not None and model is not None
        values = [(prefix + text) if prefix else text for text in texts]
        vectors: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                batch = values[start:start + self.batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                if self.device not in {"cpu", ""}:
                    encoded = {key: value.to(self.device) for key, value in encoded.items()}
                output = model(**encoded)
                hidden = output.last_hidden_state
                # left padding：最后一个位置始终是真实 token。
                pooled = hidden[:, -1]
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
                vectors.append(pooled.cpu().numpy().astype(np.float32))
        if not vectors:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack(vectors)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return self._encode(list(texts))

    def encode_query(self, question: str) -> np.ndarray:
        prefix = f"Instruct: {self.query_instruction}\nQuery: "
        return self._encode([question], prefix=prefix)[0]


_global: EmbeddingService | None = None
_global_lock = threading.Lock()


def get_embedding_service(config: RetrievalConfig) -> EmbeddingService:
    global _global
    with _global_lock:
        if _global is None or _global.model_path != config.embedding_model_path:
            _global = EmbeddingService(config)
        return _global


__all__ = ["EmbeddingService", "EmbeddingUnavailable", "get_embedding_service"]
