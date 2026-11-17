"""v2 情景记忆测试辅助：临时配置、注入式假 LLM/Embedding、种子数据。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from episodic_memory.api import SchemaError, validate_json
from episodic_memory.config import PROJECT_ROOT, EpisodicConfig
from episodic_memory.storage import Repository
from episodic_memory.util import iso_at, now_iso, to_epoch

PROMPTS_DIR = PROJECT_ROOT / "prompts" / "episodic"


def make_config(root: Path, *, embedding_mode: str = "disabled",
                overrides: dict[str, Any] | None = None) -> EpisodicConfig:
    root.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "db": str(root / "episodic.sqlite3"),
        "screenshots_root": str(root / "raw_img"),
        "ocr_root": str(root / "ocr_result"),
        "description_root": str(root / "vlm_result"),
        "log": str(root / "logs/episodic.log"),
        "evaluation": {"output_dir": str(root / "reports")},
        "prompts_dir": str(PROMPTS_DIR),
        "device_id": "test-device",
        "timezone": "Asia/Shanghai",
        "embedding": {"mode": embedding_mode, "batch_size": 4},
        "llm": {"base_url": "http://127.0.0.1:1", "model": "fake", "max_retries": 0},
        "vision": {"base_url": "http://127.0.0.1:1", "model": "fake", "max_retries": 0},
    }
    if overrides:
        data = _deep_merge(data, overrides)
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump({"episodic": data}, allow_unicode=True), encoding="utf-8")
    return EpisodicConfig.load(path)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class FakeEmbedding:
    """8 维确定性向量：相同文本更相近，便于测试语义通道。"""

    mode = "fake"
    identity = "fake-embedding-v1"
    dimension = 8
    available = True
    error = ""

    def state(self) -> dict[str, Any]:
        return {"mode": "fake", "available": True, "dim": 8, "error": ""}

    def _vector(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(str(text).encode("utf-8")).digest()
        raw = np.frombuffer(digest[:32], dtype=np.uint8).astype("float32")
        # 分桶到 8 维，使共享词更多的文本向量更接近。
        return raw.reshape(8, 4).mean(axis=1)

    def encode_documents(self, texts):
        if not texts:
            return None
        return np.vstack([self._vector(text) for text in texts])

    def encode_query(self, text):
        return self._vector(text)


class FakeLLM:
    """按 stage 返回脚本化 JSON；callable 可读取 user prompt 动态构造。"""

    model = "fake-llm"

    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.responses = dict(responses or {})
        self.calls: list[dict[str, Any]] = []
        self.audit = None

    def complete_json(self, system: str, user: str, *, schema: dict[str, Any], stage: str,
                      num_predict: int | None = None,
                      validator: Callable[[Any], list[str]] | None = None,
                      ) -> tuple[Any, dict[str, Any]]:
        self.calls.append({"stage": stage, "user": user})
        value = self.responses.get(stage)
        if callable(value):
            value = value(user)
        if isinstance(value, list):
            if not value:
                raise SchemaError(f"{stage} 脚本已用尽")
            value = value.pop(0)
        if value is None:
            raise SchemaError(f"{stage} 没有脚本化响应")
        if isinstance(value, Exception):
            raise value
        errors = validate_json(value, schema)
        if errors:
            raise SchemaError("；".join(errors))
        if self.audit is not None:
            self.audit(stage=stage, model=self.model,
                       prompt_sha=hashlib.sha256(user.encode("utf-8")).hexdigest(),
                       response=json.dumps(value, ensure_ascii=False), parsed_ok=True,
                       error="", elapsed_ms=1.0)
        return value, {"attempts": 1, "elapsed_ms": 1.0, "model": self.model}

    def text(self, system: str, user: str, *, stage: str = "text",
             num_predict: int | None = None) -> str:
        self.calls.append({"stage": stage, "user": user})
        return "fake text"

    def stages(self) -> list[str]:
        return [call["stage"] for call in self.calls]


def seed_shot(repo: Repository, *, epoch: float, summary: str,
              app: str = "WeChat", activity: str = "browsing",
              entities: tuple[str, ...] = (), topics: tuple[str, ...] = (),
              screenshot_id: str | None = None, rel_path: str | None = None,
              app_name_norm: bool = True) -> str:
    sid = screenshot_id or f"s-{int(epoch):x}{abs(hash(summary)) % 997:03d}"
    rel = rel_path or f"{int(epoch)}.jpg"
    repo.upsert_screenshot({
        "screenshot_id": sid,
        "sha256": hashlib.sha256(f"{sid}:{epoch}".encode()).hexdigest(),
        "image_path": f"/tmp/{rel}",
        "rel_path": rel,
        "captured_at": iso_at(epoch),
        "captured_epoch": epoch,
        "device_id": "test-device",
        "source": "test",
        "status": "COMPLETED",
    })
    entity_items = [{"name": name, "norm": name.lower(),
                     "kind": "organization" if "公司" in name else "entity"}
                    for name in entities]
    repo.save_understanding({
        "screenshot_id": sid, "app_name": app,
        "activity_type": activity, "activity_description": summary,
        "topics": list(topics), "entities": entity_items,
        "content_summary": summary, "visible_text": summary,
        "visual_description": "", "confidence": 0.8,
        "model": "test", "prompt_version": "test", "source": "test",
    })
    return sid


def answer_from_prompt(user: str) -> dict[str, Any]:
    markers = re.findall(r"\[S:([0-9a-f]{6})\]", user)
    marker = markers[0] if markers else "000000"
    return {"answer": f"你查看了相关页面 [S:{marker}]。",
            "cited_screenshot_ids": [], "caveats": []}
