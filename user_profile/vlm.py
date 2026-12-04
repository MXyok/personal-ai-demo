"""指定 VLM（qwen3-vl-8b-local:latest）的画像辅助调用。

只通过共享调度服务调用；用于概念命名、意图结论草稿和关键证据核验。所有输出
都经过后端校验，模型失败只改变任务/核验状态，不改变用户意图阶段，也不伪造
“有支持”。每次核验最多两张截图。
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from user_profile.config import ProfileConfig
from retrieval.config import RetrievalConfig
from retrieval.media import encode_for_vlm
from retrieval.scheduler_client import SchedulerClient, SchedulerError
from retrieval.source import SourceReader


def _load_json(text: str) -> Any:
    body = (text or "").strip()
    body = re.sub(r"^```(?:json)?\s*", "", body)
    body = re.sub(r"\s*```$", "", body)
    try:
        return json.loads(body)
    except ValueError:
        pass
    # 容错：截取第一个 { 到最后一个 }。
    start, end = body.find("{"), body.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(body[start:end + 1])
        except ValueError:
            return None
    return None


class ProfileVLM:
    def __init__(
        self,
        config: ProfileConfig,
        retrieval: RetrievalConfig,
        source: SourceReader,
        scheduler: SchedulerClient | None = None,
    ) -> None:
        self.config = config
        self.retrieval = retrieval
        self.source = source
        self.scheduler = scheduler or SchedulerClient(
            retrieval.scheduler_url, timeout=max(120.0, config.verification_timeout_seconds + 30)
        )
        self.feature_prompt = _read(config.feature_prompt_path)
        self.intent_prompt = _read(config.intent_prompt_path)
        self.verify_prompt = _read(config.verify_prompt_path)
        self._identity: dict[str, Any] = {}
        self._identity_at = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 身份
    def model_identity(self) -> dict[str, Any]:
        with self._lock:
            if self._identity and time.time() - self._identity_at < 120:
                return dict(self._identity)
            try:
                with httpx.Client(trust_env=False, timeout=5.0) as client:
                    response = client.get(
                        f"{self.retrieval.scheduler_url}/v1/model"
                    )
                    if response.status_code == 200:
                        item = response.json().get("model") or {}
                        self._identity = {
                            "name": item.get("name") or self.retrieval.vlm_model,
                            "digest": item.get("digest") or "",
                            "size": item.get("size"),
                            "details": item.get("details") or {},
                            "endpoint": self.retrieval.vlm_endpoint,
                        }
            except Exception:  # noqa: BLE001
                pass
            self._identity_at = time.time()
            return dict(self._identity)

    def available(self) -> bool:
        try:
            return bool(self.scheduler.health().get("ok"))
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------ 概念命名
    def label_concepts(self, clusters: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if not clusters or not self.config.cluster_label_enabled:
            return {}
        payload_clusters = [
            {
                "key": item["key"],
                "rule_name": item.get("rule_name") or item["key"],
                "samples": [str(text)[:220] for text in (item.get("samples") or [])[:4]],
            }
            for item in clusters
        ]
        prompt = self.feature_prompt.replace(
            "{{clusters}}", json.dumps(payload_clusters, ensure_ascii=False, indent=2)
        )
        try:
            text = self._chat(prompt, [], kind="profile_concept_label",
                              num_predict=max(400, self.config.vlm_num_predict))
        except Exception:  # noqa: BLE001
            return {}
        data = _load_json(text)
        if not isinstance(data, dict):
            return {}
        items = data.get("concepts")
        if not isinstance(items, list):
            return {}
        out: dict[str, dict[str, Any]] = {}
        valid_keys = {str(item["key"]) for item in clusters}
        for item in items:
            if not isinstance(item, dict):
                continue
            key = str(item.get("key") or "")
            name = str(item.get("name") or "").strip()
            if key not in valid_keys or not name or len(name) > 40:
                continue
            aliases = [
                str(alias).strip() for alias in (item.get("aliases") or [])
                if str(alias).strip() and len(str(alias).strip()) <= 30
            ][:5]
            out[key] = {
                "name": name,
                "aliases": aliases,
                "confidence": str(item.get("confidence") or "medium"),
            }
        return out

    # ------------------------------------------------------------------ 意图草稿
    def infer_intent(self, evidence: str) -> dict[str, Any] | None:
        if not self.config.intent_inference_enabled:
            return None
        prompt = self.intent_prompt.replace("{{evidence}}", evidence[:6000])
        try:
            text = self._chat(prompt, [], kind="profile_intent_infer",
                              num_predict=500)
        except Exception:  # noqa: BLE001
            return None
        data = _load_json(text)
        if not isinstance(data, dict):
            return None
        conclusion = str(data.get("text") or "").strip()
        if not conclusion or len(conclusion) > 200:
            return None
        alternatives = [
            str(item).strip() for item in (data.get("alternatives") or [])
            if str(item).strip()
        ][:4]
        return {
            "text": conclusion,
            "alternatives": alternatives,
            "evidence_note": str(data.get("evidence_note") or "")[:200],
        }

    # ------------------------------------------------------------------ 核验
    def verify(self, *, assertion_text: str, fact_text: str,
               frames: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not self.config.verification_enabled:
            return None
        selected = [frame for frame in frames if frame.get("sha256")][: self.config.verify_max_images]
        images = []
        used = []
        for frame in selected:
            encoded = encode_for_vlm(self.retrieval, self.source, str(frame["sha256"]))
            if encoded:
                images.append(encoded)
                used.append(frame)
        prompt = (
            self.verify_prompt
            .replace("{{assertion}}", assertion_text[:800])
            .replace("{{fact}}", fact_text[:2000])
            .replace(
                "{{frames}}",
                "；".join(
                    f"[V{index + 1}] {frame.get('observed_time') or ''} "
                    f"{str(frame.get('caption') or '')[:160]}"
                    for index, frame in enumerate(used)
                ) or "无可用截图",
            )
        )
        text = ""
        for attempt in range(2):
            try:
                text = self._chat(prompt, images, kind="profile_verify", num_predict=600)
            except Exception as exc:  # noqa: BLE001
                if attempt == 0:
                    continue
                return {"verdict": "error", "reason": str(exc)[:160], "images": len(images)}
            data = _load_json(text)
            if (isinstance(data, dict)
                    and data.get("verdict") in {"supports", "contradicts", "unclear"}
                    and all(isinstance(data.get(k), str) and data[k].strip()
                            for k in ("reason", "key_observation"))):
                break
        else:
            return {"verdict": "error", "reason": "核验输出格式无效（已重试）",
                    "raw_response": text[:4000], "images": len(images)}
        verdict = data["verdict"]
        return {
            "verdict": verdict,
            "reason": str(data.get("reason") or "")[:200],
            "key_observation": str(data.get("key_observation") or "")[:300],
            "images": len(images),
            "used_frame_ids": [frame.get("frame_id") for frame in used],
        }

    # ------------------------------------------------------------------ 底层
    def _chat(self, prompt: str, images: list[str], *, kind: str,
              num_predict: int | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.retrieval.vlm_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": self.config.vlm_temperature,
                "num_ctx": self.config.vlm_num_ctx,
                "num_predict": num_predict or self.config.vlm_num_predict,
                "top_p": 0.9,
                "repeat_penalty": 1.05,
            },
        }
        if images:
            payload["messages"][0]["images"] = images
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "verdict": {"type": "string", "enum": ["supports", "contradicts", "unclear"]},
                "reason": {"type": "string"}, "key_observation": {"type": "string"},
            }, "required": ["verdict", "reason", "key_observation"],
        }
        api_style = (self.config.raw.get("vlm") or {}).get("api_style", "ollama")
        if api_style == "openai":
            payload.pop("options")
            payload.pop("keep_alive")
            payload["temperature"] = self.config.vlm_temperature
            payload["max_tokens"] = num_predict or self.config.vlm_num_predict
            if images:
                payload["messages"][0] = {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    *[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}
                      for img in images],
                ]}
            if kind == "profile_verify":
                payload["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "profile_verification", "strict": True, "schema": schema,
                }}
        elif kind == "profile_verify":
            payload["format"] = schema
        final = self.scheduler.chat(
            payload, priority="profile", kind=kind, request_id=None,
        )
        choices = final.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else (final.get("message") or {})
        return str(message.get("content") or "")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


__all__ = ["ProfileVLM", "_load_json"]
