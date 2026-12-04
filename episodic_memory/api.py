"""外部模型 API 客户端：LLM / Vision / Embedding。

约束（v2 情景记忆需求）：

* 不加载本地语言模型、不启动推理服务；LLM/Vision 通过配置的 HTTP 接口调用。
* Embedding 支持 HTTP 接口；也可显式复用项目既有的本地 Qwen3-Embedding 权重
  （检索 Web 已在用，非本系统新部署），或关闭降级为关键词检索。
* 所有调用记录耗时、原始响应与解析结果，错误不伪装成成功。
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import requests

from episodic_memory.util import sha256_text, truncate

LOGGER = logging.getLogger("episodic.api")

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.M)


class ApiError(RuntimeError):
    """网络、HTTP 状态或响应结构异常。"""


class SchemaError(ValueError):
    """模型输出不是合法 JSON 或不符合约定 schema。"""


def load_prompt(directory: Path, name: str) -> str:
    path = Path(directory) / name
    if not path.is_file():
        raise ApiError(f"提示词文件不存在：{path}")
    return path.read_text(encoding="utf-8")


def prompt_version(text: str) -> str:
    return sha256_text(text)[:12]


def extract_json(text: str) -> Any:
    """从模型输出中提取 JSON（容忍代码围栏与前后说明）。"""
    value = _FENCE.sub("", str(text or "")).strip()
    if not value:
        raise SchemaError("模型返回为空")
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        pass
    start = min((i for i in (value.find("{"), value.find("[")) if i >= 0), default=-1)
    if start >= 0:
        for end in range(len(value), start, -1):
            chunk = value[start:end]
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                continue
    raise SchemaError(f"无法解析 JSON：{truncate(value, 160)}")


def validate_json(value: Any, schema: dict[str, Any], path: str = "root") -> list[str]:
    """轻量 schema 校验（type/required/properties/items/enum/nullable）。"""
    errors: list[str] = []
    expected = schema.get("type")
    types = expected if isinstance(expected, list) else ([expected] if expected else [])
    if schema.get("nullable") and value is None:
        return errors
    if types:
        checks = {
            "object": lambda v: isinstance(v, dict),
            "array": lambda v: isinstance(v, list),
            "string": lambda v: isinstance(v, str),
            "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "boolean": lambda v: isinstance(v, bool),
            "null": lambda v: v is None,
        }
        if not any(checks.get(kind, lambda v: True)(value) for kind in types):
            errors.append(f"{path}: 期望类型 {types}，实际 {type(value).__name__}")
            return errors
    if schema.get("enum") is not None and value not in schema["enum"]:
        errors.append(f"{path}: 值 {value!r} 不在 {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required") or []:
            if key not in value:
                errors.append(f"{path}: 缺少字段 {key}")
        properties = schema.get("properties") or {}
        for key, subschema in properties.items():
            if key in value:
                errors.extend(validate_json(value[key], subschema, f"{path}.{key}"))
    if isinstance(value, list) and schema.get("items"):
        for index, item in enumerate(value):
            errors.extend(validate_json(item, schema["items"], f"{path}[{index}]"))
    return errors


class BaseHTTPClient:
    """带超时、重试与审计的 JSON HTTP 客户端。"""

    def __init__(self, base_url: str, *, api_key: str = "", timeout: float = 60,
                 max_retries: int = 2, backoff: float = 1.5,
                 session: requests.Session | None = None) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff = float(backoff)
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.base_url:
            raise ApiError("未配置服务地址")
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(url, json=payload, headers=self._headers(),
                                             timeout=self.timeout)
                if response.status_code >= 500:
                    raise ApiError(f"HTTP {response.status_code}: {response.text[:300]}")
                if response.status_code >= 400:
                    raise ApiError(f"HTTP {response.status_code}: {response.text[:300]}")
                return response.json()
            except (requests.RequestException, ValueError, ApiError) as exc:
                last_error = exc
                if isinstance(exc, ApiError) and "HTTP 4" in str(exc):
                    raise
                if attempt < self.max_retries:
                    time.sleep(self.backoff * (attempt + 1))
        raise ApiError(f"请求失败（{url}）：{last_error}")

    def get_json(self, path: str) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self.session.get(url, headers=self._headers(),
                                        timeout=min(self.timeout, 30))
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ApiError(f"请求失败（{url}）：{exc}") from exc


class ChatClient(BaseHTTPClient):
    """Ollama 原生 /api/chat 或 OpenAI 兼容 /v1/chat/completions。"""

    def __init__(self, base_url: str, model: str, *, api_style: str = "ollama",
                 api_key: str = "", timeout: float = 300, max_retries: int = 2,
                 backoff: float = 1.5, keep_alive: str = "30m", temperature: float = 0.0,
                 num_ctx: int = 8192, num_predict: int = 1200,
                 session: requests.Session | None = None) -> None:
        super().__init__(base_url, api_key=api_key, timeout=timeout,
                         max_retries=max_retries, backoff=backoff, session=session)
        self.model = model
        self.api_style = (api_style or "ollama").lower()
        self.keep_alive = keep_alive
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.scheduler = None
        self.priority = "background"
        self.kind = "episodic"

    def chat(self, messages: Sequence[dict[str, Any]], *, json_mode: bool = True,
             num_predict: int | None = None, temperature: float | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        if self.scheduler or self.api_style == "openai":
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": list(messages),
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": int(num_predict or self.num_predict),
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            if self.scheduler:
                converted = []
                for message in messages:
                    item = {**message}
                    images = item.pop("images", [])
                    if images:
                        item["content"] = [{"type": "text", "text": item.get("content", "")}, *[
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}
                            for image in images
                        ]]
                    converted.append(item)
                data = self.scheduler.chat({**payload, "messages": converted, "stream": False},
                                           priority=self.priority, kind=self.kind)
            else:
                data = self.post_json("/v1/chat/completions", payload)
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            meta = {"model": data.get("model") or self.model,
                    "output_tokens": (data.get("usage") or {}).get("completion_tokens")}
        else:
            payload = {
                "model": self.model,
                "messages": list(messages),
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": self.temperature if temperature is None else temperature,
                    "num_predict": int(num_predict or self.num_predict),
                    "num_ctx": self.num_ctx,
                },
            }
            if json_mode:
                payload["format"] = "json"
            data = self.post_json("/api/chat", payload)
            content = (data.get("message") or {}).get("content", "")
            meta = {"model": data.get("model") or self.model,
                    "output_tokens": data.get("eval_count"),
                    "done_reason": data.get("done_reason")}
        elapsed = (time.perf_counter() - started) * 1000.0
        return {"content": content or "", "elapsed_ms": elapsed, **meta}


def _use_scheduler(client, config, kind):
    if config.get("scheduler_url"):
        from retrieval.scheduler_client import SchedulerClient
        client.scheduler = SchedulerClient(str(config["scheduler_url"]), timeout=client.timeout)
        client.kind = kind
        client.priority = config.get("scheduler_priority", "background")


class LLMClient:
    """结构化 LLM 调用：JSON 校验、修复重试与调用审计。"""

    def __init__(self, config: dict[str, Any], *, audit: Callable[..., None] | None = None,
                 session: requests.Session | None = None) -> None:
        self.config = dict(config)
        self.chat_client = ChatClient(
            str(config.get("base_url") or ""),
            str(config.get("model") or ""),
            api_style=str(config.get("api_style") or "ollama"),
            api_key=str(config.get("api_key") or ""),
            timeout=float(config.get("timeout") or 300),
            max_retries=int(config.get("max_retries") or 0),
            backoff=float(config.get("backoff") or 1.5),
            keep_alive=str(config.get("keep_alive") or "30m"),
            temperature=float(config.get("temperature") or 0.0),
            num_ctx=int(config.get("num_ctx") or 8192),
            num_predict=int(config.get("max_output_tokens") or 1200),
            session=session,
        )
        _use_scheduler(self.chat_client, config, "episodic_answer")
        self.repair_retries = int(config.get("format_repair_retries") or 0)
        self.model = self.chat_client.model
        self.audit = audit

    # ------------------------------------------------------------------ 审计
    def _record(self, stage: str, prompt: str, response: str, parsed_ok: bool,
                error: str, elapsed_ms: float) -> None:
        if self.audit is None:
            return
        try:
            self.audit(stage=stage, model=self.model, prompt_sha=sha256_text(prompt),
                       response=response, parsed_ok=parsed_ok, error=error,
                       elapsed_ms=elapsed_ms)
        except Exception:  # noqa: BLE001 - 审计失败不能影响主流程
            LOGGER.exception("审计写入失败")

    # ------------------------------------------------------------------ 调用
    def text(self, system: str, user: str, *, stage: str = "text",
             num_predict: int | None = None) -> str:
        result = self.chat_client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            json_mode=False, num_predict=num_predict,
        )
        self._record(stage, system + "\n" + user, result["content"], True, "",
                     result["elapsed_ms"])
        return str(result["content"])

    def complete_json(self, system: str, user: str, *, schema: dict[str, Any],
                      stage: str, num_predict: int | None = None,
                      validator: Callable[[Any], list[str]] | None = None,
                      ) -> tuple[Any, dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_error = ""
        last_text = ""
        total_ms = 0.0
        for attempt in range(self.repair_retries + 1):
            result = self.chat_client.chat(messages, json_mode=True, num_predict=num_predict)
            content = str(result["content"])
            total_ms += float(result["elapsed_ms"])
            last_text = content
            try:
                value = extract_json(content)
                errors = validate_json(value, schema)
                if validator is not None:
                    errors.extend(validator(value) or [])
                if errors:
                    raise SchemaError("；".join(errors[:8]))
                self._record(stage, messages[-1]["content"], content, True, "", total_ms)
                return value, {"attempts": attempt + 1, "elapsed_ms": total_ms,
                               "model": result.get("model") or self.model}
            except (SchemaError, ValueError) as exc:
                last_error = str(exc)
                self._record(stage, messages[-1]["content"], content, False, last_error,
                             total_ms)
                if attempt >= self.repair_retries:
                    break
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": (
                        "上一条输出不是合法 JSON 或不符合约定结构："
                        f"{last_error}\n请只输出修正后的 JSON，不要解释，不要使用 Markdown 代码块。"
                    )},
                ]
        raise SchemaError(f"{stage} 输出无法解析（{last_error}）；原始输出：{truncate(last_text, 300)}")


class VisionClient:
    """单图语义理解：调用多模态接口，返回 JSON 文本。"""

    def __init__(self, config: dict[str, Any], *, session: requests.Session | None = None) -> None:
        self.config = dict(config)
        self.chat_client = ChatClient(
            str(config.get("base_url") or ""),
            str(config.get("model") or ""),
            api_style=str(config.get("api_style") or "ollama"),
            api_key=str(config.get("api_key") or ""),
            timeout=float(config.get("timeout") or 300),
            max_retries=int(config.get("max_retries") or 0),
            backoff=float(config.get("backoff") or 1.5),
            keep_alive=str(config.get("keep_alive") or "30m"),
            temperature=float(config.get("temperature") or 0.0),
            num_ctx=int(config.get("num_ctx") or 8192),
            num_predict=int(config.get("num_predict") or 900),
            session=session,
        )
        _use_scheduler(self.chat_client, config, "episodic_vision")
        self.scale = float(config.get("image_scale") or 0.5)
        self.quality = int(config.get("image_quality") or 90)

    def analyze_image(self, image_path: str | Path, prompt: str, *, system: str = "",
                      num_predict: int | None = None) -> dict[str, Any]:
        from tools.imaging import prepare_image

        try:
            sent = prepare_image(image_path, scale=self.scale, jpeg_quality=self.quality)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f"图片预处理失败：{exc}") from exc
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt,
                         "images": [sent.to_base64()]})
        result = self.chat_client.chat(messages, json_mode=True, num_predict=num_predict)
        return {"content": str(result["content"]), "elapsed_ms": result["elapsed_ms"],
                "model": result.get("model") or self.chat_client.model}


class EmbeddingClient:
    """文本向量：HTTP 接口、复用本地既有权重，或关闭降级。"""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.mode = str(config.get("mode") or "disabled").lower()
        self.batch_size = int(config.get("batch_size") or 8)
        self._service = None
        self._local_lock = threading.Lock()
        self._retrieval_config = None
        self._service_cls = None
        self._error = ""
        self._dim = 0
        self._identity = ""
        if self.mode == "local":
            self._init_local()
        elif self.mode == "http":
            self._init_http()

    # ------------------------------------------------------------------ 初始化
    def _init_local(self) -> None:
        try:
            from retrieval.config import RetrievalConfig
            from retrieval.embedding import EmbeddingService

            project_config = Path(self.config.get("project_config") or "config/config.yaml")
            self._retrieval_config = RetrievalConfig.load(project_config)
            self._service_cls = EmbeddingService
            self._identity = "local:pending"
            LOGGER.info("Embedding 使用本地既有 Qwen3-Embedding（按需加载）")
        except Exception as exc:  # noqa: BLE001
            self._error = f"本地 Embedding 配置不可用：{exc}"
            LOGGER.warning(self._error)

    def _ensure_local(self) -> bool:
        if self._service is not None:
            return True
        if self._service_cls is None or self._retrieval_config is None:
            return False
        with self._local_lock:
            if self._service is not None:
                return True
            try:
                service = self._service_cls(self._retrieval_config)
                service.ensure_loaded()
                self._service = service
                self._dim = int(service.dimension)
                self._identity = f"local:{service.identity_id()}"
                LOGGER.info("Embedding 已加载：%s dim=%s", self._identity, self._dim)
                return True
            except Exception as exc:  # noqa: BLE001
                self._error = f"本地 Embedding 加载失败：{exc}"
                LOGGER.warning(self._error)
                return False

    def _init_http(self) -> None:
        self.base_url = str(self.config.get("base_url") or "").rstrip("/")
        self.api_key = str(self.config.get("api_key") or "")
        self.model = str(self.config.get("model") or "")
        self.timeout = float(self.config.get("timeout") or 60)
        if not self.base_url or not self.model:
            self._error = "HTTP Embedding 需要 base_url 与 model"
            return
        self._identity = f"http:{self.base_url}:{self.model}"

    # ------------------------------------------------------------------ 状态
    @property
    def available(self) -> bool:
        if self.mode == "http":
            return not self._error
        if self.mode == "local":
            return not self._error and (self._service is not None or self._retrieval_config is not None)
        return False

    @property
    def error(self) -> str:
        return self._error

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def identity(self) -> str:
        return self._identity

    def state(self) -> dict[str, Any]:
        return {"mode": self.mode, "available": self.available, "dim": self._dim,
                "identity": self._identity, "error": self._error}

    # ------------------------------------------------------------------ 编码
    def encode_documents(self, texts: Sequence[str]) -> Any:
        if not texts:
            return None
        if self.mode == "local" and self._ensure_local():
            return self._service.encode_documents(list(texts))
        if self.mode == "http":
            return self._encode_http(list(texts))
        return None

    def encode_query(self, text: str) -> Any:
        if self.mode == "local" and self._ensure_local():
            return self._service.encode_query(text)
        if self.mode == "http":
            vectors = self._encode_http([text], query=True)
            return vectors[0] if vectors is not None else None
        return None

    def _encode_http(self, texts: Sequence[str], *, query: bool = False) -> Any:
        import numpy as np

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            payload = {"model": self.model, "input": batch}
            try:
                response = requests.post(f"{self.base_url}/v1/embeddings", json=payload,
                                         headers=headers, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
            except Exception as exc:  # noqa: BLE001
                raise ApiError(f"Embedding HTTP 调用失败：{exc}") from exc
            rows = sorted(data.get("data") or [], key=lambda row: row.get("index", 0))
            for row in rows:
                vectors.append(list(row.get("embedding") or []))
        if not vectors:
            raise ApiError("Embedding 服务返回为空")
        self._dim = len(vectors[0])
        return np.asarray(vectors, dtype="float32")


__all__ = [
    "ApiError", "ChatClient", "EmbeddingClient", "LLMClient", "SchemaError",
    "VisionClient", "extract_json", "load_prompt", "prompt_version", "validate_json",
]
