"""正式事件聚合的 VLM 契约：页面观察、边界、事实、历史接续和摘要。

每次请求最多两张图；使用 Ollama ``format`` JSON Schema、stream=false，
所有 HTTP 尝试写入 call_attempts。程序负责结构、范围和引用校验，模型只做语义判断。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from src.config import Settings
from src.utils import sha256_file, sha256_text
from tools.event_store import (
    CallObserver,
    EventStore,
    IMPLEMENTATION_VERSION,
    hash_json,
)
from tools.vlm import VLMError, VLMService


class ModelCallError(RuntimeError):
    """模型服务或图片准备在完成一次合法响应前失败。"""

    def __init__(self, message: str, *, stage: str, call_ids: list[str] | None = None) -> None:
        self.stage = stage
        self.call_ids = list(call_ids or [])
        super().__init__(message)


class EntryContinuityConflict(ValueError):
    """入口匹配提示与模型的新事件判断冲突，可延后判断。"""

    code = "entry_continuity_conflict"


class ModelResponseError(RuntimeError):
    """修复重试耗尽仍无合法业务响应。"""

    def __init__(self, message: str, *, stage: str, call_ids: list[str] | None = None,
                 raw_responses: list[str] | None = None,
                 validation_code: str = "") -> None:
        self.stage = stage
        self.call_ids = list(call_ids or [])
        self.raw_responses = list(raw_responses or [])
        self.validation_code = validation_code
        super().__init__(message)


PAGE_TYPES = [
    "conversation_list", "conversation", "content", "video", "article", "attachment",
    "section", "market_entry", "market_view", "list_operation", "desktop", "loading",
    "system", "other", "unknown",
]
ACTIONS = ["same", "new", "defer"]
OPS = ["add", "correct"]
SCOPES = ["current", "new"]


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": required or list(properties), "additionalProperties": False}


STRING = {"type": "string"}
FACT_CHANGE = _obj({
    "op": {"type": "string", "enum": OPS},
    "scope": {"type": "string", "enum": SCOPES},
    "target_fact_id": STRING,
    "fact": _obj({"subject": STRING, "action": STRING, "object": STRING, "result": STRING}),
    "evidence_frame_ids": {"type": "array", "items": STRING},
})
OBSERVATION_FIELDS = {
    "previous_app": STRING,
    "previous_page": {"type": "string", "enum": PAGE_TYPES},
    "previous_object": STRING,
    "current_app": STRING,
    "current_page": {"type": "string", "enum": PAGE_TYPES},
    "current_object": STRING,
    "content_subject": STRING,
    "owner_action": STRING,
}
PAIR_SCHEMA = _obj({
    "action": {"type": "string", "enum": ACTIONS},
    "basis": STRING,
    **OBSERVATION_FIELDS,
    "new_event_start_frame_id": STRING,
    "continues_from": STRING,
    "fact_changes": {"type": "array", "items": FACT_CHANGE},
    "uncertainty_reason": STRING,
    "ocr_query": STRING,
})
INIT_SCHEMA = _obj({
    "basis": STRING,
    **OBSERVATION_FIELDS,
    "fact_changes": {"type": "array", "items": FACT_CHANGE},
    "ocr_query": STRING,
})
SUMMARY_SCHEMA = _obj({"summary": STRING})


def _validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    typ = schema.get("type")
    if typ == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} 必须是对象")
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                raise ValueError(f"{path} 缺少字段 {key}")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(properties)
            if extra:
                raise ValueError(f"{path} 含未定义字段：{','.join(sorted(extra))}")
        for key, item in value.items():
            if key in properties:
                _validate_schema(item, properties[key], f"{path}.{key}")
    elif typ == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} 必须是数组")
        for index, item in enumerate(value):
            _validate_schema(item, schema.get("items", {}), f"{path}[{index}]")
    elif typ == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} 必须是字符串")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} 值不合法：{value}")
    elif typ == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{path} 必须是整数")
    elif typ == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{path} 必须是数字")
    elif typ == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{path} 必须是布尔值")
    if "enum" in schema and typ != "string" and value not in schema["enum"]:
        raise ValueError(f"{path} 值不合法：{value}")


def parse_json_response(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            value = json.loads(cleaned)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("返回内容不是 JSON")
            value = json.loads(raw[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("返回 JSON 顶层必须是对象")
    return value


def sentence_count(text: str) -> int:
    body = (text or "").strip()
    if not body:
        return 0
    count = len(re.findall(r"[。！？!?]", body))
    if count == 0:
        return 1
    if not re.search(r"[。！？!?]$", body.rstrip("\"'”’ \n")):
        count += 1
    return count


def _fact_text(facts: Sequence[dict[str, Any]]) -> str:
    return " ".join(
        f"{f.get('subject','')} {f.get('action','')} {f.get('object','')} {f.get('result','')}"
        for f in facts
    )


def summary_guard(summary: str, facts: Sequence[dict[str, Any]], max_sentences: int = 3) -> None:
    text = (summary or "").strip()
    if not text:
        raise ValueError("摘要不能为空")
    if len(text) > 220:
        raise ValueError("摘要超过 220 字，请压缩为一至三句")
    sentences = sentence_count(text)
    if sentences < 1 or sentences > max_sentences:
        raise ValueError(f"摘要必须为一至三句，当前约 {sentences} 句")
    evidence = _fact_text(facts)
    guards = [
        (r"已发送|发送成功|已发出|机主发送|我发送", r"发送|发出|气泡", "事实中没有已发送证据"),
        (r"已付款|支付成功|付款成功", r"支付|付款", "事实中没有支付证据"),
        (r"购买成功|下单成功|已下单|已购买", r"购买|下单|订单", "事实中没有购买/下单证据"),
        (r"提交成功|已提交", r"提交", "事实中没有提交成功证据"),
    ]
    for claim, allowed, reason in guards:
        if re.search(claim, text) and not re.search(allowed, evidence):
            raise ValueError(reason)
    if re.search(r"连续.{0,8}(分钟|小时|秒)", text):
        raise ValueError("不能把观测空档写成连续操作时长")
    if re.search(r"机主(回复|发布|评论|发言)", text) and not re.search(
        r"机主.{0,12}(回复|发布|评论|发言|发送)", evidence
    ):
        raise ValueError("机主动作缺少事实证据")


def ocr_excerpt(text: str | None, query: str, *, max_lines: int = 18) -> list[str]:
    if not text:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    terms = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", query or "")
    fragments = {part[i:i + 2].lower() for part in terms for i in range(max(0, len(part) - 1))}
    fragments |= {part.lower() for part in terms if len(part) >= 2}
    hits = {index for index, line in enumerate(lines)
            if any(fragment and fragment in line.lower() for fragment in fragments)}
    if not hits:
        hits = set(range(min(max_lines, len(lines))))
    selected = sorted({index for hit in hits for index in (hit - 1, hit, hit + 1)
                       if 0 <= index < len(lines)})[:max_lines]
    return [lines[index][:200] for index in selected]


@dataclass
class ImageRef:
    frame_id: str
    seq: int
    path: Path
    sha256: str


class EventJudge:
    """正式事件模型客户端。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        vlm = settings.section("vlm")
        events = settings.section("events")
        inference = settings.section("events.inference")
        if not inference:
            inference = events.get("inference", {}) if isinstance(events.get("inference"), dict) else {}
        context = settings.section("events.context")
        self.service = VLMService(
            endpoint=vlm.get("endpoint"),
            model=vlm.get("model"),
            timeout=float(inference.get("timeout_seconds", 300)),
            max_retries=int(inference.get("transport_retries", 3)),
            backoff=float(vlm.get("retry_backoff", 3.0)),
            scale=float(events.get("image_scale") or vlm.get("scale", 0.5)),
            jpeg_quality=int(events.get("image_quality") or vlm.get("jpeg_quality", 90)),
            temperature=float(inference.get("temperature", 0.0)),
            top_p=float(vlm.get("top_p", 0.9)),
            repeat_penalty=float(vlm.get("repeat_penalty", 1.05)),
            num_predict=int(inference.get("max_output_tokens", 1200)),
            num_ctx=int(context.get("num_ctx") or vlm.get("num_ctx", 8192)),
            keep_alive=str(vlm.get("keep_alive", "30m")),
            max_side=int(vlm.get("max_side") or 0) or None,
            repair_overlong=False,
            scheduler_url=(inference.get("scheduler_url") or None),
            scheduler_priority=str(inference.get("scheduler_priority") or "background"),
            scheduler_kind="event_aggregation",
        )
        self.aggregation_prompt_path = settings.path(
            "events.aggregation_prompt", "prompts/event_aggregation_v2.md"
        )
        self.summary_prompt_path = settings.path(
            "events.summary_prompt", "prompts/event_summary_v2.md"
        )
        self.aggregation_prompt = self.aggregation_prompt_path.read_text(encoding="utf-8")
        self.summary_prompt = self.summary_prompt_path.read_text(encoding="utf-8")
        self.max_output_tokens = int(inference.get("max_output_tokens", 1200))
        self.temperature = float(inference.get("temperature", 0.0))
        self.transport_retries = int(inference.get("transport_retries", 3))
        self.format_repair_retries = int(inference.get("format_repair_retries", 2))
        self.total_calls_per_step = int(inference.get("total_calls_per_step", 6))
        self.max_images = int(events.get("max_images_per_request", 2))
        self.num_ctx = int(context.get("num_ctx") or vlm.get("num_ctx", 8192))
        self.max_sentences = int(events.get("summary.max_sentences", 3))

    # ------------------------------------------------------------------ 身份与配置
    def identity(self) -> dict[str, Any]:
        return self.service.model_identity()

    def ensure_available(self) -> dict[str, Any]:
        self.service.ensure_model()
        return self.identity()

    def prompt_hash(self) -> str:
        return sha256_text(self.aggregation_prompt + "\n--SUMMARY--\n" + self.summary_prompt)

    def effective_config(self) -> dict[str, Any]:
        return {
            "implementation_version": IMPLEMENTATION_VERSION,
            "model": self.service.model,
            "endpoint": self.service.endpoint,
            "image_scale": self.service.scale,
            "image_quality": self.service.jpeg_quality,
            "timeout_seconds": self.service.timeout,
            "transport_retries": self.service.max_retries,
            "format_repair_retries": self.format_repair_retries,
            "total_calls_per_step": self.total_calls_per_step,
            "num_ctx": self.num_ctx,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "max_images_per_request": self.max_images,
            "pending_changed_threshold": int(
                self.settings.get("events.pending_changed_threshold", 10)
            ),
            "context": self.settings.section("events.context"),
            "summary_max_sentences": self.max_sentences,
            "aggregation_prompt_sha256": sha256_file(self.aggregation_prompt_path),
            "summary_prompt_sha256": sha256_file(self.summary_prompt_path),
            "implementation_code_sha256": {
                name: sha256_file(Path(__file__).with_name(name))
                for name in ("event_engine.py", "event_judge.py", "event_context.py",
                             "event_ingest.py", "event_store.py")
            },
        }

    def semantic_fingerprint(self, identity: dict[str, Any]) -> str:
        config = self.effective_config()
        config["model_identity"] = {
            "name": identity.get("name") or identity.get("model") or "",
            "digest": identity.get("digest") or "",
        }
        return hash_json(config)

    # ------------------------------------------------------------------ 公共动作
    def initialize(
        self,
        store: EventStore,
        *,
        run_id: str,
        logical_step_key: str,
        expected_state_version: int,
        images: list[ImageRef],
        context: dict[str, Any],
        verify: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            store, run_id=run_id, logical_step_key=logical_step_key, stage="init",
            expected_state_version=expected_state_version, images=images,
            context=context, schema=INIT_SCHEMA, verify=verify,
            system_prompt=self.aggregation_prompt,
        )

    def decide(
        self,
        store: EventStore,
        *,
        run_id: str,
        logical_step_key: str,
        expected_state_version: int,
        images: list[ImageRef],
        context: dict[str, Any],
        verify: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            store, run_id=run_id, logical_step_key=logical_step_key, stage="pair",
            expected_state_version=expected_state_version, images=images,
            context=context, schema=PAIR_SCHEMA, verify=verify,
            system_prompt=self.aggregation_prompt,
        )

    def lookback(
        self,
        store: EventStore,
        *,
        run_id: str,
        logical_step_key: str,
        expected_state_version: int,
        images: list[ImageRef],
        context: dict[str, Any],
        verify: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            store, run_id=run_id, logical_step_key=logical_step_key, stage="lookback",
            expected_state_version=expected_state_version, images=images,
            context=context, schema=PAIR_SCHEMA, verify=verify,
            system_prompt=self.aggregation_prompt,
        )

    def render_summary(
        self,
        store: EventStore,
        *,
        run_id: str,
        logical_step_key: str,
        expected_state_version: int,
        images: list[ImageRef],
        context: dict[str, Any],
        facts: Sequence[dict[str, Any]],
        verify: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        def checked(answer: dict[str, Any]) -> None:
            summary_guard(answer["summary"], facts, self.max_sentences)
            if verify is not None:
                verify(answer)
        return self._request(
            store, run_id=run_id, logical_step_key=logical_step_key, stage="summary",
            expected_state_version=expected_state_version, images=images,
            context=context, schema=SUMMARY_SCHEMA, verify=checked,
            system_prompt=self.summary_prompt,
        )

    # ------------------------------------------------------------------ 调用循环
    def _prepare_images(self, store: EventStore, images: list[ImageRef]) -> tuple[list[str], list[dict[str, Any]]]:
        if not 1 <= len(images) <= self.max_images:
            raise ValueError(f"每次请求最多两张图，当前 {len(images)} 张")
        encoded: list[str] = []
        meta: list[dict[str, Any]] = []
        for image in images:
            sent = self.service.prepare(image.path)
            derived = store.save_derived(
                sent.data,
                source_sha256=image.sha256,
                scale=float(sent.scale),
                jpeg_quality=self.service.jpeg_quality,
                width=sent.width,
                height=sent.height,
            )
            encoded.append(sent.to_base64())
            meta.append({
                "frame_id": image.frame_id,
                "seq": image.seq,
                "source_sha256": image.sha256,
                "encoded_sha256": sha256_text(sent.to_base64()),
                "scale": sent.scale,
                "width": sent.width,
                "height": sent.height,
                "original_width": sent.original_width,
                "original_height": sent.original_height,
                "bytes": sent.bytes_len,
                "mime": sent.mime,
                "derived_path": derived["relative_path"],
            })
        return encoded, meta

    def _request(
        self,
        store: EventStore,
        *,
        run_id: str,
        logical_step_key: str,
        stage: str,
        expected_state_version: int,
        images: list[ImageRef],
        context: dict[str, Any],
        schema: dict[str, Any],
        system_prompt: str,
        verify: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            encoded, image_meta = self._prepare_images(store, images)
        except Exception as exc:  # noqa: BLE001
            raise ModelCallError(f"图片准备失败：{exc}", stage=stage) from exc
        request_base = {
            "run_id": run_id,
            "stage": stage,
            "logical_step_key": logical_step_key,
            "expected_state_version": expected_state_version,
            "model": self.service.model,
            "endpoint": self.service.endpoint,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
                "num_ctx": self.num_ctx,
            },
            "prompt_sha256": sha256_text(system_prompt),
            "stream": False,
            "images": image_meta,
            "context": context,
        }
        observer = CallObserver(
            store,
            run_id=run_id,
            logical_step_key=logical_step_key,
            stage=stage,
            expected_state_version=expected_state_version,
            request_base=request_base,
        )
        logical_calls = 0
        repairs = 0
        ocr_used = False
        raw_responses: list[str] = []
        while True:
            if logical_calls >= self.total_calls_per_step:
                raise ModelResponseError(
                    f"达到单步调用上限 {self.total_calls_per_step}，仍未得到合法响应",
                    stage=stage, call_ids=observer.call_ids, raw_responses=raw_responses,
                )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False),
                 "images": encoded},
            ]
            try:
                result = self.service.chat(
                    messages,
                    num_predict=self.max_output_tokens,
                    temperature=self.temperature,
                    response_format=schema,
                    attempt_observer=observer,
                )
            except VLMError as exc:
                raise ModelCallError(f"模型调用失败：{exc}", stage=stage,
                                     call_ids=observer.call_ids) from exc
            logical_calls += 1
            raw_responses.append(result.text)
            try:
                answer = parse_json_response(result.text)
                if result.done_reason == "length":
                    raise ValueError("返回内容被截断（done_reason=length）")
                _validate_schema(answer, schema)
                query = str(answer.get("ocr_query") or "").strip()
                if query and not ocr_used:
                    excerpts = []
                    for image in images:
                        row = store.query_one(
                            "SELECT ocr_text FROM run_frames WHERE run_id = ? AND frame_id = ?",
                            (run_id, image.frame_id),
                        )
                        lines = ocr_excerpt(row["ocr_text"] if row else "", query)
                        excerpts.append({"frame_id": image.frame_id, "lines": lines or ["无 OCR"]})
                    context["supplementary_ocr"] = excerpts
                    context["ocr_instruction"] = (
                        "已补充相关 OCR 行。请使用现有证据给出最终判断，ocr_query 必须为空字符串。"
                    )
                    ocr_used = True
                    if observer.last_call_id:
                        store.annotate_call(observer.last_call_id, status="ok",
                                            error="模型请求补充 OCR，已追加证据后重试")
                    continue
                if query and ocr_used:
                    raise ValueError("不得在同一判定中重复请求 OCR")
                if verify is not None:
                    verify(answer)
                return {
                    "answer": answer,
                    "call_ids": list(observer.call_ids),
                    "raw_responses": raw_responses,
                    "ocr_used": ocr_used,
                    "logical_calls": logical_calls,
                    "elapsed_s": round(time.perf_counter() - started, 4),
                }
            except (ValueError, KeyError, TypeError) as exc:
                if observer.last_call_id:
                    store.annotate_call(observer.last_call_id, status="invalid",
                                        error=f"{exc.__class__.__name__}: {exc}")
                if repairs >= self.format_repair_retries or logical_calls >= self.total_calls_per_step:
                    raise ModelResponseError(
                        f"结构化响应修复重试耗尽：{exc}", stage=stage,
                        call_ids=observer.call_ids, raw_responses=raw_responses,
                        validation_code=getattr(exc, "code", ""),
                    ) from exc
                repairs += 1
                context["validation_requirement"] = (
                    f"上一次输出未通过校验：{exc}。请严格按 Schema 重新输出完整 JSON，"
                    "不要省略字段或引用不允许的帧。"
                )
