"""远程 VLM 调用接口（单张图像多模态语义知识提取）。

服务信息：

* 地址：``http://192.168.0.215:11434``（Ollama 原生 API，同时兼容 OpenAI 风格
  ``/v1/chat/completions``；这里使用原生 ``/api/chat``，便于拿到 token 与耗时指标）
* 模型：``qwen3-vl-8b-local:latest``

接口约束：

* 输出**只有一段中文自然语言**，不超过 300 个模型输出 token（建议 100～200）；
* 不使用 Markdown 标题、列表、表格、JSON，不输出文件名、分辨率、模型信息、耗时；
* 只描述场景、主要语义事件（谁做了什么、涉及什么）和关键事实。

因此本模块在拿到模型结果后会做三件事：

1. 清洗：去掉标题井号、列表符号、代码围栏与「以下是……」开场白，把多行合并成一段；
2. 长度把关：``num_predict`` 默认就是 300（硬上限），若模型仍然顶到上限或被截断，
   自动追加一次「压缩到 200 tokens 以内」的修复调用；
3. 返回 :class:`VLMResult`，其中带 token 数、耗时、是否修复过，便于上层质检。

图片在本地按 ``scale`` 缩小（默认 0.5，分辨率减半）后以 base64 随请求发送；每次请求
自带完整上下文，远程服务不保存任何对话、图片或结果数据。

独立使用示例::

    from tools.ocr import OCRService
    from tools.vlm import VLMService

    ocr = OCRService().recognize("data/raw_img/example.jpg")
    print(VLMService().analyze("data/raw_img/example.jpg", ocr).text)
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import requests

from .imaging import EncodedImage, ImagePrepError, ImageSource, prepare_image
from .ocr import OCRResult

DEFAULT_ENDPOINT = os.environ.get("VLM_SERVICE_URL", "http://127.0.0.1:8000")
DEFAULT_MODEL = os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
DEFAULT_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "vlm_knowledge_extraction.md"

#: 单张图片的模型输出 token 上限（≤300，建议 100～200）
MAX_OUTPUT_TOKENS = 300
#: 超过该字符数视为偏长（约 300 token 的中文上限），触发压缩
MAX_OUTPUT_CHARS = 900

_CJK_RANGE = ("\u4e00", "\u9fff")
_CJK_PUNCT = "。！？；：，、）】》」』”’…"


class VLMError(RuntimeError):
    """VLM 调用失败（网络、HTTP、模型不存在或返回为空）。"""


@dataclass
class VLMResult:
    """一次 VLM 调用的结果。"""

    text: str
    model: str = ""
    elapsed_s: float = 0.0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    done_reason: str = ""
    repaired: bool = False
    sent: EncodedImage | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def tokens_per_second(self) -> float | None:
        raw = self.raw or {}
        eval_count = raw.get("eval_count")
        eval_duration = raw.get("eval_duration")
        if eval_count and eval_duration:
            return round(eval_count / (eval_duration / 1e9), 2)
        return None

    def within_limit(self, limit: int = MAX_OUTPUT_TOKENS) -> bool:
        """模型实际输出是否在 token 上限内（缺失统计时按字符数估算）。"""
        if self.output_tokens is not None:
            return self.output_tokens <= limit
        return len(self.text) <= MAX_OUTPUT_CHARS

    def is_single_paragraph(self) -> bool:
        return "\n" not in self.text.strip()


def _is_cjk(char: str) -> bool:
    return _CJK_RANGE[0] <= char <= _CJK_RANGE[1]


def _join_paragraph(lines: Sequence[str]) -> str:
    """把多行文本合并成一段：中文之间不插入空格，英文/数字之间保留一个空格。"""
    result = ""
    for line in lines:
        if not line:
            continue
        if not result:
            result = line
            continue
        if result[-1] in _CJK_PUNCT or _is_cjk(result[-1]) or _is_cjk(line[0]):
            result += line
        else:
            result += " " + line
    return result


def _post_process(text: str) -> str:
    """把模型输出清洗成「一段中文自然语言」，不改变语义。"""
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"```[a-zA-Z0-9_+-]*", "", cleaned)      # 代码围栏
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)      # 粗体标记

    lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):                              # Markdown 标题
            line = line.lstrip("#").strip().strip("：:").strip()
            if not line:
                continue
        line = re.sub(r"^[-*+•·]\s+", "", line)                # 列表符号
        line = re.sub(r"^\d{1,2}[.、)）]\s+", "", line)        # 序号
        line = re.sub(r"^>\s*", "", line)                     # 引用
        lines.append(line)

    paragraph = _join_paragraph(lines)
    paragraph = re.sub(r"^(好的|好|当然|可以)[，,。.：:、]\s*", "", paragraph)
    paragraph = re.sub(r"^以下是[^。！？\n]{0,30}[。：:]\s*", "", paragraph)
    paragraph = re.sub(r"^#+\s*", "", paragraph)
    return paragraph.strip()


def _fill_template(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    return template


#: 锁屏/主屏幕描述开头（用于识别“这段描述主要在讲系统界面”）
_SYSTEM_UI_INTRO = re.compile(r"^(这|该)?是?一?张?(手机)?(锁屏|主屏幕|桌面)(界面)?截图")
#: 状态栏信息关键词：出现这些词的短句在锁屏/主屏幕描述中会被剔除
_STATUS_TERMS = (
    "状态栏", "时间", "日期", "农历", "星期", "电量", "充电", "信号",
    "运营商", "免打扰", "静音", "Wi-Fi", "WIFI", "wifi", "5G", "4G", "天气", "温度",
)
_CLAUSE_RE = re.compile(r"[^。；，！？]*[。；，！？]?")


def sanitize_system_ui(text: str) -> str:
    """把锁屏/主屏幕描述里的状态栏信息剔除（按忽略清单）。

    只在整段描述确实是在讲系统界面时生效，其余描述原样返回。
    """
    stripped = (text or "").strip()
    if not stripped or not _SYSTEM_UI_INTRO.match(stripped):
        return stripped

    clauses = [clause for clause in _CLAUSE_RE.findall(stripped) if clause]
    kept: list[str] = []
    for index, clause in enumerate(clauses):
        body = clause.rstrip("。；，！？ ").strip()
        if not body:
            continue
        if index == 0 and _SYSTEM_UI_INTRO.match(body):
            kept.append(body + "。")
            continue
        if any(term in body for term in _STATUS_TERMS):
            continue
        kept.append(clause)

    result = "".join(kept).strip()
    result = re.sub(r"[。]{2,}", "。", result)
    if not result:
        result = "这是一张手机系统界面截图。"
    return result


class VLMService:
    """无状态的远程 VLM 客户端（vLLM OpenAI-compatible ``/v1/chat/completions``）。

    参数
    ----
    endpoint:
        服务地址，默认取环境变量 ``VLM_SERVICE_URL``。
    model:
        模型名，默认取环境变量 ``VLM_MODEL``，否则 ``qwen3-vl-8b-local:latest``。
    scale:
        发送前的缩放比例，``0.5`` 表示分辨率减半。
    num_predict:
        单次生成的最大 token 数，默认 300（硬上限）。
    repair_overlong:
        输出顶到上限或被截断时，是否追加一次压缩调用（只压缩，不新增事实）。
    """

    def __init__(
        self,
        endpoint: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 300.0,
        max_retries: int = 2,
        backoff: float = 3.0,
        scale: float = 0.5,
        jpeg_quality: int = 90,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repeat_penalty: float = 1.05,
        num_predict: int = MAX_OUTPUT_TOKENS,
        num_ctx: int = 8192,
        keep_alive: str = "30m",
        max_side: int | None = None,
        repair_overlong: bool = True,
        prompt_path: str | Path | None = None,
        session: requests.Session | None = None,
        scheduler_url: str | None = None,
        scheduler_priority: str = "background",
        scheduler_kind: str = "event_aggregation",
    ) -> None:
        self.endpoint = (endpoint or DEFAULT_ENDPOINT).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff = backoff
        self.scale = scale
        self.jpeg_quality = jpeg_quality
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.keep_alive = keep_alive
        self.max_side = max_side
        self.repair_overlong = repair_overlong
        self.prompt_path = Path(prompt_path) if prompt_path else DEFAULT_PROMPT_PATH
        self.scheduler_url = (scheduler_url or "").rstrip("/")
        self.scheduler_priority = scheduler_priority
        self.scheduler_kind = scheduler_kind
        self._session = session or requests.Session()

    # ------------------------------------------------------------------ 基础
    def list_models(self) -> list[str]:
        url = f"{self.endpoint}/v1/models"
        try:
            resp = self._session.get(url, timeout=min(self.timeout, 30))
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise VLMError(f"获取模型列表失败（{url}）：{exc}") from exc
        return [item.get("id", "") for item in data.get("data", [])]

    def ensure_model(self) -> None:
        """确认目标模型已在远程服务上就绪，避免批量任务跑到一半才发现问题。"""
        names = self.list_models()
        if self.model not in names:
            raise VLMError(
                f"远程 VLM 服务上没有模型 {self.model!r}；可用模型：{', '.join(names) or '（无）'}"
            )

    def model_identity(self) -> dict[str, Any]:
        """读取并保存实际模型身份（名称、digest、大小、修改时间及细节）。

        名称相同但 digest 不同视为模型替换，调用方必须要求显式确认后才能重算。
        """
        url = f"{self.endpoint}/v1/models"
        try:
            resp = self._session.get(url, timeout=min(self.timeout, 30))
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise VLMError(f"获取模型身份失败（{url}）：{exc}") from exc
        for item in data.get("data", []):
            if item.get("id") == self.model or item.get("root") == self.model:
                return {
                    "name": item.get("id") or self.model,
                    "model": item.get("id") or self.model,
                    "digest": item.get("digest") or "",
                    "size": item.get("size"),
                    "modified_at": item.get("modified_at") or "",
                    "details": item.get("details") or {},
                    "endpoint": self.endpoint,
                    "observed_from": url,
                }
        available = [item.get("id", "") for item in data.get("data", [])]
        raise VLMError(
            f"远程 VLM 服务上没有模型 {self.model!r}；可用模型：{', '.join(available) or '（无）'}"
        )

    def load_prompt_template(self, path: str | Path | None = None) -> str:
        target = Path(path) if path else self.prompt_path
        if not target.is_file():
            raise VLMError(f"提示词文件不存在：{target}")
        return target.read_text(encoding="utf-8")

    def prepare(self, image: ImageSource) -> EncodedImage:
        return prepare_image(
            image,
            scale=self.scale,
            jpeg_quality=self.jpeg_quality,
            max_side=self.max_side,
        )

    # ------------------------------------------------------------------ 调用
    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        num_predict: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        attempt_observer: Any | None = None,
    ) -> VLMResult:
        """调用 ``/v1/chat/completions``（非流式），返回清洗后的单段文本与统计信息。

        ``attempt_observer`` 可选，用于逐次 HTTP 尝试审计。对象需提供
        ``start(body, attempt_no) -> call_id`` 与
        ``finish(call_id, status, payload=..., error=..., elapsed_ms=...)``。
        审计写入发生在模型调用前后，不持有数据库写事务。
        """
        url = f"{self.endpoint}/v1/chat/completions"
        converted = []
        for message in messages:
            item = dict(message)
            images = item.pop("images", [])
            if images:
                item["content"] = [{"type": "text", "text": item.get("content", "")}] + [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}}
                    for image in images
                ]
            converted.append(item)
        body = {
            "model": self.model,
            "messages": converted,
            "stream": False,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repeat_penalty,
            "max_tokens": self.num_predict if num_predict is None else num_predict,
        }
        if response_format is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "event_response", "strict": True, "schema": response_format,
            }}
            body["chat_template_kwargs"] = {"enable_thinking": False}

        last_error: Exception | None = None
        payload: dict[str, Any] | None = None
        elapsed = 0.0
        for attempt in range(self.max_retries + 1):
            call_id = None
            if attempt_observer is not None:
                call_id = attempt_observer.start(body, attempt + 1)
            started = time.perf_counter()
            try:
                if self.scheduler_url:
                    # 共享优先队列：后台聚合与 Web 问答使用同一个调度入口。
                    resp = self._session.post(
                        f"{self.scheduler_url}/v1/chat",
                        json={
                            "payload": body,
                            "priority": self.scheduler_priority,
                            "kind": self.scheduler_kind,
                        },
                        timeout=max(self.timeout + 60.0, 120.0),
                    )
                else:
                    resp = self._session.post(url, json=body, timeout=self.timeout)
                if resp.status_code == 404:
                    raise VLMError(f"模型或接口不存在：{resp.text[:300]}")
                if resp.status_code >= 500:
                    raise VLMError(f"VLM 服务返回 HTTP {resp.status_code}：{resp.text[:300]}")
                if resp.status_code >= 400:
                    raise VLMError(f"调度/模型服务返回 HTTP {resp.status_code}：{resp.text[:300]}")
                resp.raise_for_status()
                payload = resp.json()
            except (requests.RequestException, VLMError, ValueError) as exc:
                last_error = exc
                elapsed = time.perf_counter() - started
                if attempt_observer is not None:
                    attempt_observer.finish(
                        call_id,
                        "transport_error",
                        error=f"{exc.__class__.__name__}: {exc}",
                        elapsed_ms=int(elapsed * 1000),
                    )
                if attempt >= self.max_retries:
                    raise VLMError(f"VLM 调用失败（已重试 {attempt} 次）：{exc}") from exc
                time.sleep(self.backoff * (2**attempt))
                continue

            elapsed = time.perf_counter() - started
            if attempt_observer is not None:
                status = "ok"
                error = None
                if payload.get("error"):
                    status = "transport_error"
                    error = str(payload.get("error"))
                elif not str((((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip():
                    status = "invalid"
                    error = "VLM 返回内容为空"
                attempt_observer.finish(
                    call_id,
                    status,
                    payload=payload,
                    error=error,
                    elapsed_ms=int(elapsed * 1000),
                )
            break
        else:  # pragma: no cover
            raise VLMError(f"VLM 调用失败：{last_error}")

        if payload is None:  # pragma: no cover - 防御性分支
            raise VLMError(f"VLM 调用失败：{last_error}")
        if payload.get("error"):
            raise VLMError(f"VLM 服务返回错误：{payload['error']}")
        choices = payload.get("choices") or []
        message = (choices[0].get("message") if choices else {}) or {}
        content = message.get("content") or ""
        if not str(content).strip():
            raise VLMError("VLM 返回内容为空")

        return VLMResult(
            text=str(content) if response_format is not None else _post_process(str(content)),
            model=payload.get("model") or self.model,
            elapsed_s=round(elapsed, 2),
            prompt_tokens=((payload.get("usage") or {}).get("prompt_tokens")),
            output_tokens=((payload.get("usage") or {}).get("completion_tokens")),
            done_reason=((choices[0].get("finish_reason") if choices else "") or ""),
            raw=payload,
        )

    def analyze(
        self,
        image: ImageSource,
        ocr: OCRResult | str | None,
        *,
        image_id: str | None = None,
        image_name: str | None = None,
        capture_time: str = "未提供",
        prompt_template: str | None = None,
        prompt_path: str | Path | None = None,
        num_predict: int | None = None,
    ) -> VLMResult:
        """把「原始图片 + 完整 OCR 结果」交给 VLM，生成一段语义描述。

        ``ocr`` 可以是 ``OCRResult`` 或已经拼接好的 OCR 文本；两者都原样传给模型，
        不做摘要，也不要求模型复述原文。
        """

        if isinstance(ocr, OCRResult):
            ocr_text = ocr.numbered_lines() if ocr.lines else ocr.text
            ocr_lines = ocr.line_count or len([ln for ln in ocr.text.splitlines() if ln.strip()])
            source_name = ocr.source
        elif isinstance(ocr, str):
            ocr_text = ocr
            ocr_lines = len([ln for ln in ocr.splitlines() if ln.strip()])
            source_name = ""
        else:
            ocr_text = ""
            ocr_lines = 0
            source_name = ""

        if isinstance(image, (str, Path)):
            default_name = Path(image).name
        else:
            default_name = source_name or "image.jpg"

        try:
            sent = self.prepare(image)
        except ImagePrepError as exc:
            raise VLMError(f"图片预处理失败：{exc}") from exc

        template = prompt_template or self.load_prompt_template(prompt_path)
        prompt = _fill_template(
            template,
            {
                "DOWNSCALE_DESC": sent.describe_scale(),
                "IMAGE_ID": image_id or Path(default_name).stem or "未提供",
                "IMAGE_NAME": image_name or default_name,
                "CAPTURE_TIME": capture_time or "未提供",
                "IMAGE_SIZE": f"{sent.original_width}×{sent.original_height} 像素",
                "SENT_SIZE": f"{sent.width}×{sent.height} 像素",
                "OCR_LINES": str(ocr_lines),
                "OCR_TEXT": ocr_text.strip() or "（OCR 未识别到任何文字）",
            },
        )

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是严谨的图像语义理解助手：只依据收到的图片和 OCR 文本作答，"
                    "不编造、不臆测，只输出一段不超过 300 token 的中文描述。"
                    "严禁描述状态栏与锁屏时钟（时间、日期、农历、天气温度、电量、信号、"
                    "运营商、免打扰），也不要罗列主屏幕图标；锁屏界面若没有通知等实质内容，"
                    "只输出一句「这是一张手机锁屏界面截图。」"
                ),
            },
            {
                "role": "user",
                "content": prompt,
                "images": [sent.to_base64()],
            },
        ]

        limit = int(num_predict or self.num_predict)
        result = self.chat(messages, num_predict=limit)
        if self.repair_overlong and self._needs_compression(result, limit):
            compressed = self._compress(result, messages, limit)
            if compressed is not None:
                compressed.text = sanitize_system_ui(compressed.text)
                compressed.sent = sent
                return compressed
        result.text = sanitize_system_ui(result.text)
        result.sent = sent
        return result

    # ------------------------------------------------------------------ 长度修复
    @staticmethod
    def _needs_compression(result: VLMResult, limit: int) -> bool:
        if result.done_reason == "length":
            return True
        if result.output_tokens is not None and result.output_tokens >= limit:
            return True
        return len(result.text) > MAX_OUTPUT_CHARS

    def _compress(
        self,
        first: VLMResult,
        messages: Sequence[dict[str, Any]],
        limit: int,
    ) -> VLMResult | None:
        """追加一次压缩调用：把超长描述压回 200 token 以内，不新增事实。"""
        follow_up = (
            "上面这段描述超出了长度限制。请在不丢失关键人物、事件和关键事实的前提下，"
            "把它压缩到 200 token 以内（约 300 个汉字），只输出压缩后的一段中文描述，"
            "不要输出解释、列表或标题。"
        )
        repair_messages = list(messages) + [
            {"role": "assistant", "content": first.text},
            {"role": "user", "content": follow_up},
        ]
        try:
            second = self.chat(repair_messages, num_predict=limit)
        except VLMError:
            return None
        if second.is_empty:
            return None
        second.repaired = True
        second.elapsed_s = round(first.elapsed_s + second.elapsed_s, 2)
        second.prompt_tokens = second.prompt_tokens or first.prompt_tokens
        return second
