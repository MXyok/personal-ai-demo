"""远程 OCR 调用接口。

服务信息：

* 地址：``http://192.168.0.215:11433``
* 文档：``http://192.168.0.215:11433/docs``
* 接口：``POST /ocr``（multipart 表单，字段 ``file``、``include_polygons``），
  另有 ``POST /ocr/base64`` 与 ``GET /health``。

设计要点：

* 图片在本地按 ``scale`` 缩小（默认 0.5，分辨率减半）后再上传；
* 每次请求自带图片字节，服务端只做推理并返回 JSON，不在服务端保存任何数据；
* 本模块不做语义总结、不修改 OCR 原文，只把服务返回的文字、行序、坐标、
  置信度整理成 ``OCRResult``，供上层原样保留。

独立使用示例::

    from tools.ocr import OCRService
    result = OCRService().recognize("data/raw_img/example.jpg")
    print(result.text)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import requests

from .imaging import EncodedImage, ImagePrepError, ImageSource, prepare_image

DEFAULT_ENDPOINT = os.environ.get("OCR_SERVICE_URL", "http://192.168.0.215:11433")
DEFAULT_TIMEOUT = float(os.environ.get("OCR_SERVICE_TIMEOUT", "120"))


class OCRError(RuntimeError):
    """OCR 调用失败（网络、HTTP 状态或返回结构异常）。"""


@dataclass
class OCRLine:
    """OCR 识别出的一行文字，含置信度与文本框坐标（服务返回时）。"""

    text: str
    score: float | None = None
    bbox: Sequence[float] | None = None
    poly: Sequence[Sequence[float]] | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "OCRLine":
        return cls(
            text=str(payload.get("text", "")),
            score=payload.get("score"),
            bbox=payload.get("bbox"),
            poly=payload.get("poly"),
        )


@dataclass
class OCRResult:
    """一次 OCR 调用的完整结果。"""

    text: str                                  # 服务返回的完整文字（原文，含 \n）
    lines: list[OCRLine] = field(default_factory=list)
    width: int | None = None                   # 服务收到的图片尺寸
    height: int | None = None
    elapsed_ms: float | None = None            # 服务端推理耗时
    model: dict[str, Any] = field(default_factory=dict)
    source: str = ""                           # 图片来源标识（路径或 <bytes>）
    sent: EncodedImage | None = None           # 实际发送的图片（含缩放信息）
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def line_count(self) -> int:
        return len(self.lines)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    def ordered_text(self) -> str:
        """按服务返回的行顺序重新拼接文字；行数据缺失时退回原始 ``text``。"""
        if not self.lines:
            return self.text
        joined = "\n".join(line.text for line in self.lines if line.text)
        return joined or self.text

    def numbered_lines(self) -> str:
        """带行号的文字块，用于交给 VLM 时保留阅读顺序。"""
        rows = [line.text for line in self.lines] or self.text.splitlines()
        return "\n".join(f"{i:04d}| {row}" for i, row in enumerate(rows, 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "lines": [line.__dict__ for line in self.lines],
            "width": self.width,
            "height": self.height,
            "elapsed_ms": self.elapsed_ms,
            "model": self.model,
            "source": self.source,
            "sent_size": list(self.sent.size) if self.sent else None,
            "original_size": list(self.sent.original_size) if self.sent else None,
        }


class OCRService:
    """无状态的远程 OCR 客户端。

    参数
    ----
    endpoint:
        服务地址，默认取环境变量 ``OCR_SERVICE_URL``。
    scale:
        发送前的缩放比例，``0.5`` 表示分辨率减半。
    max_retries:
        临时错误（连接失败、超时、5xx）的重试次数（不含首次）。
    """

    def __init__(
        self,
        endpoint: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 2,
        backoff: float = 2.0,
        scale: float = 1.0,
        jpeg_quality: int = 90,
        include_polygons: bool = True,
        max_side: int | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.endpoint = (endpoint or DEFAULT_ENDPOINT).rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff = backoff
        self.scale = scale
        self.jpeg_quality = jpeg_quality
        self.include_polygons = include_polygons
        self.max_side = max_side
        self._session = session or requests.Session()

    # ------------------------------------------------------------------ 基础
    def health(self) -> dict[str, Any]:
        """检查远程 OCR 服务状态。"""
        url = f"{self.endpoint}/health"
        try:
            resp = self._session.get(url, timeout=min(self.timeout, 15))
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            raise OCRError(f"OCR 服务健康检查失败（{url}）：{exc}") from exc

    def prepare(self, image: ImageSource) -> EncodedImage:
        return prepare_image(
            image,
            scale=self.scale,
            jpeg_quality=self.jpeg_quality,
            max_side=self.max_side,
        )

    # ------------------------------------------------------------------ 调用
    def recognize(self, image: ImageSource, *, source_name: str | None = None) -> OCRResult:
        """对一张图片执行 OCR。

        ``image`` 可以是路径、``Path`` 或图片原始字节。返回的 ``OCRResult``
        保留服务返回的原始文字、行序、坐标和置信度，不做任何改写。
        """

        if isinstance(image, (str, Path)):
            source_label = str(image)
            name = source_name or Path(image).name
        else:
            source_label = source_name or "<bytes>"
            name = source_name or "image.jpg"

        try:
            sent = self.prepare(image)
        except ImagePrepError as exc:
            raise OCRError(f"图片预处理失败：{exc}") from exc

        url = f"{self.endpoint}/ocr"
        files = {"file": (name, sent.data, sent.mime)}
        data = {"include_polygons": "true" if self.include_polygons else "false"}

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                resp = self._session.post(url, files=files, data=data, timeout=self.timeout)
                if resp.status_code >= 500:
                    raise OCRError(f"OCR 服务返回 HTTP {resp.status_code}：{resp.text[:200]}")
                resp.raise_for_status()
                payload = resp.json()
                break
            except (requests.RequestException, OCRError, ValueError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise OCRError(f"OCR 调用失败（已重试 {attempt} 次）：{exc}") from exc
                time.sleep(self.backoff * (2**attempt))
        else:  # pragma: no cover - 循环必然 break 或 raise
            raise OCRError(f"OCR 调用失败：{last_error}")

        client_elapsed = time.perf_counter() - started
        return self._parse(payload, sent, source_label, client_elapsed, name)

    def recognize_text(self, image: ImageSource, *, source_name: str | None = None) -> str:
        """只取文字结果的便捷方法。"""
        return self.recognize(image, source_name=source_name).text

    # ------------------------------------------------------------------ 解析
    @staticmethod
    def _parse(
        payload: dict[str, Any],
        sent: EncodedImage,
        source_label: str,
        client_elapsed: float,
        name: str,
    ) -> OCRResult:
        if not isinstance(payload, dict):
            raise OCRError(f"OCR 返回结构异常：{type(payload).__name__}")
        if payload.get("success") is False:
            raise OCRError(f"OCR 服务报告失败：{payload.get('detail') or payload}")

        lines = [OCRLine.from_payload(item) for item in payload.get("lines") or []]
        result = OCRResult(
            text=str(payload.get("text") or ""),
            lines=lines,
            width=payload.get("width"),
            height=payload.get("height"),
            elapsed_ms=payload.get("elapsed_ms"),
            model=payload.get("model") or {},
            source=source_label,
            sent=sent,
            raw=payload,
        )
        if result.elapsed_ms is None:
            result.elapsed_ms = round(client_elapsed * 1000, 2)
        _ = name  # 文件名仅用于 multipart 表单，服务端的 filename 无持久化含义
        return result
