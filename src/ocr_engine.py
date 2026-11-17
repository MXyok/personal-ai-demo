"""OCR 适配器：把远程 OCR 接口包装成与业务解耦的引擎。

业务层只依赖 :class:`OCREngine` 的 ``extract()`` / ``render_markdown()``，
未来更换 OCR 服务时只需替换本文件（或注入另一个实现了相同方法的对象）。
OCR 阶段不做任何语义总结，原文按服务返回顺序完整保留。
"""

from __future__ import annotations

import re
from pathlib import Path

from src.config import Settings
from src.scanner import ImageRecord
from src.utils import human_bytes
from tools.ocr import OCRError, OCRResult, OCRService

LOW_SCORE_THRESHOLD = 0.60
_COMPLETE_TEXT_RE = re.compile(
    r"##\s*Complete OCR Text\s*\n+(.*?)\n+##\s*Text Blocks", re.S
)


class OCREngine:
    """PP-OCRv5 HTTP 服务适配器。"""

    name = "ppocrv5_http"

    def __init__(self, settings: Settings, *, service: OCRService | None = None) -> None:
        self.settings = settings
        ocr_cfg = settings.section("ocr")
        self.scale = float(ocr_cfg.get("scale", 1.0))
        self.service = service or OCRService(
            ocr_cfg.get("endpoint"),
            timeout=float(ocr_cfg.get("timeout", 120)),
            max_retries=int(ocr_cfg.get("max_retries", 3)),
            backoff=float(ocr_cfg.get("retry_backoff", 2.0)),
            scale=self.scale,
            jpeg_quality=int(ocr_cfg.get("jpeg_quality", 90)),
            include_polygons=bool(ocr_cfg.get("include_polygons", True)),
            max_side=int(ocr_cfg.get("max_side", 0)) or None,
        )

    # ------------------------------------------------------------------ 健康
    def check(self) -> str:
        health = self.service.health()
        model = health.get("model") or health.get("models") or {}
        device = health.get("device", "")
        ready = health.get("ready")
        return f"OCR 服务就绪={ready} 模型={model} 设备={device}"

    # ------------------------------------------------------------------ 调用
    def extract(self, record: ImageRecord) -> OCRResult:
        return self.service.recognize(record.path, source_name=record.name)

    # ------------------------------------------------------------------ 渲染
    def render_markdown(self, record: ImageRecord, result: OCRResult) -> str:
        """按项目规定的格式生成 OCR Markdown。"""

        sent = result.sent
        info_lines = [
            f"- Image ID: `{record.stem}`",
            f"- Original Path: `{record.rel_path}`",
            f"- Image Size: {record.size_text} 像素",
        ]
        if sent is not None:
            if (sent.width, sent.height) != (sent.original_width, sent.original_height):
                info_lines.append(
                    f"- Sent Size: {sent.width}×{sent.height} 像素"
                    f"（发送前缩小为 {sent.describe_scale()}，{len(sent.data) / 1024:.0f} KB）"
                )
            else:
                info_lines.append(
                    f"- Sent Size: {sent.width}×{sent.height} 像素（原分辨率，{len(sent.data) / 1024:.0f} KB）"
                )
        info_lines.extend(
            [
                f"- File Size: {human_bytes(record.size_bytes)}",
                f"- Image Format: {record.image_format or record.suffix.lstrip('.')}",
                f"- OCR Engine: {result.model.get('name', self.name)}"
                f"（{result.model.get('device', '未知设备')}）",
                f"- OCR Elapsed: {result.elapsed_ms / 1000:.2f} s" if result.elapsed_ms else "",
            ]
        )
        info_block = "\n".join(line for line in info_lines if line)

        text_block = result.text.strip() or "（未识别到文字）"
        blocks = self._render_text_blocks(result)
        issues = self._render_issues(result)

        return (
            "# OCR Extraction Result\n\n"
            "## Image Information\n\n"
            f"{info_block}\n\n"
            "## Complete OCR Text\n\n"
            f"{text_block}\n\n"
            "## Text Blocks\n\n"
            f"{blocks}\n\n"
            "## OCR Issues\n\n"
            f"{issues}\n"
        )

    @staticmethod
    def _render_text_blocks(result: OCRResult) -> str:
        if not result.lines:
            rows = [line for line in result.text.splitlines() if line.strip()]
            if not rows:
                return "（无文字块）"
            return "\n".join(f"{idx:04d} | {row}" for idx, row in enumerate(rows, 1))

        rows = []
        for idx, line in enumerate(result.lines, 1):
            parts = [f"{idx:04d}"]
            if line.bbox and len(line.bbox) == 4:
                x1, y1, x2, y2 = line.bbox
                parts.append(f"[x={int(x1)},y={int(y1)},{int(x2 - x1)}×{int(y2 - y1)}]")
            if line.score is not None:
                parts.append(f"score={line.score:.3f}")
            parts.append(line.text)
            rows.append(" | ".join(parts[:2] + [" ".join(parts[2:])]) if len(parts) > 2 else " | ".join(parts))
        return "\n".join(rows)

    @staticmethod
    def _render_issues(result: OCRResult) -> str:
        problems: list[str] = []
        if result.is_empty:
            problems.append("- 服务未识别到任何文字（图片可能是纯图像内容或文字过小/过淡）。")
        low = [line for line in result.lines if line.score is not None and line.score < LOW_SCORE_THRESHOLD]
        if low:
            preview = "；".join(f"「{line.text}」({line.score:.2f})" for line in low[:10])
            problems.append(f"- 置信度低于 {LOW_SCORE_THRESHOLD:.2f} 的文字行 {len(low)} 行：{preview}")
        if result.sent is not None and result.sent.scale < 1.0:
            problems.append(
                f"- 本次 OCR 使用的是缩小后的图片（{result.sent.width}×{result.sent.height}），"
                "极小字号文字可能被漏识别。"
            )
        if not problems:
            problems.append("- 服务未报告异常，未发现明显的漏识别或乱序问题（仍需下游 VLM 结合原图复核）。")
        return "\n".join(problems)

    # ------------------------------------------------------------------ 反向解析
    @staticmethod
    def extract_complete_text(markdown: str) -> str:
        """从 OCR Markdown 中取回「Complete OCR Text」原文，供 VLM 使用。"""
        match = _COMPLETE_TEXT_RE.search(markdown)
        if match:
            text = match.group(1).strip()
            return "" if text == "（未识别到文字）" else text
        return ""
