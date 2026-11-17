"""VLM 适配器：把远程 Ollama 视觉模型包装成与业务解耦的引擎。

按项目要求，VLM 的输出是**一段不超过 300 token 的中文自然语言描述**
（不是 Markdown 章节）。本模块负责：

* 从 ``prompts/vlm_knowledge_extraction.md`` 读取提示词（不硬编码）；
* 每次调用同时传入「原始图片（按配置缩放）」和「完整 OCR 结果」；
* 生成结果的长度/格式质检，只提示、不改写内容。
"""

from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.scanner import ImageRecord
from src.utils import now_iso, parse_capture_time
from tools.vlm import MAX_OUTPUT_CHARS, MAX_OUTPUT_TOKENS, VLMError, VLMResult, VLMService


class VLMEngine:
    """Ollama + Qwen3-VL 适配器。"""

    name = "ollama_qwen3vl"

    def __init__(self, settings: Settings, *, service: VLMService | None = None) -> None:
        self.settings = settings
        cfg = settings.section("vlm")
        prompt_path = settings.path("paths.prompt")
        self.prompt_path = prompt_path
        if not prompt_path.is_file():
            raise SystemExit(f"提示词文件不存在：{prompt_path}")
        self.template = prompt_path.read_text(encoding="utf-8")
        self.max_output_tokens = int(cfg.get("num_predict", MAX_OUTPUT_TOKENS))
        self.service = service or VLMService(
            cfg.get("endpoint"),
            cfg.get("model"),
            timeout=float(cfg.get("timeout", 300)),
            max_retries=int(cfg.get("max_retries", 3)),
            backoff=float(cfg.get("retry_backoff", 3.0)),
            scale=float(cfg.get("scale", 0.5)),
            jpeg_quality=int(cfg.get("jpeg_quality", 90)),
            temperature=float(cfg.get("temperature", 0.2)),
            top_p=float(cfg.get("top_p", 0.9)),
            repeat_penalty=float(cfg.get("repeat_penalty", 1.05)),
            num_predict=self.max_output_tokens,
            num_ctx=int(cfg.get("num_ctx", 8192)),
            keep_alive=str(cfg.get("keep_alive", "30m")),
            max_side=int(cfg.get("max_side", 0)) or None,
            repair_overlong=bool(cfg.get("repair_overlong", True)),
            prompt_path=prompt_path,
        )

    # ------------------------------------------------------------------ 健康
    def check(self) -> str:
        self.service.ensure_model()
        cfg = self.settings.section("vlm")
        return (
            f"VLM 服务就绪 模型={self.service.model} "
            f"scale={cfg.get('scale')} 输出上限={self.max_output_tokens} tokens"
        )

    # ------------------------------------------------------------------ 调用
    def analyze(
        self,
        record: ImageRecord,
        ocr_text: str,
        *,
        capture_time: str | None = None,
    ) -> VLMResult:
        return self.service.analyze(
            record.path,
            ocr_text,
            image_id=record.stem,
            image_name=record.rel_path,
            capture_time=capture_time or parse_capture_time(record.name),
            prompt_template=self.template,
        )

    # ------------------------------------------------------------------ 渲染
    def render(self, record: ImageRecord, result: VLMResult, ocr_rel: str = "") -> str:
        """保存到 data/vlm_result 的最终文件：一段描述 +（可选）溯源注释。"""
        body = result.text.strip()
        if not self.settings.get("output.comment_footer", False):
            return body + "\n"
        footer = (
            f"\n\n<!-- source_image: {record.rel_path}; ocr_result: {ocr_rel}; "
            f"model: {result.model}; sent_size: "
            f"{result.sent.width if result.sent else '-'}x{result.sent.height if result.sent else '-'}; "
            f"output_tokens: {result.output_tokens}; repaired: {result.repaired}; "
            f"elapsed: {result.elapsed_s}s; generated_at: {now_iso()} -->\n"
        )
        return body + footer

    def quality_notes(self, result: VLMResult) -> list[str]:
        """返回质检提示（不修改模型输出）。"""
        notes: list[str] = []
        if result.output_tokens is not None and result.output_tokens > self.max_output_tokens:
            notes.append(f"输出 {result.output_tokens} tokens，超过上限 {self.max_output_tokens}")
        if result.done_reason == "length":
            notes.append("生成被 num_predict 截断（done_reason=length）")
        if not result.within_limit(self.max_output_tokens):
            notes.append(f"输出长度超限（{len(result.text)} 字符）")
        if "#" in result.text[:3] or "## " in result.text:
            notes.append("输出中仍含 Markdown 标题")
        if "\n" in result.text.strip():
            notes.append("输出不是单段文本")
        if len(result.text) < 30:
            notes.append(f"输出过短（{len(result.text)} 字符）")
        elif len(result.text) > MAX_OUTPUT_CHARS:
            notes.append(f"输出偏长（{len(result.text)} 字符）")
        return notes


__all__ = ["VLMEngine", "VLMError", "VLMResult"]
