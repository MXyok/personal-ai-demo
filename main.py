#!/usr/bin/env python3
"""单张图片多模态语义描述 —— 调用示例。

处理流程与文档严格一致：

1. **Step 1 OCR**：调用远程 OCR 服务（``http://192.168.0.215:11433``），取得图片的
   完整文字（保留原始行序，不做任何语义总结）；
2. **Step 2 VLM**：把「原始图片」和「完整 OCR 结果」一起交给远程 VLM
   （``http://192.168.0.215:11434``，``qwen3-vl-8b-local:latest``），生成
   **一段不超过 300 token 的中文自然语言描述**（无标题、无列表、无 JSON）；
3. 结果保存到 ``data/vlm_result/``，OCR 原文保存到 ``data/ocr_result/``。

用法::

    python3 main.py data/raw_img/20261027_1714_10.jpg
    python3 main.py data/raw_img/20261027_1714_10.jpg --out /tmp/desc.txt
    python3 main.py data/raw_img/20261027_1714_10.jpg --print-ocr

说明：

* 图片在发送前会按比例缩小（``--vlm-scale`` 默认 0.5，即分辨率减半），缩放只发生在
  内存中，不修改原始图片；
* 两个接口都是无状态调用：图片和文本随请求体发送，远程服务只做推理、不保存任何数据，
  所有结果都写在本机。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import atomic_write_text, parse_capture_time  # noqa: E402
from tools.ocr import OCRError, OCRResult, OCRService  # noqa: E402
from tools.vlm import MAX_OUTPUT_TOKENS, VLMError, VLMService  # noqa: E402


def render_ocr_markdown(image_path: Path, result: OCRResult) -> str:
    """示例用的 OCR 结果 Markdown（批量流水线使用 src/ocr_engine.py 的更完整版本）。"""

    rows = [
        "# OCR Extraction Result",
        "",
        "## Image Information",
        "",
        f"- Image ID: `{image_path.stem}`",
        f"- Original Path: `{image_path}`",
        f"- Image Size: {result.sent.original_width}×{result.sent.original_height} 像素"
        if result.sent
        else "- Image Size: 未知",
        f"- Sent Size: {result.width}×{result.height} 像素"
        f"（{result.sent.describe_scale() if result.sent else '未知'}）",
        f"- OCR Elapsed: {(result.elapsed_ms or 0) / 1000:.2f} s",
        "",
        "## Complete OCR Text",
        "",
        result.text.strip() or "（未识别到文字）",
        "",
        "## Text Blocks",
        "",
    ]
    if result.lines:
        for index, line in enumerate(result.lines, 1):
            score = f"{line.score:.3f}" if line.score is not None else "-"
            rows.append(f"{index:04d} | score={score} | {line.text}")
    else:
        rows.append("（无文字块）")
    rows.extend(["", "## OCR Issues", ""])
    low = [ln for ln in result.lines if ln.score is not None and ln.score < 0.6]
    if result.is_empty:
        rows.append("- 服务未识别到任何文字。")
    if low:
        rows.append(f"- 置信度低于 0.60 的行 {len(low)} 行：" + "；".join(f"「{ln.text}」" for ln in low[:10]))
    if not result.is_empty and not low:
        rows.append("- 未发现明显识别问题。")
    rows.append("")
    return "\n".join(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="单张图片 OCR + VLM 语义描述示例",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", help="图片路径，例如 data/raw_img/20261027_1714_10.jpg")
    parser.add_argument("--out", default=None, help="语义描述输出路径（默认 data/vlm_result/<文件名>.md）")
    parser.add_argument("--ocr-out", default=None, help="OCR 原文输出路径（默认 data/ocr_result/<文件名>.md）")
    parser.add_argument("--no-save", action="store_true", help="只打印，不写文件")
    parser.add_argument("--print-ocr", action="store_true", help="同时把 OCR 原文打印到 stderr")
    parser.add_argument("--ocr-endpoint", default=None, help="OCR 服务地址")
    parser.add_argument("--vlm-endpoint", default=None, help="VLM 服务地址")
    parser.add_argument("--model", default=None, help="VLM 模型名")
    parser.add_argument("--ocr-scale", type=float, default=1.0, help="OCR 输入图片缩放比例（1.0=原分辨率）")
    parser.add_argument("--vlm-scale", type=float, default=0.5, help="VLM 输入图片缩放比例（0.5=分辨率减半）")
    parser.add_argument("--num-predict", type=int, default=MAX_OUTPUT_TOKENS,
                        help="VLM 最大生成 token 数（要求 ≤300）")
    parser.add_argument("--no-repair", action="store_true", help="输出超长时不追加压缩调用")
    parser.add_argument("--ocr-timeout", type=float, default=120.0, help="OCR 请求超时（秒）")
    parser.add_argument("--vlm-timeout", type=float, default=300.0, help="VLM 请求超时（秒）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"错误：图片不存在 -> {image_path}", file=sys.stderr)
        return 2

    stem = image_path.stem
    ocr_path = Path(args.ocr_out) if args.ocr_out else PROJECT_ROOT / "data" / "ocr_result" / f"{stem}.md"
    vlm_path = Path(args.out) if args.out else PROJECT_ROOT / "data" / "vlm_result" / f"{stem}.md"

    # ------------------------------------------------------------ Step 1: OCR
    print(f"[1/2] OCR 识别：{image_path}", file=sys.stderr)
    ocr_service = OCRService(
        args.ocr_endpoint,
        timeout=args.ocr_timeout,
        max_retries=2,
        scale=args.ocr_scale,
    )
    started = time.perf_counter()
    try:
        ocr_result = ocr_service.recognize(image_path, source_name=image_path.name)
    except OCRError as exc:
        print(f"OCR 失败：{exc}", file=sys.stderr)
        return 1
    ocr_elapsed = time.perf_counter() - started
    sent = ocr_result.sent
    print(
        f"      OCR 完成：{ocr_result.line_count} 行，{len(ocr_result.text)} 字符，"
        f"发送尺寸 {sent.width}×{sent.height}（原图 {sent.original_width}×{sent.original_height}），"
        f"耗时 {ocr_elapsed:.2f}s",
        file=sys.stderr,
    )
    if args.print_ocr:
        print("--- OCR 原文 ---", file=sys.stderr)
        print(ocr_result.text, file=sys.stderr)
        print("--- OCR 原文结束 ---", file=sys.stderr)

    if not args.no_save:
        atomic_write_text(ocr_path, render_ocr_markdown(image_path, ocr_result))
        print(f"      OCR 原文已保存：{ocr_path}", file=sys.stderr)

    # ------------------------------------------------------------ Step 2: VLM
    print("[2/2] VLM 语义理解（图片 + 完整 OCR 结果）……", file=sys.stderr)
    vlm_service = VLMService(
        args.vlm_endpoint,
        args.model,
        timeout=args.vlm_timeout,
        max_retries=2,
        scale=args.vlm_scale,
        num_predict=args.num_predict,
        repair_overlong=not args.no_repair,
    )
    started = time.perf_counter()
    try:
        result = vlm_service.analyze(
            image_path,
            ocr_result,
            image_id=stem,
            image_name=image_path.name,
            capture_time=parse_capture_time(image_path.name),
        )
    except VLMError as exc:
        print(f"VLM 失败：{exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    print(
        f"      VLM 完成：{len(result.text)} 字符，输出 {result.output_tokens} tokens"
        f"（上限 {MAX_OUTPUT_TOKENS}），提示 {result.prompt_tokens} tokens，"
        f"耗时 {elapsed:.1f}s（{result.tokens_per_second or 0} tok/s）"
        + ("，已压缩一次" if result.repaired else ""),
        file=sys.stderr,
    )
    if result.done_reason == "length":
        print("      警告：生成被 num_predict 截断（done_reason=length）", file=sys.stderr)
    if not result.within_limit(MAX_OUTPUT_TOKENS):
        print(f"      警告：输出超过 {MAX_OUTPUT_TOKENS} tokens 上限", file=sys.stderr)
    if "\n" in result.text.strip():
        print("      警告：输出不是单段文本", file=sys.stderr)

    if not args.no_save:
        atomic_write_text(vlm_path, result.text.strip() + "\n")
        print(f"      语义描述已保存：{vlm_path}", file=sys.stderr)

    # stdout 只输出最终描述，便于重定向到文件
    print(result.text.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
