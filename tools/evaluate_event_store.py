"""对事件库运行版本做事后语义评分与成本统计；标签只在推理结束后读取。"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from src.config import Settings
from src.utils import atomic_write_text
from tools.evaluate_events import match_boundaries
from tools.event_store import EventStore


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _score_case(store: EventStore, stream_id: str, clip: Path,
                run_id: str | None = None) -> dict[str, Any]:
    stream = store.get_stream(stream_id)
    run = store.get_run(run_id) if run_id else store.active_run(stream_id)
    if run is None:
        raise ValueError(f"没有运行版本：{stream_id}")
    rows = _read_rows(clip / "frames.jsonl")
    labels = json.loads((clip / "labels.json").read_text(encoding="utf-8"))
    frames = store.query(
        "SELECT seq, capture_utc, frame_id, sha256 FROM run_frames WHERE run_id = ? ORDER BY seq",
        (run["run_id"],),
    )
    if len(frames) != len(rows):
        raise ValueError(f"{stream_id} 帧数 {len(frames)} 与标签 {len(rows)} 不一致")
    times = {int(row["seq"]): datetime.fromisoformat(row["capture_utc"]) for row in frames}
    events = store.query(
        "SELECT event_id, start_seq, end_seq, status, summary, summary_state, continues_from"
        " FROM events WHERE run_id = ? ORDER BY start_seq", (run["run_id"],)
    )
    gold = [int(event["start_seq"]) for event in labels["events"][1:]]
    predicted = [int(event["start_seq"]) for event in events if int(event["start_seq"]) > 1]
    exact = match_boundaries(gold, predicted, times, 0, 0)
    tolerant = match_boundaries(gold, predicted, times, 1, 2)
    checkpoint = store.checkpoint(run["run_id"])
    assignments = store.query(
        "SELECT status, COUNT(*) AS n FROM frame_assignments WHERE run_id = ? GROUP BY status",
        (run["run_id"],),
    )
    assignment_counts = {row["status"]: int(row["n"]) for row in assignments}
    facts = store.query(
        "SELECT f.fact_id, f.status, COUNT(fe.frame_id) AS evidence FROM facts f"
        " LEFT JOIN fact_evidence fe ON fe.run_id=f.run_id AND fe.fact_id=f.fact_id"
        " WHERE f.run_id = ? GROUP BY f.fact_id, f.status", (run["run_id"],)
    )
    fact_evidence_missing = sum(1 for row in facts
                                if row["status"] == "active" and int(row["evidence"]) == 0)
    reviews = store.query(
        "SELECT * FROM review_items WHERE run_id = ?", (run["run_id"],)
    )
    failures = store.query(
        "SELECT * FROM failures WHERE run_id = ?", (run["run_id"],)
    )
    calls = store.query(
        "SELECT stage, status, elapsed_ms, input_tokens, output_tokens, request_json"
        " FROM call_attempts WHERE run_id = ?", (run["run_id"],)
    )
    call_summary: Counter = Counter()
    stage_summary: dict[str, dict[str, Any]] = {}
    latencies: list[int] = []
    ocr_supplements = 0
    for call in calls:
        call_summary[call["status"]] += 1
        stage = stage_summary.setdefault(call["stage"], {
            "attempts": 0, "ok": 0, "invalid": 0, "transport_error": 0,
            "elapsed_ms": 0, "input_tokens": 0, "output_tokens": 0,
        })
        stage["attempts"] += 1
        stage[call["status"]] = stage.get(call["status"], 0) + 1
        stage["elapsed_ms"] += int(call["elapsed_ms"] or 0)
        stage["input_tokens"] += int(call["input_tokens"] or 0)
        stage["output_tokens"] += int(call["output_tokens"] or 0)
        if call["elapsed_ms"] is not None:
            latencies.append(int(call["elapsed_ms"]))
        try:
            request = json.loads(call["request_json"])
            if "supplementary_ocr" in (request.get("context") or {}):
                ocr_supplements += 1
        except (json.JSONDecodeError, TypeError):
            pass
    latency_sorted = sorted(latencies)
    p95 = latency_sorted[int(len(latency_sorted) * 0.95) - 1] if latency_sorted else 0
    export = None
    current_path = store.export_root / stream_id / run["run_id"] / "current.json"
    if current_path.is_file():
        export = json.loads(current_path.read_text(encoding="utf-8"))
    return {
        "stream_id": stream_id,
        "run_id": run["run_id"],
        "run_status": run["status"],
        "stream_status": stream["status"],
        "stream_pause_reason": stream["pause_reason"],
        "clip_id": clip.name,
        "frames": len(frames),
        "observed_seq": int(checkpoint["observed_seq"]),
        "stable_seq": int(checkpoint["stable_seq"]),
        "state_version": int(checkpoint["state_version"]),
        "gold_starts": gold,
        "predicted_starts": predicted,
        "exact": exact,
        "tolerant": tolerant,
        "events": [dict(event) for event in events],
        "labeled_events": labels["events"],
        "assignments": assignment_counts,
        "confirmed_ratio": round(
            assignment_counts.get("confirmed", 0) / max(1, len(frames)), 4
        ),
        "facts": len(facts),
        "active_facts": sum(1 for row in facts if row["status"] == "active"),
        "corrected_facts": sum(1 for row in facts if row["status"] == "corrected"),
        "active_facts_without_evidence": fact_evidence_missing,
        "summary_ready": sum(1 for event in events if event["summary_state"] == "ready"),
        "reviews": [dict(row) for row in reviews],
        "failures": [dict(row) for row in failures],
        "calls": {
            "attempts": len(calls),
            "by_status": dict(call_summary),
            "by_stage": stage_summary,
            "ocr_supplements": ocr_supplements,
            "elapsed_ms_total": sum(int(row["elapsed_ms"] or 0) for row in calls),
            "input_tokens": sum(int(row["input_tokens"] or 0) for row in calls),
            "output_tokens": sum(int(row["output_tokens"] or 0) for row in calls),
            "latency_ms_median": int(median(latencies)) if latencies else 0,
            "latency_ms_p95": p95,
        },
        "export": export,
        "run_dir": str(store.export_root / stream_id / run["run_id"]),
    }


def _micro(cases: list[dict[str, Any]]) -> dict[str, Any]:
    result = Counter()
    for case in cases:
        for mode in ("exact", "tolerant"):
            for key in ("matches", "missed", "extra"):
                result[f"{mode}_{key}"] += len(case[mode][key])
    for mode in ("exact", "tolerant"):
        tp = result[f"{mode}_matches"]
        fp = result[f"{mode}_extra"]
        fn = result[f"{mode}_missed"]
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else None)
        result[f"{mode}_precision"] = round(precision, 4) if precision is not None else None
        result[f"{mode}_recall"] = round(recall, 4) if recall is not None else None
        result[f"{mode}_f1"] = round(f1, 4) if f1 is not None else None
    return dict(result)


def evaluate(settings: Settings, cases: dict[str, dict[str, Any]], output: Path) -> dict[str, Any]:
    store = EventStore(settings)
    scored = []
    for name, case in cases.items():
        clip = (Path(case["clip"]) if Path(case["clip"]).is_absolute()
                else settings.root / case["clip"])
        scored.append(_score_case(store, case["stream_id"], clip, case.get("run_id")))
    total_frames = sum(case["frames"] for case in scored)
    total_confirmed = sum(case["assignments"].get("confirmed", 0) for case in scored)
    total_pending = sum(case["assignments"].get("pending", 0) for case in scored)
    total_calls = sum(case["calls"]["attempts"] for case in scored)
    result = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "case_count": len(scored),
        "frame_count": total_frames,
        "confirmed_frames": total_confirmed,
        "pending_frames": total_pending,
        "confirmed_ratio": round(total_confirmed / max(1, total_frames), 4),
        "paused_streams": sum(1 for case in scored if case["stream_status"] == "paused"),
        "review_count": sum(len(case["reviews"]) for case in scored),
        "fact_count": sum(case["facts"] for case in scored),
        "active_fact_count": sum(case["active_facts"] for case in scored),
        "active_facts_without_evidence": sum(
            case["active_facts_without_evidence"] for case in scored
        ),
        "summary_ready": sum(case["summary_ready"] for case in scored),
        "event_count": sum(len(case["events"]) for case in scored),
        "calls": {
            "attempts": total_calls,
            "by_status": dict(sum((Counter(case["calls"]["by_status"]) for case in scored),
                                  Counter())),
            "input_tokens": sum(case["calls"]["input_tokens"] for case in scored),
            "output_tokens": sum(case["calls"]["output_tokens"] for case in scored),
            "elapsed_ms_total": sum(case["calls"]["elapsed_ms_total"] for case in scored),
            "ocr_supplements": sum(case["calls"]["ocr_supplements"] for case in scored),
        },
        "micro": _micro(scored),
        "cases": scored,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def render_markdown(result: dict[str, Any]) -> str:
    micro = result["micro"]
    lines = [
        "# 真实 VLM 语义评估报告",
        "",
        f"生成时间：{result['generated_at']}",
        "",
        "标签仅在推理完成后读取；推理入口不读取 labels.json。",
        "",
        "## 汇总",
        "",
        f"- 片段数：{result['case_count']}，帧数：{result['frame_count']}，事件数：{result['event_count']}",
        f"- 确认归属帧：{result['confirmed_frames']}（{result['confirmed_ratio']:.2%}），待定：{result['pending_frames']}",
        f"- 暂停流：{result['paused_streams']}，复核项：{result['review_count']}",
        f"- 有效事实：{result['active_fact_count']}，无证据有效事实：{result['active_facts_without_evidence']}",
        f"- 摘要 ready：{result['summary_ready']} / {result['event_count']}",
        f"- 模型调用尝试：{result['calls']['attempts']}，输入 token：{result['calls']['input_tokens']}，"
        f"输出 token：{result['calls']['output_tokens']}，补 OCR：{result['calls']['ocr_supplements']}",
        "",
        "## 边界指标",
        "",
        "| 口径 | 命中 | 漏切 | 误切 | Precision | Recall | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mode, label in (("exact", "精确"), ("tolerant", "±1 帧且 ≤2 秒")):
        lines.append(
            f"| {label} | {micro[f'{mode}_matches']} | {micro[f'{mode}_missed']} | "
            f"{micro[f'{mode}_extra']} | {micro[f'{mode}_precision']} | "
            f"{micro[f'{mode}_recall']} | {micro[f'{mode}_f1']} |"
        )
    lines += ["", "## 分片段", "",
              "| 流 | 片段 | 帧 | 人工起点 | 预测起点 | 精确漏切 | 精确误切 | 确认率 | 事件数 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for case in result["cases"]:
        lines.append(
            f"| {case['stream_id']} | {case['clip_id']} | {case['frames']} | "
            f"{case['gold_starts']} | {case['predicted_starts']} | "
            f"{case['exact']['missed']} | {case['exact']['extra']} | "
            f"{case['confirmed_ratio']:.2%} | {len(case['events'])} |"
        )
    lines += ["", "## 调用成本", "",
              "| 阶段 | 尝试 | 成功 | 无效 | 传输失败 | 耗时 ms | 输入 token | 输出 token |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    stage_totals: dict[str, dict[str, int]] = {}
    for case in result["cases"]:
        for stage, stats in case["calls"]["by_stage"].items():
            target = stage_totals.setdefault(stage, Counter())
            for key in ("attempts", "ok", "invalid", "transport_error", "elapsed_ms",
                        "input_tokens", "output_tokens"):
                target[key] += int(stats.get(key, 0))
    for stage in sorted(stage_totals):
        stats = stage_totals[stage]
        lines.append(
            f"| {stage} | {stats.get('attempts',0)} | {stats.get('ok',0)} | "
            f"{stats.get('invalid',0)} | {stats.get('transport_error',0)} | "
            f"{stats.get('elapsed_ms',0)} | {stats.get('input_tokens',0)} | "
            f"{stats.get('output_tokens',0)} |"
        )
    lines += ["", "## 事件摘要与事实", ""]
    for case in result["cases"]:
        lines.append(f"### {case['stream_id']} · {case['clip_id']}")
        lines.append("")
        for event in case["events"]:
            lines.append(
                f"- `{event['event_id']}` seq {event['start_seq']}–{event['end_seq'] or '…'} "
                f"[{event['summary_state']}] {event['summary']}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cases", required=True, help="JSON: {name: {stream_id, clip, run_id?}}")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    settings = Settings.load(args.config)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    output = Path(args.output) if args.output else (
        settings.path("events.export_root").parent / "evaluation.json"
    )
    result = evaluate(settings, cases, output)
    report = output.with_name("语义评估报告.md")
    atomic_write_text(report, render_markdown(result))
    print(json.dumps({"evaluation": str(output), "report": str(report),
                      "micro": result["micro"],
                      "confirmed_ratio": result["confirmed_ratio"],
                      "calls": result["calls"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
