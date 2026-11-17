"""评测辅助：检索指标、事件统计与人工用例批跑。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from episodic_memory.orchestration import AskResult, Orchestrator

LOGGER = logging.getLogger("episodic.evaluation")


def result_metrics(result: AskResult, *, k: int = 20) -> dict[str, Any]:
    calls = result.calls or {}
    return {
        "question": result.question,
        "rounds": len(result.rounds),
        "queries": sum(len(record.queries) for record in result.rounds),
        "hits": len(result.hits),
        "top_k": k,
        "top_k_evidence": [hit.screenshot_id for hit in result.hits[:k]],
        "events": len(result.events),
        "event_screenshots": sum(len(event.get("screenshots") or [])
                                 for event in result.events),
        "sufficient": result.sufficient,
        "gaps": result.gaps,
        "elapsed_s": round(result.elapsed_s, 2),
        "calls": calls.get("calls", 0),
        "call_errors": None,
        "new_per_round": [record.stats.get("new") for record in result.rounds],
        "expanded_per_round": [record.stats.get("expanded") for record in result.rounds],
    }


def recall_at_k(expected: Sequence[str], predicted: Sequence[str], k: int) -> float | None:
    if not expected:
        return None
    top = set(predicted[:k])
    return round(len(top & set(expected)) / len(set(expected)), 4)


def precision_at_k(expected: Sequence[str], predicted: Sequence[str], k: int) -> float | None:
    if not predicted:
        return None
    top = predicted[:k]
    if not top:
        return None
    return round(len(set(top) & set(expected)) / len(top), 4)


def evaluate_cases(orchestrator: Orchestrator, cases: Sequence[dict[str, Any]],
                   *, top_k: int = 20, max_rounds: int | None = None) -> dict[str, Any]:
    rows = []
    for case in cases:
        question = str(case.get("question") or "").strip()
        if not question:
            continue
        result = orchestrator.ask(question, max_rounds=max_rounds)
        metrics = result_metrics(result, k=top_k)
        expected = [str(item) for item in case.get("expected_screenshot_ids") or []]
        predicted = [hit.screenshot_id for hit in result.hits]
        metrics["expected"] = len(expected)
        metrics["recall_at_k"] = recall_at_k(expected, predicted, top_k)
        metrics["precision_at_k"] = precision_at_k(expected, predicted, top_k)
        expected_terms = [str(item) for item in case.get("expected_terms") or []]
        if expected_terms:
            text = (result.answer or "") + "\n" + "\n".join(
                (event.get("summary") or "") for event in result.events)
            metrics["term_coverage"] = round(
                sum(1 for term in expected_terms if term in text) / len(expected_terms), 4)
        rows.append(metrics)
    recalls = [row["recall_at_k"] for row in rows if row["recall_at_k"] is not None]
    precisions = [row["precision_at_k"] for row in rows if row["precision_at_k"] is not None]
    summary = {
        "cases": len(rows),
        "avg_rounds": round(mean([row["rounds"] for row in rows]), 2) if rows else 0,
        "avg_hits": round(mean([row["hits"] for row in rows]), 1) if rows else 0,
        "avg_elapsed_s": round(mean([row["elapsed_s"] for row in rows]), 2) if rows else 0,
        "sufficient_rate": round(sum(1 for row in rows if row["sufficient"]) / len(rows), 3)
        if rows else 0,
        "recall_at_k": round(mean(recalls), 4) if recalls else None,
        "precision_at_k": round(mean(precisions), 4) if precisions else None,
        "rows": rows,
    }
    return summary


def write_evaluation(summary: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def aggregate(results: Sequence[AskResult], top_k: int = 20) -> dict[str, Any]:
    rows = [result_metrics(result, k=top_k) for result in results]
    return {
        "cases": len(rows),
        "avg_rounds": round(mean([row["rounds"] for row in rows]), 2) if rows else 0,
        "avg_hits": round(mean([row["hits"] for row in rows]), 1) if rows else 0,
        "avg_events": round(mean([row["events"] for row in rows]), 1) if rows else 0,
        "avg_elapsed_s": round(mean([row["elapsed_s"] for row in rows]), 2) if rows else 0,
        "sufficient_rate": round(sum(1 for row in rows if row["sufficient"]) / len(rows), 3)
        if rows else 0,
        "rows": rows,
    }


__all__ = ["aggregate", "evaluate_cases", "precision_at_k", "recall_at_k",
           "result_metrics", "write_evaluation"]
