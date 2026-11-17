"""真实查询集执行与评分（只在推理结束后读取 expected 标签）。

运行（服务已启动）::

    .venv_retrieval/bin/python -m tools.retrieval_acceptance \
        --batch data/retrieval_acceptance/20261111_web --base http://127.0.0.1:8765

输出：
* predictions.jsonl（逐题原始计划/卡片/回答/引用/时延）
* logs/<case>.sse.jsonl（原始 SSE）
* metrics.json / report.md（推理完成后才评分）
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _client(base: str):
    import httpx

    return httpx.Client(base_url=base.rstrip("/"), timeout=httpx.Timeout(180.0, connect=10.0), trust_env=False)


def _stream_events(client, request_id: str, raw_path: Path, timeout: float = 180.0) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    started = time.monotonic()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as raw:
        with client.stream("GET", f"/api/requests/{request_id}/events?after=0") as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f"SSE timeout after {timeout}s")
                if line == "":
                    if current:
                        current["_at_ms"] = int((time.monotonic() - started) * 1000)
                        events.append(current)
                        raw.write(json.dumps(current, ensure_ascii=False) + "\n")
                        current = {}
                        if events[-1].get("event") == "done":
                            break
                    continue
                if line.startswith("id: "):
                    current["id"] = int(line[4:])
                elif line.startswith("event: "):
                    current["event"] = line[7:]
                elif line.startswith("data: "):
                    try:
                        current["data"] = json.loads(line[6:])
                    except json.JSONDecodeError:
                        current["data"] = {"raw": line[6:]}
    return events


def run(batch: Path, base: str, *, limit: int | None = None, skip_followups: bool = False) -> None:
    rows = [json.loads(line) for line in (batch / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if skip_followups:
        rows = [row for row in rows if row.get("turn", 1) == 1]
    if limit:
        rows = rows[:limit]
    client = _client(base)
    conversations: dict[str, str] = {}
    predictions_path = batch / "predictions.jsonl"
    logs = batch / "logs"
    with predictions_path.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, start=1):
            case_id = row["case_id"]
            session = row.get("session_id") or case_id
            if session not in conversations:
                response = client.post("/api/conversations", json={"title": f"验收 {session}"})
                response.raise_for_status()
                conversations[session] = response.json()["conversation_id"]
            conversation_id = conversations[session]
            payload = {
                "question": row["question"],
                "client_request_id": str(uuid.uuid5(uuid.NAMESPACE_URL, "acceptance:" + case_id)),
                "timezone": row.get("timezone") or "Asia/Shanghai",
                "filters": row.get("filters") or {},
            }
            t0 = time.monotonic()
            prediction: dict[str, Any] = {
                "case_id": case_id, "group": row.get("group"), "session_id": session,
                "turn": row.get("turn", 1), "question": row["question"], "filters": payload["filters"],
                "conversation_id": conversation_id,
            }
            try:
                response = client.post(f"/api/conversations/{conversation_id}/queries", json=payload)
                post_ms = int((time.monotonic() - t0) * 1000)
                if response.status_code >= 400:
                    prediction.update({"error": f"HTTP {response.status_code}", "body": response.text[:1000]})
                else:
                    created = response.json()
                    request_id = created["request_id"]
                    prediction["request_id"] = request_id
                    prediction["post_ms"] = post_ms
                    events = _stream_events(client, request_id, logs / f"{case_id}.sse.jsonl")
                    prediction["sse_types"] = [event.get("event") for event in events]
                    cards_data = next((event["data"] for event in events if event.get("event") == "cards"), None)
                    cites_data = next((event["data"] for event in events if event.get("event") == "citations"), None)
                    clari_data = next((event["data"] for event in events if event.get("event") == "clarification"), None)
                    done_data = next((event["data"] for event in events if event.get("event") == "done"), None)
                    cards_event = next((event for event in events if event.get("event") == "cards"), None)
                    cites_event = next((event for event in events if event.get("event") == "citations"), None)
                    done_event = next((event for event in events if event.get("event") == "done"), None)
                    prediction["cards_at_ms"] = cards_event.get("_at_ms") if cards_event else None
                    prediction["answer_at_ms"] = cites_event.get("_at_ms") if cites_event else None
                    prediction["sse_done_at_ms"] = done_event.get("_at_ms") if done_event else None
                    prediction["total_hits"] = (cards_data or {}).get("total_hits")
                    prediction["count_status"] = (cards_data or {}).get("count_status")
                    prediction["ranking"] = (cards_data or {}).get("ranking")
                    prediction["retrieval_mode"] = (cards_data or {}).get("retrieval_mode")
                    prediction["coverage"] = (cards_data or {}).get("coverage")
                    raw_cards = list((cards_data or {}).get("cards") or [])
                    snapshot_id = (cards_data or {}).get("query_snapshot_id")
                    if snapshot_id and len(raw_cards) < 20 and (prediction.get("total_hits") or 0) > len(raw_cards):
                        try:
                            more = client.get(
                                f"/api/queries/{snapshot_id}/cards",
                                params={"cursor": len(raw_cards), "limit": min(10, 20 - len(raw_cards))},
                            ).json()
                            raw_cards.extend(more.get("cards") or [])
                        except Exception:
                            pass
                    prediction["cards"] = [
                        {
                            "event_id": card.get("event_id"), "event_version_id": card.get("event_version_id"),
                            "time": card.get("matched_observed_time"), "summary": card.get("summary"),
                            "score": card.get("score"), "facts": card.get("matched_facts"),
                        }
                        for card in raw_cards
                    ]
                    prediction["answer"] = (cites_data or {}).get("text")
                    prediction["mode"] = (cites_data or {}).get("mode")
                    prediction["verification_status"] = (cites_data or {}).get("verification_status")
                    prediction["claims"] = (cites_data or {}).get("claims")
                    prediction["citations"] = (cites_data or {}).get("citations")
                    prediction["answer_elapsed_ms"] = (cites_data or {}).get("elapsed_ms")
                    prediction["clarification"] = clari_data
                    prediction["done"] = done_data
                    prediction["request_status"] = client.get(f"/api/requests/{request_id}").json().get("request")
            except Exception as exc:  # noqa: BLE001
                prediction["error"] = f"{type(exc).__name__}: {exc}"
            prediction["wall_ms"] = int((time.monotonic() - t0) * 1000)
            output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            output.flush()
            print(f"[{index}/{len(rows)}] {case_id} hits={prediction.get('total_hits')} mode={prediction.get('mode')} wall={prediction.get('wall_ms')}ms")
    client.close()


# ---------------------------------------------------------------------- 评分
def _ndcg(relevances: list[int]) -> float:
    dcg = sum((2 ** rel - 1) / math.log2(index + 2) for index, rel in enumerate(relevances[:10]))
    ideal = sorted(relevances, reverse=True)[:10]
    idcg = sum((2 ** rel - 1) / math.log2(index + 2) for index, rel in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def evaluate(batch: Path) -> dict[str, Any]:
    labels = {row["case_id"]: row for row in (json.loads(line) for line in (batch / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    predictions = [json.loads(line) for line in (batch / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    per_case = []
    for pred in predictions:
        label = labels.get(pred["case_id"], {})
        expected = label.get("expected") or {}
        group = label.get("group")
        cards = pred.get("cards") or []
        retrieved = [card.get("event_id") for card in cards]
        relevant = {item["event_id"]: item.get("relevance", 1) for item in expected.get("relevant_events") or []}
        recall = len([event_id for event_id in retrieved[:20] if event_id in relevant]) / len(relevant) if relevant else None
        mrr = next((1.0 / (index + 1) for index, event_id in enumerate(retrieved[:10]) if event_id in relevant), 0.0) if relevant else None
        ndcg = _ndcg([relevant.get(event_id, 0) for event_id in retrieved[:10]]) if relevant else None
        if group == "overview":
            # 概览标签是示例性关键事件，不是范围内全部相关事件；不用 Recall 评分，
            # 由覆盖说明与人工核查判断。
            recall = mrr = ndcg = None
        latest_ok = None
        expected_fact = expected.get("latest_fact_id")
        if expected_fact:
            top = cards[0] if cards else None
            facts = {fact.get("fact_id"): fact for fact in (top or {}).get("facts") or []}
            latest_ok = bool(
                top and facts.get(expected_fact)
                and top.get("time") == (facts.get(expected_fact) or {}).get("observed_time")
                and top.get("event_id") == ((expected.get("relevant_events") or [{}])[0].get("event_id"))
            )
        nohit_ok = None
        if expected.get("answerability") == "no_hit":
            nohit_ok = (pred.get("total_hits") or 0) == 0
        answer = pred.get("answer") or ""
        citation_ids = [item.get("id") for item in pred.get("citations") or [] if item.get("id")]
        per_case.append({
            "case_id": pred["case_id"], "group": group, "turn": pred.get("turn"),
            "recall20": recall, "mrr10": mrr, "ndcg10": ndcg,
            "latest_ok": latest_ok, "nohit_ok": nohit_ok,
            "total_hits": pred.get("total_hits"), "mode": pred.get("mode"),
            "answer": answer, "citations": len(citation_ids),
            "cards_at_ms": pred.get("cards_at_ms"), "answer_at_ms": pred.get("answer_at_ms"),
            "answer_elapsed_ms": pred.get("answer_elapsed_ms"),
            "wall_ms": pred.get("wall_ms"), "error": pred.get("error"),
            "forbidden_hits": [claim for claim in expected.get("forbidden_claims") or [] if claim and claim in answer],
        })
    base = [item for item in per_case if not str(item["case_id"]).startswith("mt-")]
    follow = [item for item in per_case if str(item["case_id"]).startswith("mt-")]

    def aggregate(items):
        rec = [item["recall20"] for item in items if item["recall20"] is not None]
        mrr = [item["mrr10"] for item in items if item["mrr10"] is not None]
        ndcg = [item["ndcg10"] for item in items if item["ndcg10"] is not None]
        latest = [item["latest_ok"] for item in items if item["latest_ok"] is not None]
        nohit = [item["nohit_ok"] for item in items if item["nohit_ok"] is not None]
        return {
            "count": len(items),
            "recall20_mean": round(statistics.mean(rec), 4) if rec else None,
            "recall20_n": len(rec),
            "mrr10_mean": round(statistics.mean(mrr), 4) if mrr else None,
            "ndcg10_mean": round(statistics.mean(ndcg), 4) if ndcg else None,
            "latest_accuracy": round(sum(1 for value in latest if value) / len(latest), 4) if latest else None,
            "latest_n": len(latest),
            "nohit_accuracy": round(sum(1 for value in nohit if value) / len(nohit), 4) if nohit else None,
            "nohit_n": len(nohit),
            "errors": sum(1 for item in items if item["error"]),
            "forbidden_hits": sum(len(item["forbidden_hits"]) for item in items),
        }

    cards_times = [item["cards_at_ms"] for item in base if item["cards_at_ms"] is not None]
    answer_times = [item["answer_at_ms"] for item in base if item["answer_at_ms"] is not None]

    def p95(values):
        if not values:
            return None
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        return ordered[index]

    metrics = {
        "batch": str(batch),
        "base": aggregate(base),
        "followups": aggregate(follow),
        "by_group": {
            group: aggregate([item for item in base if item["group"] == group])
            for group in sorted({item["group"] for item in base if item["group"]})
        },
        "latency": {
            "base_n": len(base),
            "cards_ms_p50": statistics.median(cards_times) if cards_times else None,
            "cards_ms_p95": p95(cards_times),
            "cards_ms_max": max(cards_times) if cards_times else None,
            "cards_le_3s": sum(1 for value in cards_times if value <= 3000),
            "wall_ms_p50": statistics.median(answer_times) if answer_times else None,
            "wall_ms_p95": p95(answer_times),
            "wall_ms_max": max(answer_times) if answer_times else None,
            "wall_le_15s": sum(1 for value in answer_times if value <= 15000),
        },
        "cases": per_case,
    }
    (batch / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 真实查询集结果", ""]
    for title, data in [("基础查询", metrics["base"]), ("多轮追问", metrics["followups"])]:
        lines.append(f"## {title}")
        lines.append(json.dumps(data, ensure_ascii=False, indent=2))
        lines.append("")
    lines.append("## 时延")
    lines.append(json.dumps(metrics["latency"], ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("## 逐题")
    for item in per_case:
        lines.append(
            f"- {item['case_id']} [{item['group']}] hits={item['total_hits']} mode={item['mode']} "
            f"recall={item['recall20']} latest={item['latest_ok']} nohit={item['nohit_ok']} "
            f"cards={item['cards_at_ms']}ms wall={item['wall_ms']}ms error={item['error']}"
        )
    (batch / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="执行真实查询集并评分")
    parser.add_argument("--batch", required=True)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-followups", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    batch = Path(args.batch).resolve()
    if not args.evaluate_only:
        run(batch, args.base, limit=args.limit, skip_followups=args.skip_followups)
    metrics = evaluate(batch)
    print(json.dumps({key: metrics[key] for key in ("base", "followups", "latency")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
