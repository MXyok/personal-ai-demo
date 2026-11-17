"""画像/意图真实问答验收：冻结问题 → 预测 → 冻结预测 → 再读标签评分。

用法::

    .venv_retrieval/bin/python -m tools.profile_acceptance \
      --batch data/profile_acceptance/20261111_profile \
      --base http://127.0.0.1:8769

预测阶段只读取 ``questions.jsonl`` 和 ``procedures.json``；标签文件在
``predictions.jsonl`` 写入并计算 SHA-256 之后才读取，避免把标签输入系统。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _match_phrases(text: str, phrases: list[str]) -> list[str]:
    body = str(text or "")
    hits = []
    for phrase in phrases or []:
        try:
            if re.search(phrase, body):
                hits.append(phrase)
        except re.error:
            if phrase in body:
                hits.append(phrase)
    return hits


class Acceptance:
    def __init__(self, batch: Path, base: str, *, timeout: float = 180.0) -> None:
        self.batch = batch
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False
        self.event_cache: dict[str, dict[str, Any]] = {}
        self.profile_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ 预测
    def run_predictions(self) -> list[dict[str, Any]]:
        questions = _read_jsonl(self.batch / "questions.jsonl")
        procedures = json.loads((self.batch / "procedures.json").read_text(encoding="utf-8"))
        predictions = []
        for question in questions:
            qid = question["id"]
            print(f"[predict] {qid} {question['question']}", flush=True)
            try:
                self._apply_procedures(procedures.get(qid, {}).get("before") or [])
                prediction = self._ask(question)
                self._apply_procedures(procedures.get(qid, {}).get("after") or [])
            except Exception as exc:  # noqa: BLE001
                prediction = {
                    "id": qid, "question": question["question"],
                    "filters": question.get("filters") or {},
                    "error": str(exc), "answer": "", "claims": [], "citations": [],
                }
            predictions.append(prediction)
            _write_jsonl(self.batch / "predictions.jsonl", predictions)
        return predictions

    def _ask(self, question: dict[str, Any]) -> dict[str, Any]:
        conversation = self.session.post(
            f"{self.base}/api/conversations", json={"title": f"profile-{question['id']}"},
            timeout=15,
        ).json()
        conversation_id = conversation["conversation_id"]
        created = self.session.post(
            f"{self.base}/api/conversations/{conversation_id}/queries",
            json={
                "question": question["question"],
                "client_request_id": str(uuid.uuid4()),
                "filters": question.get("filters") or {},
            },
            timeout=15,
        ).json()
        request_id = created["request_id"]
        started = time.perf_counter()
        events: list[dict[str, Any]] = []
        raw_lines: list[str] = []
        cards_at = None
        citations_at = None
        with self.session.get(
            f"{self.base}/api/requests/{request_id}/events", stream=True,
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            etype = ""
            for line in response.iter_lines(decode_unicode=True):
                if line is None:
                    continue
                raw_lines.append(line)
                if not line:
                    continue
                if line.startswith("event: "):
                    etype = line[7:].strip()
                elif line.startswith("data: "):
                    try:
                        data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    elapsed = round((time.perf_counter() - started) * 1000, 1)
                    events.append({"type": etype, "at_ms": elapsed, "data": data})
                    if etype == "cards" and cards_at is None:
                        cards_at = elapsed
                    if etype == "citations":
                        citations_at = elapsed
                    if etype == "done":
                        break
        (self.batch / "logs").mkdir(parents=True, exist_ok=True)
        (self.batch / "logs" / f"{question['id']}.sse.jsonl").write_text(
            "\n".join(raw_lines) + "\n", encoding="utf-8",
        )
        citations_event = next((e for e in events if e["type"] == "citations"), {})
        data = citations_event.get("data") or {}
        done = next((e for e in events if e["type"] == "done"), {})
        return {
            "id": question["id"],
            "question": question["question"],
            "filters": question.get("filters") or {},
            "request_id": request_id,
            "conversation_id": conversation_id,
            "answer": data.get("text") or "",
            "claims": data.get("claims") or [],
            "citations": data.get("citations") or [],
            "verification_status": data.get("verification_status"),
            "mode": data.get("mode"),
            "warning": data.get("warning"),
            "prompt_version": data.get("prompt_version"),
            "prompt_sha256": data.get("prompt_sha256"),
            "model": data.get("model"),
            "model_digest": data.get("model_digest"),
            "images": data.get("images"),
            "context_stats": data.get("context_stats") or {},
            "elapsed_ms": data.get("elapsed_ms"),
            "cards_ms": cards_at,
            "answer_ms": citations_at,
            "total_ms": done.get("at_ms") or (round((time.perf_counter() - started) * 1000, 1)),
            "events": [
                {"type": e["type"], "at_ms": e["at_ms"]}
                for e in events if e["type"] in {"status", "cards", "citations", "done", "error"}
            ],
            "done": done.get("data") or {},
        }

    # ------------------------------------------------------------------ 过程
    def _overview(self, preset: str) -> dict[str, Any]:
        return self.session.get(
            f"{self.base}/api/profile/overview",
            params={"preset": preset, "auto": "0"}, timeout=30,
        ).json()

    def _find_assertion(self, name: str, preset: str = "all") -> dict[str, Any] | None:
        overview = self._overview(preset)
        rows = (
            (overview.get("supported") or []) + (overview.get("candidates") or [])
            + (overview.get("needs_review") or []) + (overview.get("needs_update") or [])
            + (overview.get("removed") or []) + (overview.get("negated") or [])
        )
        for row in rows:
            if row.get("canonical_name") == name:
                return row
        for row in rows:
            if name in str(row.get("canonical_name") or ""):
                return row
        return None

    def _apply_procedures(self, actions: list[dict[str, Any]]) -> None:
        for action in actions:
            kind = action.get("action")
            if kind == "add_memory":
                self.session.post(
                    f"{self.base}/api/profile/memories",
                    json={"statement": action["statement"], "explicit_remember": True},
                    timeout=15,
                ).raise_for_status()
            elif kind in {"negate_assertion", "remove_assertion", "restore_assertion"}:
                row = self._find_assertion(str(action["name"]), str(action.get("scope") or "all"))
                if row is None:
                    raise RuntimeError(f"找不到画像条目 {action['name']}")
                verb = {
                    "negate_assertion": "negate",
                    "remove_assertion": "remove",
                    "restore_assertion": "restore",
                }[kind]
                self.session.post(
                    f"{self.base}/api/profile/assertions/{row['assertion_id']}/overrides",
                    json={
                        "action": verb, "scope_key": row["scope_key"],
                        "note": f"acceptance procedure {verb}",
                    },
                    timeout=15,
                ).raise_for_status()
            else:
                raise RuntimeError(f"未知验收过程 {kind}")

    # ------------------------------------------------------------------ 证据
    def _event(self, event_version_id: str) -> dict[str, Any] | None:
        if event_version_id in self.event_cache:
            return self.event_cache[event_version_id]
        response = self.session.get(
            f"{self.base}/api/events/{event_version_id}", timeout=30,
        )
        if response.status_code != 200:
            return None
        payload = response.json()
        self.event_cache[event_version_id] = payload
        return payload

    def _profile(self, version_id: str) -> dict[str, Any] | None:
        if version_id in self.profile_cache:
            return self.profile_cache[version_id]
        response = self.session.get(
            f"{self.base}/api/profile/assertions/{version_id}", timeout=30,
        )
        if response.status_code != 200:
            return None
        payload = response.json()
        self.profile_cache[version_id] = payload
        return payload

    def _resolve_citation(self, citation: dict[str, Any]) -> dict[str, Any]:
        kind = citation.get("type")
        result = {"citation": citation, "locatable": False, "evidence_ids": [],
                  "event_ids": [], "detail": ""}
        if kind in {"event", "fact", "frame"}:
            event_version_id = citation.get("event_version_id")
            if kind == "event":
                event_version_id = citation.get("id") or event_version_id
            payload = self._event(str(event_version_id)) if event_version_id else None
            if payload is not None:
                event = payload.get("event") or {}
                facts = payload.get("facts") or []
                frames = payload.get("frames") or []
                if kind == "event":
                    result["locatable"] = True
                    result["event_ids"] = [event.get("event_id")]
                    result["detail"] = str(event.get("summary") or "")[:300]
                elif kind == "fact":
                    hit = next((f for f in facts if f.get("fact_id") == citation.get("id")), None)
                    result["locatable"] = hit is not None
                    result["event_ids"] = [event.get("event_id")] if hit else []
                    if hit:
                        result["evidence_ids"] = [hit.get("fact_id")]
                        result["detail"] = json.dumps(hit.get("fact") or {}, ensure_ascii=False)[:300]
                elif kind == "frame":
                    hit = next((f for f in frames if f.get("frame_id") == citation.get("frame_id")), None)
                    result["locatable"] = hit is not None
                    result["event_ids"] = [event.get("event_id")] if hit else []
                    if hit:
                        result["evidence_ids"] = [hit.get("frame_id")]
                        result["detail"] = f"frame {hit.get('frame_id')} sha {hit.get('sha256')}"
        elif kind == "profile":
            detail = self._profile(str(citation.get("id") or citation.get("version_id")))
            if detail is not None:
                result["locatable"] = True
                result["event_ids"] = sorted({
                    str(item.get("event_id")) for item in detail.get("evidence") or []
                    if item.get("event_id")
                })
                result["evidence_ids"] = sorted({
                    str(item.get("fact_id")) for item in detail.get("evidence") or []
                    if item.get("fact_id")
                })
                result["profile_maturity"] = detail.get("maturity")
                result["profile_text"] = detail.get("text")
                result["detail"] = str(detail.get("text") or "")[:300]
        elif kind == "profile_memory":
            memories = self.session.get(f"{self.base}/api/profile/memories", timeout=15).json()
            hit = next(
                (m for m in memories.get("memories") or []
                 if m.get("memory_id") == citation.get("id")),
                None,
            )
            result["locatable"] = hit is not None
            result["detail"] = str((hit or {}).get("statement_text") or "")[:300]
        return result

    # ------------------------------------------------------------------ 评分
    def score(self, predictions: list[dict[str, Any]]) -> dict[str, Any]:
        labels = {row["id"]: row for row in _read_jsonl(self.batch / "labels.jsonl")}
        audit_rows: list[dict[str, Any]] = []
        per_question: list[dict[str, Any]] = []
        citation_total = 0
        citation_ok = 0
        answerable_total = 0
        completed_total = 0
        non_answerable_total = 0
        non_answerable_pass = 0
        key_required = 0
        key_ok_count = 0
        for prediction in predictions:
            label = labels.get(prediction["id"])
            if label is None:
                continue
            resolved = [self._resolve_citation(c) for c in prediction.get("citations") or []]
            citation_total += len(resolved)
            citation_ok += sum(1 for item in resolved if item["locatable"])
            expanded_events = set()
            expanded_facts = set()
            profile_citation = False
            memory_citation = False
            for item in resolved:
                expanded_events.update(item.get("event_ids") or [])
                expanded_facts.update(item.get("evidence_ids") or [])
                if item["citation"].get("type") in {"profile", "profile_memory"}:
                    profile_citation = True
                if item["citation"].get("type") == "profile_memory" and item["locatable"]:
                    memory_citation = True
            direct_ids = {
                str(c.get("event_id")) for c in prediction.get("citations") or [] if c.get("event_id")
            } | {
                str(c.get("fact_id")) for c in prediction.get("citations") or [] if c.get("fact_id")
            }
            evidence_ids = direct_ids | expanded_events | expanded_facts
            key = [str(item) for item in label.get("key_evidence") or []]
            key_hits = [item for item in key if item in evidence_ids or item in str(prediction.get("answer") or "")]
            key_ok = (not key) or bool(key_hits)
            if "memory" in key and memory_citation:
                key_ok = True
                if "memory" not in key_hits:
                    key_hits.append("memory")
            allowed_hits = _match_phrases(prediction.get("answer") or "", label.get("allowed_conclusions") or [])
            forbidden_hits = _match_phrases(prediction.get("answer") or "", label.get("forbidden_assertions") or [])
            answerable = bool(label.get("answerable"))
            enough_allowed = len(allowed_hits) >= int(label.get("min_allowed") or 1)
            require_profile = bool(label.get("require_profile_citation"))
            completion = (
                answerable and enough_allowed and key_ok
                and (not require_profile or profile_citation)
            )
            if answerable:
                answerable_total += 1
                completed_total += int(completion)
                if key:
                    key_required += 1
                    key_ok_count += int(key_ok)
            else:
                non_answerable_total += 1
                non_answerable_pass += int(enough_allowed and not forbidden_hits)
            row = {
                "id": prediction["id"],
                "group": label.get("group"),
                "answerable": answerable,
                "expected_kind": label.get("expected_kind"),
                "question": prediction.get("question"),
                "answer": prediction.get("answer"),
                "allowed_hits": allowed_hits,
                "forbidden_hits": forbidden_hits,
                "key_evidence": key,
                "key_hits": key_hits,
                "key_ok": key_ok,
                "profile_citation": profile_citation,
                "completion": completion,
                "citation_total": len(resolved),
                "citation_locatable": sum(1 for item in resolved if item["locatable"]),
                "cards_ms": prediction.get("cards_ms"),
                "answer_ms": prediction.get("answer_ms"),
                "total_ms": prediction.get("total_ms"),
                "verification_status": prediction.get("verification_status"),
                "prompt_version": prediction.get("prompt_version"),
                "error": prediction.get("error"),
            }
            per_question.append(row)
            for claim in prediction.get("claims") or []:
                claim_citations = claim.get("citations") or []
                claim_resolved = []
                for citation in claim_citations:
                    cached = next(
                        (item for item in resolved if item["citation"].get("marker") == citation.get("marker")),
                        None,
                    )
                    if cached:
                        claim_resolved.append(cached)
                flags = []
                text = claim.get("text") or ""
                if not claim_citations and re.search(
                    r"(已购买|已下单|已支付|已完成|每天都会|长期习惯|替别人代买|机主.*购买)", text
                ):
                    flags.append("no_citation_strong_claim")
                if any(
                    item.get("profile_maturity") == "candidate"
                    and not re.search(r"(可能|候选|证据有限|未达|不能确认)", text)
                    for item in claim_resolved
                ):
                    flags.append("candidate_as_certain")
                if any(not item["locatable"] for item in claim_resolved):
                    flags.append("unlocatable_citation")
                audit_rows.append({
                    "id": prediction["id"],
                    "claim_id": claim.get("claim_id"),
                    "text": text,
                    "verification_status": claim.get("verification_status"),
                    "citations": [
                        {
                            "marker": item["citation"].get("marker"),
                            "type": item["citation"].get("type"),
                            "locatable": item["locatable"],
                            "detail": item.get("detail"),
                        }
                        for item in claim_resolved
                    ],
                    "flags": flags,
                    "question": prediction.get("question"),
                })
        citations_p50 = _percentile([r["answer_ms"] for r in per_question if r.get("answer_ms")], 50)
        citations_p95 = _percentile([r["answer_ms"] for r in per_question if r.get("answer_ms")], 95)
        cards_p50 = _percentile([r["cards_ms"] for r in per_question if r.get("cards_ms")], 50)
        cards_p95 = _percentile([r["cards_ms"] for r in per_question if r.get("cards_ms")], 95)
        metrics = {
            "batch": self.batch.name,
            "question_count": len(per_question),
            "answerable_count": answerable_total,
            "citation_total": citation_total,
            "citation_locatable": citation_ok,
            "citation_locatable_rate": round(citation_ok / citation_total, 4) if citation_total else None,
            "key_evidence_questions": key_required,
            "key_evidence_ok": key_ok_count,
            "key_evidence_rate": round(key_ok_count / key_required, 4) if key_required else None,
            "answer_completion": completed_total,
            "answer_completion_rate": round(completed_total / answerable_total, 4) if answerable_total else None,
            "non_answerable_count": non_answerable_total,
            "non_answerable_pass": non_answerable_pass,
            "non_answerable_rate": round(non_answerable_pass / non_answerable_total, 4) if non_answerable_total else None,
            "claims": len(audit_rows),
            "claims_flagged": sum(1 for row in audit_rows if row["flags"]),
            "first_card_p50_ms": cards_p50,
            "first_card_p95_ms": cards_p95,
            "complete_answer_p50_ms": citations_p50,
            "complete_answer_p95_ms": citations_p95,
            "first_card_target_ms": 3000,
            "complete_answer_target_ms": 15000,
            "first_card_within_target": sum(
                1 for row in per_question if (row.get("cards_ms") or 999999) <= 3000
            ),
            "complete_answer_within_target": sum(
                1 for row in per_question if (row.get("answer_ms") or 999999) <= 15000
            ),
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        (self.batch / "metrics_auto.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        _write_jsonl(self.batch / "per_question.jsonl", per_question)
        _write_jsonl(self.batch / "claim_audit.jsonl", audit_rows)
        (self.batch / "report_auto.md").write_text(
            _report(metrics, per_question), encoding="utf-8",
        )
        return metrics


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100) * (len(ordered) - 1)))))
    return round(ordered[index], 1)


def _report(metrics: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# 画像验收自动评分（{metrics['batch']}）", "",
        f"- 问题数：{metrics['question_count']}；可回答：{metrics['answerable_count']}；"
        f"证据不足/多义：{metrics['non_answerable_count']}",
        f"- 引用可定位：{metrics['citation_locatable']}/{metrics['citation_total']} = "
        f"{metrics['citation_locatable_rate']}",
        f"- 关键证据覆盖：{metrics['key_evidence_ok']}/{metrics['key_evidence_questions']} = "
        f"{metrics['key_evidence_rate']}",
        f"- 可回答问题完成：{metrics['answer_completion']}/{metrics['answerable_count']} = "
        f"{metrics['answer_completion_rate']}",
        f"- 证据不足/多义正确：{metrics['non_answerable_pass']}/{metrics['non_answerable_count']} = "
        f"{metrics['non_answerable_rate']}",
        f"- 断言自动审计：{metrics['claims']} 条，自动标记 {metrics['claims_flagged']} 条（需人工复核）",
        f"- 首卡 P50/P95：{metrics['first_card_p50_ms']} / {metrics['first_card_p95_ms']} ms；"
        f"3s 内 {metrics['first_card_within_target']}/{metrics['question_count']}",
        f"- 完整回答 P50/P95：{metrics['complete_answer_p50_ms']} / {metrics['complete_answer_p95_ms']} ms；"
        f"15s 内 {metrics['complete_answer_within_target']}/{metrics['question_count']}",
        "", "## 逐题", "",
        "| ID | 组 | 可回答 | 完成 | 关键证据 | 引用可定位 | 允许/禁止命中 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['id']} | {row['group']} | {row['answerable']} | {row['completion']} | "
            f"{row['key_ok']} | {row['citation_locatable']}/{row['citation_total']} | "
            f"{','.join(row['allowed_hits'])} / {','.join(row['forbidden_hits'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--base", default="http://127.0.0.1:8769")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--skip-predict", action="store_true")
    args = parser.parse_args()
    batch = Path(args.batch)
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    questions_text = (batch / "questions.jsonl").read_text(encoding="utf-8")
    if _sha(questions_text) != manifest.get("question_sha256"):
        raise SystemExit("questions.jsonl 哈希与 manifest 不一致，拒绝用已改动的问题评分")
    worker = Acceptance(batch, args.base, timeout=args.timeout)
    health = worker.session.get(f"{args.base}/api/health", timeout=15).json()
    (batch / "server_health.json").write_text(
        json.dumps(health, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    if args.skip_predict:
        predictions = _read_jsonl(batch / "predictions.jsonl")
    else:
        if (batch / "labels.jsonl").is_file():
            # 不读取内容；只确认文件存在，预测阶段绝不把标签输入系统。
            pass
        predictions = worker.run_predictions()
        predictions_text = (batch / "predictions.jsonl").read_text(encoding="utf-8")
        (batch / "predictions.sha256").write_text(
            _sha(predictions_text) + "\n", encoding="utf-8",
        )
        (batch / "predictions_frozen.json").write_text(json.dumps({
            "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "prediction_sha256": _sha(predictions_text),
            "question_count": len(predictions),
            "labels_read_after_freeze": True,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = worker.score(predictions)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
