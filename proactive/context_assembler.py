"""Bounded session and preference hints for evidence-based online answers."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import timedelta
from typing import Any

from retrieval.query import QueryPlan, RetrievalResult
from retrieval.source import parse_iso
from retrieval.tokenize import normalize, overlap_ratio, tokenize_document, tokenize_query

_RECENT_REFERENCE = re.compile(
    r"(?:刚才|刚刚|方才).{0,8}(?:看|搜|那个|这个|那款|这款|那篇|这篇|那家|这家|那条|这条)"
    r"|继续(?:看|查|搜)|(?:前面|之前)(?:看|搜|查)的"
)
_THREAD_REFERENCE = re.compile(r"继续(?:之前|刚才|那个|没做完)|(?:刚才|刚刚|之前).{0,8}(?:没做完|未完成|没完成|做到一半)")
_COMPARISON = re.compile(r"推荐|筛选|合适|选哪|哪个好|哪款好|怎么选|优先选|排序|性价比|攻略|对比|比较|选择|计划|买什么|怎么安排|总结.{0,5}关注")
_PROFILE = re.compile(r"关注|偏好|兴趣|习惯|喜欢|不喜欢|记住|最近在做|最近在忙|画像|目标")


def source_matches(context: dict[str, Any], device_id: str, run_id: str) -> bool:
    return bool(device_id and run_id and context.get("device_id") == device_id
                and context.get("run_id") == run_id)


def context_applies(context: dict[str, Any], plan: QueryPlan, explicit: dict[str, Any]) -> bool:
    if not context.get("device_id") or not context.get("run_id"):
        return False
    if explicit.get("all_devices") or any(word in plan.original_question for word in ("所有设备", "全部设备")):
        return False
    return not plan.device_ids or plan.device_ids == [context["device_id"]]


def dominant_intent(context: dict[str, Any]) -> dict[str, Any]:
    short = context.get("short") or {}
    return short.get("dominant_short_term_intent") or {}


def _short_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.replace("[", "［").replace("]", "］").split())[:limit]


def _entities(dominant: dict[str, Any]) -> list[str]:
    values = dominant.get("entities") or []
    return list(dict.fromkeys(_short_text(value, 48) for value in values if isinstance(value, str) and len(value.strip()) >= 2))


def _session_intent(context: dict[str, Any], plan: QueryPlan, *, replay: bool = False) -> dict[str, Any]:
    short = context.get("short") or {}
    current = next((item for item in short.get("sessions") or []
                    if item.get("session_id") == short.get("session_id")), None)
    options = [(current, dominant_intent(context), False)] if current else []
    # The replay anchor can inform a near-time reference only when the user left the scope implicit.
    options.extend((item, item.get("dominant_short_term_intent") or {}, True)
                   for item in (short.get("recent") or [])[:6])
    for session, intent, historical in options:
        ended = parse_iso(session.get("end"))
        if not intent or not ended or not ended.tzinfo:
            continue
        if (session.get("device_id") or context.get("device_id")) != context.get("device_id"):
            continue
        if (session.get("run_id") or context.get("run_id")) != context.get("run_id"):
            continue
        inside = (plan.time.start_ts is None or ended.timestamp() >= plan.time.start_ts) and (
            plan.time.end_ts is None or ended.timestamp() <= plan.time.end_ts)
        if inside or (historical and replay and _RECENT_REFERENCE.search(plan.original_question)):
            return dict(intent, session_end=session["end"], recent_session=historical,
                        outside_range=not inside)
    return {}


def select_intent_thread(context: dict, plan: QueryPlan, semantic=None) -> dict:
    if plan.reference_event_id or plan.intent not in {"search", "topic_overview", "clarification", "followup"}:
        return {}
    question = plan.original_question
    threads = [row for row in (context.get("short") or {}).get("intent_threads", [])
               if row.get("status") in {"active", "suspended"} and (row.get("confidence") or 0) >= 0.7]
    candidates = []
    for row in threads:
        stamp = parse_iso(row.get("updated_at"))
        if not stamp or not stamp.tzinfo or (
            (plan.time.start_ts is not None and stamp.timestamp() < plan.time.start_ts)
            or (plan.time.end_ts is not None and stamp.timestamp() > plan.time.end_ts)
        ):
            continue
        description = _short_text(row.get("description"), 160)
        terms = _entities(row)
        if not description:
            continue
        score = max((1.0 if _matches_label(term, question) else semantic(term, question) if semantic else 0.0
                     for term in [*terms, description]), default=0.0)
        candidates.append((score, row.get("status") == "active", stamp, row))
    best = max(candidates, key=lambda item: item[:3], default=None)
    if best and (best[0] >= 0.76 or _THREAD_REFERENCE.search(question)):
        return best[3]
    return {}


def apply_intent_thread(plan: QueryPlan, thread: dict) -> QueryPlan:
    if not thread:
        return plan
    description = _short_text(thread.get("description"), 160)
    terms = _entities(thread)[:3]
    if not terms:
        terms = [description]
    entities = [*plan.entities]
    continuation = _THREAD_REFERENCE.search(plan.original_question)
    if not entities and continuation:
        entities = [{"kind": "session", "value": term, "norm": normalize(term)} for term in terms]
    intent = "search" if continuation or plan.intent in {"clarification", "followup"} else plan.intent
    return replace(plan, intent=intent, sort="relevance" if intent == "search" else plan.sort,
                   overview_all=plan.overview_all if intent == "topic_overview" else False,
                   entities=entities, needs_clarification=False, clarification=None,
                   semantic_query=" ".join([plan.semantic_query, *terms, description]))


def _active_intent(context: dict[str, Any], plan: QueryPlan) -> dict[str, Any]:
    thread = context.get("selected_intent_thread")
    if thread:
        return dict(thread, summary=thread["description"], session_end=thread["updated_at"],
                    recent_session=thread["status"] == "suspended", event_ids=thread.get("evidence_event_ids"))
    return _session_intent(context, plan)


def resolve_recent_reference(
    plan: QueryPlan, context: dict[str, Any], *, explicit_reference: bool = False,
    allow_replay: bool = False,
) -> QueryPlan:
    """Enrich ambiguous references with up to three soft entity matches."""
    if explicit_reference or plan.reference_event_id or plan.entities:
        return plan
    if plan.intent not in {"search", "topic_overview", "clarification"} or not _RECENT_REFERENCE.search(plan.original_question):
        return plan
    if plan.needs_clarification and (plan.clarification or {}).get("candidates"):
        return plan
    dominant = _session_intent(context, plan, replay=allow_replay and plan.time.preset in {"24h", "30m"})
    entities = _entities(dominant)[:3]
    if not entities and (summary := _short_text(dominant.get("summary"), 48)):
        entities = [summary]
    if not entities or (dominant.get("confidence") or 0) < 0.7:
        return plan
    period = plan.time
    if dominant.get("outside_range"):
        end = parse_iso(dominant["session_end"])
        width = timedelta(seconds=period.end_ts - period.start_ts) if period.end_ts and period.start_ts else timedelta(hours=24)
        start = end - width
        period = replace(period, start=start.isoformat(), end=end.isoformat(),
                         start_ts=start.timestamp(), end_ts=end.timestamp(),
                         preset="history_replay", expression="最近一次会话所在的历史窗口")
    return replace(
        plan, time=period, intent="search", sort="relevance", overview_all=False,
        needs_clarification=False, clarification=None,
        semantic_query=f"{' '.join(entities)} {plan.semantic_query}",
        entities=[{"kind": "session", "value": entity, "norm": normalize(entity)} for entity in entities],
        notes=[*plan.notes, "用同设备最近会话辅助理解问题，回答仍以这次查到的记录为准。"],
    )


def answer_guidance(context: dict[str, Any], plan: QueryPlan) -> dict[str, str]:
    short = _active_intent(context, plan)
    summary = _short_text(short.get("summary"), 48)
    if not summary:
        return {}
    thread = context.get("selected_intent_thread")
    if thread:
        return {"intent_thread": f"{thread['id']} · {_short_text(thread['description'], 150)}"}
    return {"current_goal": summary}


def _matches_label(label: str, text: str) -> bool:
    label, text = normalize(label), normalize(text)
    return bool(label and text and label in text)


def _lupe_preferences(long: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in long.get("assertions") or []
            if isinstance(item, dict) and item.get("status") == "active" and item.get("label")
            and item.get("dimension") in {"stable", "active", "avoid", "style"}]


def _qa_penalty(context: dict, kind: str, key: str, locked: bool) -> bool:
    item = (context.get("qa_feedback") or {}).get((kind, key)) or {}
    return not locked and item.get("negative", 0) >= 2 and item["negative"] > item.get("positive", 0)


def lupe_context(context: dict[str, Any], plan: QueryPlan, legacy: dict[str, Any] | None, semantic=None) -> dict[str, Any]:
    """Assign references to scoped LUPE records and apply manual edits before legacy conclusions."""
    long = context.get("long") or {}
    question = plan.original_question
    broad = bool(_PROFILE.search(question))
    comparison = bool(_COMPARISON.search(question))
    rows = sorted(_lupe_preferences(long), key=lambda item: (
        bool(item.get("manual_action")), bool(item.get("dimension") == "style"),
        float(item.get("score") or 0),
    ), reverse=True)
    corrections = [item for item in long.get("corrections") or []
                   if item.get("action") in {"negate", "remove", "modify"}]
    labels = [term for item in [*rows, *corrections]
              for term in [item.get("label"), item.get("key"), *(item.get("aliases") or [])] if term]
    previous = [dict(item) for item in (legacy or {}).get("items") or []
                if not any(_matches_label(label, str(item.get("name") or ""))
                           or _matches_label(str(item.get("name") or ""), label) for label in labels)]
    items = []
    for row in rows:
        name = _short_text(row.get("label"), 100)
        style = row.get("dimension") == "style"
        penalized = _qa_penalty(context, "lupe_preference", row.get("key") or name,
                                bool(row.get("locked") or row.get("manual_action")))
        if penalized:
            if not (_matches_label(name, question) or (semantic and semantic(name, question) >= 0.9)):
                continue
        elif not (style or broad or comparison or _matches_label(name, question)
                  or (semantic and semantic(name, question) >= 0.76)):
            continue
        action = row.get("manual_action") or ""
        items.append(dict(
            provider="lupe", provider_key=row.get("key") or name, profile_version=long.get("version"),
            type="lupe_style" if style else "lupe_preference", name=name,
            text=_short_text(row.get("text") or name, 155), maturity="supported", verified=False,
            dimension=row["dimension"], manual_action=action,
            event_ids=(row.get("event_ids") or [])[:16], frame_ids=(row.get("frame_ids") or [])[:16],
        ))
    for row in corrections:
        name = _short_text(row.get("label") or row.get("key"), 100)
        if row["action"] == "remove" and (broad or comparison or _matches_label(name, question)):
            items.insert(0, dict(provider="lupe", provider_key=row["key"], profile_version=long.get("version"),
                                 type="lupe_preference", name=name, text=f"你已移除「{name}」的偏好记录",
                                 maturity="supported", manual_action="remove", dimension="avoid", verified=False))
    if semantic:
        for row in context.get("routines") or []:
            topic = row.get("topic") or row.get("target_app") or ""
            threshold = 0.9 if _qa_penalty(context, "lupe_routine", row["routine_id"],
                                           bool(row.get("override"))) else 0.8
            if row.get("status") != "active" or not topic or semantic(topic, question) < threshold:
                continue
            items.append(dict(provider="lupe", provider_key=row["routine_id"], profile_version=long.get("version"),
                              type="lupe_routine", name=topic,
                              text=(f"曾在同一时段多次使用 {row['target_app']}" if row.get("routine_type") == "time_habit"
                                    else f"已观察到在 {row['trigger_context']['previous_app']} 之后使用 {row['target_app']}"),
                              dimension="routine", maturity="supported", verified=False,
                              event_ids=row["evidence_event_ids"], frame_ids=row["evidence_frame_ids"]))
    items = items[:7]
    for index, item in enumerate([*items, *previous], 1):
        item["marker"] = f"P{index}"
    blocked = list(dict.fromkeys(
        _short_text(label, 100) for item in corrections if item["action"] in {"negate", "remove"}
        for label in [item.get("label") or item.get("key"), *(item.get("aliases") or [])] if label
    ))
    return {**(legacy or {}), "items": [*items, *previous], "blocked_preferences": blocked}


def _preference_labels(context: dict[str, Any]) -> tuple[list[str], list[str]]:
    positive, negative = [], []
    long = context.get("long") or {}
    for item in _lupe_preferences(long):
        label = _short_text(item.get("label"), 64)
        if _qa_penalty(context, "lupe_preference", item.get("key") or label,
                       bool(item.get("locked") or item.get("manual_action"))):
            continue
        if item.get("dimension") == "avoid" or item.get("manual_action") == "negate":
            negative.append(label)
        elif item.get("dimension") in {"stable", "active"}:
            positive.append(label)
    negative.extend(_short_text(item.get("label") or item.get("key"), 64)
                    for item in long.get("corrections") or [] if item.get("action") in {"negate", "remove"})
    return positive, [label for label in negative if label]


def rerank_candidates(result: RetrievalResult, context: dict[str, Any], semantic=None) -> dict[str, Any]:
    """Reorder existing evidence cards for choice questions without changing membership."""
    plan = result.plan
    if plan.intent not in {"search", "topic_overview"} or plan.sort != "relevance" or plan.reference_event_id:
        return {}
    comparison = bool(_COMPARISON.search(plan.original_question))
    if len(result.cards) < 2 or (not comparison and not semantic and not context.get("selected_intent_thread")):
        return {}
    dominant = _active_intent(context, plan)
    entities = _entities(dominant)
    event_ids = set(dominant.get("event_ids") or [])
    positive, negative = _preference_labels(context)
    if not comparison:
        question = plan.original_question
        positive = [label for label in positive if semantic and semantic(label, question) >= 0.76]
        negative = [label for label in negative if semantic and semantic(label, question) >= 0.76]
        if not context.get("selected_intent_thread") and semantic(dominant.get("summary", ""), question) < 0.76:
            entities, event_ids = [], set()
    if not (entities or event_ids or positive or negative):
        return {}
    short_weight = 0.22 if (dominant.get("confidence") or 0) >= 0.7 else 0.08
    preference_weight = 0.12 if short_weight > 0.1 else 0.22
    best = max((card.get("score") or 0.0) for card in result.cards) or 1.0

    matched_positive, matched_negative = set(), set()
    used_short = False

    def score(card: dict[str, Any]) -> float:
        nonlocal used_short
        facts = card.get("matched_facts") or []
        text = " ".join(str(value or "") for value in (
            card.get("summary"), card.get("app"),
            *(fact.get("object") for fact in facts[:8]),
        ))
        terms = tokenize_document(text)
        session_score = max(
            float(card.get("event_id") in event_ids),
            max((overlap_ratio(tokenize_query(entity), terms) for entity in entities), default=0.0),
        )
        def preference_score(labels, matched):
            scores = []
            for label in labels:
                similarity = semantic(label, text) if semantic else 0.0
                scores.append((max(overlap_ratio(tokenize_query(label), terms),
                                   similarity if similarity >= 0.76 else 0.0), label))
            best, label = max(scores, default=(0.0, ""))
            if best:
                matched.add(label)
            return best

        used_short |= session_score > 0
        matches = preference_score(positive, matched_positive)
        dislikes = preference_score(negative, matched_negative)
        return (0.66 * (card.get("score") or 0.0) / best
                + short_weight * session_score + preference_weight * (matches - dislikes))

    result.cards.sort(key=score, reverse=True)
    result.ranking = "相关度 · 当前会话与偏好"
    for card in result.cards:
        card["ranking"] = result.ranking
    return {"positive": sorted(matched_positive), "negative": sorted(matched_negative), "short": used_short}
