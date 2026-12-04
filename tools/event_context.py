"""有界模型上下文：核心事实、近期变化、待定轨迹和历史候选。

数据库保留完整事实；本模块只决定送入模型的内容，并返回裁剪记录。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from tools.event_evidence import confirm_sent, outgoing_bubbles
from tools.event_store import EventStore, canonical_json


class ContextLimit(RuntimeError):
    """必要证据无法装入上下文预算。"""


def parse_metadata(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def original_time(row: Any) -> str:
    meta = parse_metadata(row["input_metadata_json"] if "input_metadata_json" in row.keys() else None)
    return str(meta.get("capture_time_original") or row["capture_time"])


def missing_fields(row: Any) -> list[str]:
    meta = parse_metadata(row["input_metadata_json"] if "input_metadata_json" in row.keys() else None)
    value = meta.get("missing_fields") or []
    return [str(x) for x in value]


def _tokens(text: str) -> set[str]:
    text = (text or "").lower()
    words = set(re.findall(r"[a-z0-9_]{2,}", text))
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    for part in cjk:
        for i in range(len(part) - 1):
            words.add(part[i:i + 2])
    if len(text) >= 2 and not words:
        words.add(text[:2])
    return words


def _ocr_lines(row: Any, limit: int = 12) -> list[str]:
    text = row["ocr_text"] or ""
    lines = [line.strip()[:90] for line in text.splitlines() if line.strip()]
    if len(lines) <= limit:
        return lines
    head = lines[: max(1, limit // 2)]
    tail = lines[-max(1, limit - len(head)):]
    return head + tail


def frame_brief(row: Any) -> dict[str, Any]:
    return {
        "frame_id": row["frame_id"],
        "seq": int(row["seq"]),
        "capture_time": original_time(row),
        "description": (row["description_text"] or "")[:420],
        "ocr_lines": _ocr_lines(row),
        "missing_fields": missing_fields(row),
        "sha256": row["sha256"],
    }


def facts_for_event(
    store: EventStore,
    run_id: str,
    event_id: str,
    *,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    sql = (
        "SELECT f.* FROM facts f WHERE f.run_id = ? AND f.event_id = ?"
        + (" AND f.status = 'active'" if active_only else "")
        + " ORDER BY f.created_at, f.fact_id"
    )
    rows = store.query(sql, (run_id, event_id))
    result = []
    for row in rows:
        try:
            fact = json.loads(row["fact_json"])
        except json.JSONDecodeError:
            fact = {}
        evidence = [
            item["frame_id"] for item in store.query(
                "SELECT frame_id FROM fact_evidence WHERE run_id = ? AND fact_id = ?"
                " ORDER BY frame_id",
                (run_id, row["fact_id"]),
            )
        ]
        result.append({
            "fact_id": row["fact_id"],
            "status": row["status"],
            "subject": fact.get("subject", ""),
            "action": fact.get("action", ""),
            "object": fact.get("object", ""),
            "result": fact.get("result", ""),
            "observed_frame_id": row["observed_frame_id"],
            "evidence_frame_ids": evidence,
            "supersedes_fact_id": row["supersedes_fact_id"],
            "created_at": row["created_at"],
        })
    return result


def history_candidates(
    store: EventStore,
    run_id: str,
    *,
    current_event_id: str | None,
    current_seq: int,
    query_text: str,
    limit: int,
) -> list[dict[str, Any]]:
    """从同流同版本全部已结束事件中检索候选；SQL 不限制时间范围。"""
    rows = store.query(
        "SELECT * FROM events WHERE run_id = ? AND status = 'closed'"
        " AND start_seq < ? ORDER BY start_seq DESC",
        (run_id, current_seq),
    )
    if current_event_id:
        rows = [row for row in rows if row["event_id"] != current_event_id]
    query_tokens = _tokens(query_text)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for row in rows:
        facts = facts_for_event(store, run_id, row["event_id"])
        try:
            subject = json.loads(row["subject_json"] or "{}")
        except json.JSONDecodeError:
            subject = {}
        hay = " ".join([
            row["summary"] or "",
            canonical_json(subject),
            " ".join(f"{f['subject']} {f['action']} {f['object']} {f['result']}" for f in facts),
        ])
        object_text = " ".join(str(subject.get(k) or "") for k in
                               ("object", "content_subject", "app", "page"))
        score = float(len(query_tokens & _tokens(hay)))
        if object_text.strip() and object_text.strip() in (query_text or ""):
            score += 4.0
        # 时间越近越优先，但远历史仍可因对象命中进入候选。
        score += 0.01 * min(int(row["start_seq"]), 500)
        item = {
            "event_id": row["event_id"],
            "summary": row["summary"],
            "subject": subject,
            "start_seq": int(row["start_seq"]),
            "end_seq": int(row["end_seq"] or row["start_seq"]),
            "facts": [
                {"fact_id": f["fact_id"], "subject": f["subject"], "action": f["action"],
                 "object": f["object"], "result": f["result"],
                 "evidence_frame_ids": f["evidence_frame_ids"]}
                for f in facts[:6]
            ],
            "score": round(score, 3),
        }
        scored.append((score, int(row["start_seq"]), item))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item for _, _, item in scored[:max(0, limit)]]


def pending_state(store: EventStore, run_id: str) -> dict[str, Any] | None:
    row = store.query_one(
        "SELECT * FROM pending_intervals WHERE run_id = ? AND status IN ('open','review')"
        " ORDER BY start_seq DESC LIMIT 1",
        (run_id,),
    )
    if row is None:
        return None
    try:
        observations = json.loads(row["observations_json"])
    except json.JSONDecodeError:
        observations = []
    return {
        "pending_id": row["pending_id"],
        "start_seq": int(row["start_seq"]),
        "end_seq": int(row["end_seq"]),
        "changed_count": int(row["changed_count"]),
        "status": row["status"],
        "lookback_count": int(row["lookback_count"]),
        "observations": observations if isinstance(observations, list) else [],
    }


def _compact_trajectory(observations: list[dict[str, Any]], limit: int) -> tuple[list[dict[str, Any]], bool]:
    if len(observations) <= limit:
        return observations, False
    head = observations[:2]
    tail = observations[-(limit - 2):]
    return head + tail, True


def _active_facts(store: EventStore, run_id: str, event_id: str, core: int, recent: int) -> tuple[list[dict[str, Any]], bool]:
    facts = facts_for_event(store, run_id, event_id)
    if len(facts) <= core:
        return facts, False
    # 保留最早的核心结果与最近变化。
    selected: list[dict[str, Any]] = []
    for item in facts[: max(1, core // 2)]:
        selected.append(item)
    for item in facts[-max(1, recent):]:
        if item not in selected:
            selected.append(item)
    return selected[:core], True


def build_pair_context(
    store: EventStore,
    *,
    run_id: str,
    run: Any,
    checkpoint: Any,
    previous: Any,
    current: Any,
    current_event: Any | None,
    pending: dict[str, Any] | None,
    allowed_starts: list[Any],
    allowed_evidence: list[Any],
    settings: Any,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    core = int(settings.get("events.context.core_facts", 12))
    recent = int(settings.get("events.context.recent_facts", 8))
    history_limit = int(settings.get("events.context.history_candidates", 5))
    trajectory_limit = int(settings.get("events.context.pending_trajectory", 24))
    max_chars = int(settings.get("events.context.max_chars", 5000))
    trim: dict[str, Any] = {"facts_trimmed": False, "trajectory_trimmed": False,
                            "history_trimmed": False, "estimated_chars": 0}
    event_section: dict[str, Any] | None = None
    if current_event is not None:
        facts, facts_trimmed = _active_facts(store, run_id, current_event["event_id"], core, recent)
        try:
            subject = json.loads(current_event["subject_json"] or "{}")
        except json.JSONDecodeError:
            subject = {}
        event_section = {
            "event_id": current_event["event_id"],
            "summary": current_event["summary"],
            "status": current_event["status"],
            "subject": subject,
            "start_frame_id": current_event["start_frame_id"],
            "last_confirmed_frame_id": _last_confirmed_frame(store, run_id, current_event["event_id"]),
            "facts": facts,
        }
        trim["facts_trimmed"] = facts_trimmed
    pending_section = None
    if pending is not None:
        observations, trimmed = _compact_trajectory(pending["observations"], trajectory_limit)
        pending_section = {
            "pending_id": pending["pending_id"],
            "start_frame_id": _frame_id_at(store, run_id, pending["start_seq"]),
            "end_frame_id": _frame_id_at(store, run_id, pending["end_seq"]),
            "changed_count": pending["changed_count"],
            "lookback_count": pending["lookback_count"],
            "trajectory": observations,
            "trajectory_truncated": trimmed,
        }
        trim["trajectory_trimmed"] = trimmed
    query_text = " ".join([
        current["description_text"] or "",
        previous["description_text"] or "",
        (event_section or {}).get("summary", ""),
        canonical_json((event_section or {}).get("subject", {})),
    ])
    candidates = history_candidates(
        store, run_id,
        current_event_id=current_event["event_id"] if current_event is not None else None,
        current_seq=int(current["seq"]),
        query_text=query_text,
        limit=history_limit,
    )
    context: dict[str, Any] = {
        "task": "decide_pair",
        "run_id": run_id,
        "stream_id": run["stream_id"],
        "previous": frame_brief(previous),
        "current": frame_brief(current),
        "gap_seconds": round(
            _seconds_between(previous["capture_utc"], current["capture_utc"]), 3
        ),
        "gap_note": "时间差只是观测信息；长缺帧不自动切分，也不证明空档内持续操作。",
        "evidence_note": (
            "单帧描述可能有误；ocr_lines 是冻结 OCR 的片段，可用于核对应用、页面类型、"
            "标题和联系人。画面仍是主要证据，描述与 OCR 冲突时以可见画面和 OCR 为准。"
        ),
        "current_event": event_section,
        "pending": pending_section,
        "allowed_new_event_start_frame_ids": [
            {"frame_id": row["frame_id"], "seq": int(row["seq"]), "capture_time": original_time(row)}
            for row in allowed_starts
        ],
        "allowed_evidence_frame_ids": [
            {"frame_id": row["frame_id"], "seq": int(row["seq"]), "capture_time": original_time(row)}
            for row in allowed_evidence
        ],
        "history_candidates": candidates,
        "history_note": "候选只来自同流同版本已结束事件；当前事件 ID 表示延续，返回空字符串表示无接续。",
        "missing_fields": {
            "previous": missing_fields(previous),
            "current": missing_fields(current),
        },
    }
    if extra:
        context.update(extra)
    hint = entry_correspondence(previous, current)
    if hint:
        hint["note"] += (" 核对入口页面的选中标签、搜索结果或聊天卡片。"
                         "入口和详情能明确对应时，将来源、可见标题写入事实并引用两帧；"
                         "缺少入口标识时只记录查看。点赞按钮、文章正文均不能证明机主意图。")
        context["entry_correspondence"] = hint
    return_hint = return_to_list(previous, current)
    if return_hint:
        context["return_to_list"] = return_hint
    elif current_event is not None:
        resumption = content_resumption(
            store, run_id, current_event["event_id"], current
        )
        if resumption:
            context["content_resumption"] = resumption
    outgoing = outgoing_message_evidence(settings, store, previous, current)
    if outgoing:
        context["outgoing_message_evidence"] = outgoing
    trimmed = _enforce_budget(context, max_chars)
    trim.update(trimmed)
    return context, trim


_LIST_MARKERS = re.compile(
    r"搜索结果|发现|推荐|首页|同城|列表|多条|会话列表|通讯录|消息列表|朋友圈|feed|推荐流|信息流|频道"
)
_STOP_TERMS = {
    "截图", "页面", "社交", "平台", "用户", "动态", "内容", "显示", "分享", "发布",
    "文章", "视频", "图片", "评论", "当前", "上一", "一条", "多条", "界面", "手机",
    "文字", "作者", "标题", "正文", "详情", "打开", "查看", "浏览", "今天", "我的",
}


def entry_correspondence(previous: Any, current: Any) -> dict[str, Any] | None:
    """仅当上一帧像列表、当前帧像详情时，给出列表入口对应证据。

    只提供可见证据，不直接决定边界；当前帧本身仍是列表/信息流时不提示，
    避免把“继续浏览列表”误导向入口→详情。
    """
    prev_ocr = (previous["ocr_text"] or "")
    prev_desc = (previous["description_text"] or "")
    prev_text = prev_ocr + "\n" + prev_desc
    cur_ocr = (current["ocr_text"] or "")
    cur_desc = (current["description_text"] or "")
    cur_text = cur_ocr + "\n" + cur_desc
    if not prev_text.strip() or not cur_text.strip():
        return None
    if not _LIST_MARKERS.search(prev_text) or not re.search(
        r"搜索结果页|搜索结果列表|多条|列表|多篇|推荐流|信息流|首页", prev_text
    ):
        return None
    # 当前帧仍像列表/信息流：不是入口→详情。
    if re.search(r"搜索结果页|搜索结果列表|多条|列表|多篇|推荐流|信息流|首页", cur_text):
        return None
    terms: list[str] = []
    # 只用当前帧 OCR 的标题/作者行做匹配，避免把描述里的整句套话当成证据。
    for match in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,12}", cur_ocr):
        term = match.strip()
        if len(term) < 2 or term in _STOP_TERMS:
            continue
        if term not in terms:
            terms.append(term)
    matched = [term for term in terms if term in prev_text]
    strong = [term for term in matched
              if len(term) >= 4 or re.fullmatch(r"[A-Za-z0-9_.-]{3,}", term)]
    if not strong:
        return None
    return {
        "previous_contains_current_terms": True,
        "matched_terms": matched[:8],
        "note": (
            "上一帧是列表/信息流，当前帧像其中一条内容的详情，且当前作者/标题可在上一帧读到。"
            "从列表进入该内容属于同一任务内的进入步骤；点击进入、页面变成独立详情页本身都不是新事件证据。"
            "若仍判 new，basis 必须说明为何该对应不成立（内容主体或事项确实改变）。"
        ),
    }


def _terms(text: str) -> list[str]:
    terms: list[str] = []
    for match in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,12}", text):
        term = match.strip()
        if len(term) < 2 or term in _STOP_TERMS:
            continue
        if term not in terms:
            terms.append(term)
    return terms


def _ocr_file(settings: Any, row: Any) -> Path | None:
    meta = parse_metadata(row["input_metadata_json"])
    ref = str(meta.get("ocr_ref") or "")
    candidates: list[Path] = []
    if ref:
        path = Path(ref)
        candidates.append(path if path.is_absolute() else settings.root / path)
        try:
            candidates.append(settings.path("paths.ocr_result") / path)
        except ValueError:
            pass
    source = Path(str(row["source_path"] or ""))
    try:
        candidates.append(settings.path("paths.ocr_result") / source.with_suffix(".md"))
    except ValueError:
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


_CHAT_UI_TERMS = re.compile(
    r"发送|按住说话|输入消息|换行|分词|表情|相册|拍摄|语音|按住"
)
_KEYBOARD_KEYS = {"Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P",
                  "A", "S", "D", "F", "G", "H", "J", "K", "L"}


def _has_chat_ui(text: str) -> bool:
    """用输入栏/键盘线索确认是聊天界面，避免把图文中的绿色色块当成已发气泡。"""
    if _CHAT_UI_TERMS.search(text or ""):
        return True
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return sum(1 for line in lines if line in _KEYBOARD_KEYS) >= 3


def outgoing_message_evidence(settings: Any, store: EventStore, previous: Any,
                              current: Any) -> dict[str, Any] | None:
    """用 OCR 坐标与右侧绿色气泡核对“草稿→已发送”，作为可见证据。"""
    if not bool(settings.get("events.evidence.outgoing_bubbles", True)):
        return None
    prev_ocr = _ocr_file(settings, previous)
    cur_ocr = _ocr_file(settings, current)
    if prev_ocr is None or cur_ocr is None:
        return None
    try:
        prev_ocr_text = prev_ocr.read_text(encoding="utf-8")
        cur_ocr_text = cur_ocr.read_text(encoding="utf-8")
    except OSError:
        return None
    # 只在聊天界面启用；图文/文章里的绿色标注块不是消息气泡。
    if not (_has_chat_ui(prev_ocr_text) or _has_chat_ui(cur_ocr_text)):
        return None
    prev_blob = store.query_one("SELECT evidence_path FROM blobs WHERE sha256 = ?",
                                (previous["sha256"],))
    cur_blob = store.query_one("SELECT evidence_path FROM blobs WHERE sha256 = ?",
                               (current["sha256"],))
    if prev_blob is None or cur_blob is None:
        return None
    previous_frame = SimpleNamespace(image=Path(prev_blob["evidence_path"]), ocr=prev_ocr)
    current_frame = SimpleNamespace(image=Path(cur_blob["evidence_path"]), ocr=cur_ocr)
    try:
        new_phrase = confirm_sent(previous_frame, current_frame)
        bubbles = list(outgoing_bubbles(cur_ocr, Path(cur_blob["evidence_path"])))
    except Exception:  # noqa: BLE001 - 辅助证据不可用不阻断主流程
        return None
    if not new_phrase:
        return None
    return {
        "new_outgoing_phrase": new_phrase,
        "current_outgoing_bubbles": bubbles[:5],
        "note": (
            "编辑区/草稿文字随后出现在右侧绿色已发气泡，说明这是机主新发送的消息，"
            "不是草稿或他人发言。必须在 fact_changes 增加发送事实，并在摘要写已发送。"
        ),
    }


def content_resumption(store: EventStore, run_id: str, event_id: str,
                       current: Any) -> dict[str, Any] | None:
    """当前帧与当前事件近期确认帧有强文本对应时，提示可能是返回/继续同一内容。"""
    recent = list(store.query(
        "SELECT rf.* FROM frame_assignments a JOIN run_frames rf"
        " ON rf.run_id = a.run_id AND rf.frame_id = a.frame_id"
        " WHERE a.run_id = ? AND a.event_id = ? AND a.status = 'confirmed'"
        " ORDER BY rf.seq DESC LIMIT 8",
        (run_id, event_id),
    ))
    if not recent:
        return None
    current_terms = _terms(current["ocr_text"] or "")
    best: tuple[int, Any, list[str]] | None = None
    for prior in recent:
        if prior["frame_id"] == current["frame_id"]:
            continue
        prior_text = (prior["ocr_text"] or "") + "\n" + (prior["description_text"] or "")
        matched = [term for term in current_terms if term in prior_text]
        strong = [term for term in matched
                  if len(term) >= 4 or re.fullmatch(r"[A-Za-z0-9_.-]{3,}", term)]
        score = len(strong) + (1 if any(len(term) >= 6 for term in strong) else 0)
        if score >= 2 and (best is None or score > best[0]):
            best = (score, prior, matched)
    if best is None:
        return None
    _, prior, matched = best
    return {
        "matches_recent_confirmed_content": True,
        "matched_terms": matched[:8],
        "prior_frame_id": prior["frame_id"],
        "prior_frame_seq": int(prior["seq"]),
        "note": (
            "当前帧的作者/标题/对象与当前事件近期确认帧高度对应。"
            "如果中间只出现桌面、加载页或短暂导航，通常应延续当前事件；"
            "如果中间有无关任务，则按返回另开并考虑 continues_from。不要仅因中间帧是桌面就 new。"
        ),
    }


def return_to_list(previous: Any, current: Any) -> dict[str, Any] | None:
    """检测“具体内容→通用列表/信息流”的返回，作为边界提示。

    这是可见页面结构证据；仍由模型决定 same/new/defer。
    """
    prev_text = ((previous["ocr_text"] or "") + "\n" +
                 (previous["description_text"] or ""))
    cur_text = ((current["ocr_text"] or "") + "\n" +
                (current["description_text"] or ""))
    if not prev_text.strip() or not cur_text.strip():
        return None
    cur_is_list = bool(re.search(r"多条|列表|多篇|推荐流|信息流|三条|四条|五条", cur_text))
    prev_is_list = bool(re.search(r"多条|列表|多篇|推荐流|信息流|三条|四条|五条", prev_text))
    if not cur_is_list or prev_is_list:
        return None
    return {
        "current_frame_is_generic_list": True,
        "previous_frame_was_specific_content": True,
        "suggested_action": "new_or_defer",
        "suggested_start_frame_id": current["frame_id"],
        "note": (
            "当前帧从具体内容/详情返回到通用列表或信息流。若之后继续浏览该列表，"
            "新事件应从当前帧开始；不要继续沿用上一内容事件为 same。"
            "只有确认马上回到同一内容时才 defer。"
        ),
    }


def _enforce_budget(context: dict[str, Any], max_chars: int) -> dict[str, Any]:
    changes = {"trimmed_for_budget": [], "estimated_chars": 0}
    def size() -> int:
        return len(canonical_json(context))
    # 1) 历史候选从尾部裁剪；2) 轨迹从中间裁剪；3) 事件事实从尾部裁剪。
    while size() > max_chars and context.get("history_candidates"):
        context["history_candidates"].pop()
        changes["trimmed_for_budget"].append("history_candidates")
    while True:
        pending = context.get("pending") or {}
        trajectory = pending.get("trajectory") or []
        if size() <= max_chars or len(trajectory) <= 3:
            break
        del trajectory[len(trajectory) // 2]
        pending["trajectory_truncated"] = True
        context["pending"] = pending
        changes["trimmed_for_budget"].append("pending.trajectory")
    while True:
        current_event = context.get("current_event") or {}
        facts = current_event.get("facts") or []
        if size() <= max_chars or not facts:
            break
        facts.pop()
        current_event["facts"] = facts
        context["current_event"] = current_event
        changes["trimmed_for_budget"].append("current_event.facts")
    # 再退一步：裁剪 OCR 行，最后截短单帧描述。
    while size() > max_chars:
        trimmed_any = False
        for key in ("previous", "current"):
            lines = context.get(key, {}).get("ocr_lines", [])
            if lines:
                lines.pop()
                trimmed_any = True
                changes["trimmed_for_budget"].append(f"{key}.ocr_lines")
                break
        if not trimmed_any:
            break
    if size() > max_chars:
        for key in ("previous", "current"):
            desc = context.get(key, {}).get("description", "")
            if len(desc) > 300:
                context[key]["description"] = desc[:300]
                changes["trimmed_for_budget"].append(f"{key}.description")
    changes["estimated_chars"] = size()
    if size() > max_chars:
        raise ContextLimit(
            f"必要上下文 {size()} 字符超过预算 {max_chars}；请提高 events.context.max_chars 或缩短输入"
        )
    return changes


def build_init_context(
    *,
    run: Any,
    frame: Any,
    allowed_evidence: list[Any],
    settings: Any,
) -> dict[str, Any]:
    return {
        "task": "initialize_event",
        "run_id": run["run_id"],
        "stream_id": run["stream_id"],
        "frame": frame_brief(frame),
        "allowed_evidence_frame_ids": [
            {"frame_id": row["frame_id"], "seq": int(row["seq"]), "capture_time": original_time(row)}
            for row in allowed_evidence
        ],
        "instructions": "这是该时间流首个有效帧。建立开放事件，给出可核实观察和初始化事实。",
    }


def build_lookback_context(
    store: EventStore,
    *,
    run_id: str,
    run: Any,
    first: Any,
    last: Any,
    current_event: Any,
    pending: dict[str, Any],
    allowed_starts: list[Any],
    allowed_evidence: list[Any],
    settings: Any,
    selection_reason: str,
) -> dict[str, Any]:
    context, trim = build_pair_context(
        store, run_id=run_id, run=run, checkpoint=None, previous=first, current=last,
        current_event=current_event, pending=pending, allowed_starts=allowed_starts,
        allowed_evidence=allowed_evidence, settings=settings,
        extra={
            "task": "lookback_pending",
            "lookback": {
                "selection_reason": selection_reason,
                "representative_frame_ids": [first["frame_id"], last["frame_id"]],
                "note": "两张代表图通常为待定起点与最新目标；中间观察轨迹在 pending.trajectory。",
            },
        },
    )
    context["task"] = "lookback_pending"
    return context


def build_summary_context(
    store: EventStore,
    *,
    run_id: str,
    run: Any,
    event: Any,
    facts: list[dict[str, Any]],
    evidence_frames: list[Any],
    prior_summary: str,
    settings: Any,
) -> dict[str, Any]:
    max_chars = int(settings.get("events.context.summary_max_chars", 3500))
    try:
        subject = json.loads(event["subject_json"] or "{}")
    except json.JSONDecodeError:
        subject = {}
    context: dict[str, Any] = {
        "task": "render_summary",
        "run_id": run_id,
        "stream_id": run["stream_id"],
        "event_id": event["event_id"],
        "status": event["status"],
        "subject": subject,
        "active_facts": facts,
        "prior_summary": prior_summary,
        "evidence_frames": [
            {"frame_id": row["frame_id"], "seq": int(row["seq"]),
             "capture_time": original_time(row), "description": (row["description_text"] or "")[:260]}
            for row in evidence_frames
        ],
        "requirements": "只写可见动作和结果；一到三句；不写时间、电量、刷新细节或未显示的目的。",
    }
    _enforce_budget(context, max_chars)
    return context


def _last_confirmed_frame(store: EventStore, run_id: str, event_id: str) -> str | None:
    row = store.query_one(
        "SELECT rf.frame_id FROM frame_assignments a JOIN run_frames rf"
        " ON rf.run_id = a.run_id AND rf.frame_id = a.frame_id"
        " WHERE a.run_id = ? AND a.event_id = ? AND a.status = 'confirmed'"
        " ORDER BY rf.seq DESC LIMIT 1",
        (run_id, event_id),
    )
    return row["frame_id"] if row else None


def _frame_id_at(store: EventStore, run_id: str, seq: int) -> str | None:
    row = store.query_one(
        "SELECT frame_id FROM run_frames WHERE run_id = ? AND seq = ?", (run_id, seq)
    )
    return row["frame_id"] if row else None


def _seconds_between(a: str, b: str) -> float:
    from tools.event_store import parse_iso
    return (parse_iso(b) - parse_iso(a)).total_seconds()
