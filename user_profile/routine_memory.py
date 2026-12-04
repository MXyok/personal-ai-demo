"""Scoped, evidence-backed state-triggered routines."""
from collections import defaultdict
from contextlib import closing
from datetime import timedelta
import hashlib
import json
import sqlite3
import unicodedata

from user_profile.lupe_evolver import _as_time
from user_profile.topic_filter import clean_topics

SCHEMA = """
CREATE TABLE IF NOT EXISTS routine_patterns (routine_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS routine_overrides (routine_id TEXT PRIMARY KEY, action TEXT NOT NULL);
"""


def _bucket(at):
    return ("weekend" if at.weekday() >= 5 else "weekday") + ("-morning" if at.hour < 12 else
            "-afternoon" if at.hour < 18 else "-evening")


def _rows(events, as_of):
    seen = set()
    result = []
    for row in sorted(events, key=lambda item: item.get("end") or ""):
        if (row.get("status") != "closed" or row.get("subject") != "机主"
                or row.get("attribution_conflict") or row.get("disclaimer")
                or not row.get("owner_frame_ids") or not row.get("end")):
            continue
        key = row.get("chain_id") or row["id"]
        at = _as_time(row["end"]).astimezone(as_of.tzinfo)
        if key in seen or at > as_of:
            continue
        seen.add(key)
        result.append((row, at))
    return result


_GENERIC = {"社交媒体平台", "社交媒体", "短视频平台", "视频平台", "音乐应用", "未知", "unknown"}
_DEFAULT_ALIASES = {"douyin": "抖音", "com.ss.android.ugc.aweme": "抖音", "xiaohongshu": "小红书",
                    "com.xingin.xhs": "小红书", "bilibili": "哔哩哔哩", "neteasemusic": "网易云音乐"}


def _app_name(value, aliases):
    name = unicodedata.normalize("NFKC", str(value or "")).strip()
    return (aliases or {}).get(name.casefold(), _DEFAULT_ALIASES.get(name.casefold(), name))


def _event_app(event, aliases):
    choices = [event.get("app"), *(event.get("apps") or [])]
    return next((app for item in choices if (app := _app_name(item, aliases)) and app.casefold() not in _GENERIC), "")


def _habit_signal(row):
    action = row.get("action_kind") or row.get("action")
    if action not in {"view", "open", "search", "input", "compare", "complete", "play", "filter"}:
        return ""
    topics = clean_topics(row.get("concepts"))
    return topics[0] if topics and action in {"search", "compare", "complete", "filter"} else action


def _signals(events, as_of, aliases=None):
    previous = {}
    for row, at in _rows(events, as_of):
        app = _event_app(row, aliases)
        action = row.get("action_kind") or row.get("action")
        stream = row.get("device_id"), row.get("run_id")
        prior, ended = previous.get(stream, ("", None))
        if prior and app and action and prior != app and timedelta(0) <= at - ended <= timedelta(minutes=20):
            yield ("app_transition", _bucket(at), prior, app, action), row, at
        habit = _habit_signal(row)
        if app and habit:
            yield ("time_habit", _bucket(at), "", app, habit), row, at
        previous[stream] = (app, at)


def mine_routines(events, as_of, *, min_support=3, min_windows=2, dormant_days=21,
                  time_habit_min_days=2, app_aliases=None):
    grouped = defaultdict(list)
    for key, row, at in _signals(events, as_of, app_aliases):
        grouped[key].append((row, at))
    patterns = []
    for key, observations in grouped.items():
        kind, bucket, previous, app, action = key
        dates = {at.date() for _, at in observations}
        windows = {(at.date(), at.hour // 2) for _, at in observations}
        distinct = len(observations)
        last, last_at = observations[-1]
        ready = distinct >= min_support and len(windows) >= min_windows and (
            kind == "app_transition" or len(dates) >= time_habit_min_days)
        fingerprint = key[1:] if kind == "app_transition" else key
        patterns.append({
            "routine_id": hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False).encode()).hexdigest()[:20],
            "routine_type": kind,
            "trigger_context": {"bucket": bucket, "previous_app": previous, "unlocked": True},
            "expected_action": action, "target_app": app,
            "topic": next(iter(clean_topics(last.get("concepts"))), ""),
            "support_count": distinct, "distinct_days": len(dates), "distinct_windows": len(windows),
            "confidence": round(distinct / (distinct + 2) * min(1, len(windows) / min_windows), 3),
            "status": "dormant" if ready and as_of - last_at > timedelta(days=dormant_days)
                      else "active" if ready else "candidate",
            "evidence_event_ids": list(dict.fromkeys(row.get("event_id") or row["id"] for row, _ in observations))[-12:],
            "evidence_frame_ids": list(dict.fromkeys(fid for row, _ in observations
                                                   for fid in row["owner_frame_ids"]))[-24:],
            "last_seen_at": last_at.isoformat(),
        })
    return sorted(patterns, key=lambda row: (-row["confidence"], row["routine_id"]))


def match_routines(event, device_state, as_of, patterns, *, history=(), app_aliases=None):
    if (device_state.get("locked") is not False or any(device_state.get(key) for key in
            ("in_call", "dnd", "do_not_disturb", "fullscreen", "full_screen_video", "gaming", "screen_off"))
            or device_state.get("screen_on") is False):
        return []
    app = _event_app(event, app_aliases) or _event_app(
        {"app": device_state.get("foreground_app")}, app_aliases)
    bucket = _bucket(as_of)
    if not app:
        return []
    completed = set()
    for key, _, at in _signals(history, as_of, app_aliases):
        if key[0] == "time_habit" and at.date() == as_of.date() and key[1] == bucket:
            completed.add((key[3], key[4]))
    matches = []
    for row in patterns:
        trigger = row["trigger_context"]
        if row["status"] != "active" or row["confidence"] < 0.6 or trigger["bucket"] != bucket:
            continue
        if row.get("routine_type") == "time_habit":
            target = row["target_app"], row["expected_action"]
            if app != target[0] or target in completed or _habit_signal(event) == target[1]:
                continue
        elif trigger["previous_app"] != app:
            continue
        matches.append(dict(row, match_basis={"bucket": bucket, "app": app, "unlocked": True}))
    return matches


def evaluate_routines(events, as_of, **settings):
    events = list(events)
    aliases = settings.get("app_aliases")
    signals = list(_signals(events, as_of, aliases))
    if len(signals) < 2:
        return {"status": "insufficient_history", "tested": 0, "precision": None, "false_routine_rate": None}
    cutoff = signals[max(0, len(signals) * 2 // 3 - 1)][2]
    patterns = mine_routines(events, cutoff, **settings)
    tp = fp = missed = tn = negative_fp = tested = 0
    seen_habits = set()
    by_type = defaultdict(lambda: {"tested": 0, "correct": 0, "false": 0})
    for (kind, bucket, prior, app, action), _, at in signals:
        if kind == "time_habit":
            occurrence = (at.date(), bucket, app, action)
            if occurrence in seen_habits:
                continue
            seen_habits.add(occurrence)
        if at <= cutoff:
            continue
        tested += 1
        counts = by_type[kind]
        counts["tested"] += 1
        candidates = [row for row in patterns if row["routine_type"] == kind]
        matches = match_routines({"app": prior or app}, {"locked": False}, at, candidates, app_aliases=aliases)
        hit = False
        for row in matches:
            if (row["target_app"], row["expected_action"]) == (app, action):
                tp += 1
                counts["correct"] += 1
                hit = True
            else:
                fp += 1
                counts["false"] += 1
        missed += not hit
        for probe, lock in (("__unrelated__", False), (prior or app, True)):
            unexpected = match_routines({"app": probe}, {"locked": lock}, at, candidates, app_aliases=aliases)
            negative_fp += bool(unexpected)
            tn += not unexpected
    return {"status": "evaluated" if tested else "insufficient_history", "tested": tested,
            "correct": tp, "false": fp, "missed": missed, "negative_tested": tn + negative_fp,
            "negative_false": negative_fp, "by_type": dict(by_type),
            "precision": tp / (tp + fp) if tp + fp else None,
            "false_routine_rate": negative_fp / (tn + negative_fp) if tn + negative_fp else None}


class RoutineMemory:
    def __init__(self, path, feedback=None):
        self.path = path
        self.feedback = feedback

    def refresh(self, events, as_of, **settings):
        rows = mine_routines(events, as_of, **settings)
        with closing(sqlite3.connect(self.path, timeout=5)) as conn, conn:
            conn.executescript(SCHEMA)
            conn.execute("DELETE FROM routine_patterns")
            conn.executemany("INSERT INTO routine_patterns VALUES(?,?)",
                             [(row["routine_id"], json.dumps(row, ensure_ascii=False)) for row in rows])

    def list(self):
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='routine_patterns'").fetchone():
                return []
            rows = conn.execute("SELECT payload, action FROM routine_patterns LEFT JOIN routine_overrides "
                                "USING(routine_id)").fetchall()
        result = []
        feedback = self.feedback() if self.feedback else {}
        for raw, action in rows:
            row = json.loads(raw)
            if action == "disable":
                row["status"] = "disabled"
            elif action == "confirm":
                row.update(status="active", confidence=1.0)
            elif row["status"] == "active":
                outcomes = feedback.get(row["routine_id"], [])
                rejections = outcomes.count("reject")
                consecutive_ignores = next((i for i, outcome in enumerate(reversed(outcomes))
                                            if outcome != "ignore"), len(outcomes))
                row["confidence"] = round(max(0.0, row["confidence"] - 0.16 * rejections
                                              - 0.08 * (consecutive_ignores // 2)), 3)
                if rejections >= 2:
                    row["status"] = "dormant"
            result.append(dict(row, override=action))
        return sorted(result, key=lambda row: (-row["confidence"], row["routine_id"]))

    def override(self, routine_id, action):
        if action not in {"confirm", "disable", "revoke"}:
            raise ValueError("无效的例程操作")
        if not any(row["routine_id"] == routine_id for row in self.list()):
            raise KeyError(routine_id)
        with closing(sqlite3.connect(self.path, timeout=5)) as conn, conn:
            if action == "revoke":
                conn.execute("DELETE FROM routine_overrides WHERE routine_id=?", (routine_id,))
            else:
                conn.execute("INSERT OR REPLACE INTO routine_overrides VALUES(?,?)", (routine_id, action))
