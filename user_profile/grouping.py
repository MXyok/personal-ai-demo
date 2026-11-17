"""支持单元分组与去重。

规则（``profile-rules-v1``）：

* 同一事件的多条事实/多张截图只贡献一个支持单元；
* 同一接续链（continues_from）对同一结论只贡献一个支持单元；
* 30 分钟内重复打开同一对象按固定起点窗口合并；不同对象不因同一窗口被合并；
* 次数门槛按去重后的可核实支持单元计算，证据仍可保留多个事实/截图解释过程。

固定起点窗口：``floor(observed_ts / window_seconds)``，避免相邻复访无限串联。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from user_profile.features import Observation


@dataclass
class SupportUnit:
    grouping_key: str
    concept_key: str
    event_ids: list[str]
    fact_ids: list[str]
    frame_ids: list[str]
    primary: Observation
    first_observed: str
    last_observed: str
    bucket_start: str
    dedupe_reason: str
    content_hash: str
    action_kinds: list[str] = field(default_factory=list)
    members: list[Observation] = field(default_factory=list)

    @property
    def unit_id(self) -> str:
        return "unit-" + hashlib.sha256(
            f"{self.concept_key}|{self.grouping_key}".encode("utf-8")
        ).hexdigest()[:20]

    @property
    def support_sha(self) -> str:
        return self.primary.primary_sha256


def _bucket(ts: float, window_minutes: int, tz: ZoneInfo) -> tuple[str, int]:
    seconds = max(60, int(window_minutes) * 60)
    start = int(ts // seconds) * seconds
    iso = datetime.fromtimestamp(start, tz=tz).isoformat(timespec="seconds")
    return iso, start


def _choose_primary(members: list[Observation]) -> Observation:
    with_frame = [item for item in members if item.primary_sha256]
    pool = with_frame or members
    return sorted(pool, key=lambda item: (item.observed_ts, item.event_id, item.fact_id))[0]


def group_concept_units(
    observations: Iterable[Observation],
    concept_key: str,
    *,
    window_minutes: int = 30,
    tz: ZoneInfo | None = None,
) -> list[SupportUnit]:
    """兴趣/偏好：按事件/接续链/30 分钟同对象去重。"""
    tz = tz or ZoneInfo("Asia/Shanghai")
    matching = [obs for obs in observations if _has_concept(obs, concept_key)]
    if not matching:
        return []

    # 1) 事件内合并：同一事件同一概念只保留一个候选成员组。
    by_event: dict[str, list[Observation]] = {}
    for obs in matching:
        by_event.setdefault(obs.event_id, []).append(obs)

    # 2) 接续链合并。
    by_chain: dict[str, list[Observation]] = {}
    for event_members in by_event.values():
        root = event_members[0].chain_root
        by_chain.setdefault(root, []).extend(event_members)

    # 3) 非接续链事件按固定 30 分钟窗口 + 对象合并。
    units: list[SupportUnit] = []
    for root, chain_members in by_chain.items():
        events = {item.event_id for item in chain_members}
        if len(events) > 1 or (chain_members[0].chain_root != chain_members[0].event_id):
            primary = _choose_primary(chain_members)
            bucket_iso, _ = _bucket(primary.observed_ts, window_minutes, tz)
            units.append(_make_unit(
                concept_key, f"chain:{root}:{concept_key}", chain_members, primary,
                bucket_iso, "同一接续链对同一结论合并，只计一个支持单元",
                tz=tz,
            ))
            continue
        # 单事件（可能多事实）：事件内只计一个单元，再按对象 + 固定窗口聚合。
        primary = _choose_primary(chain_members)
        bucket_iso, _ = _bucket(primary.observed_ts, window_minutes, tz)
        key = f"obj:{primary.object_key}:{bucket_iso}:{concept_key}"
        units.append(_make_unit(
            concept_key, key, chain_members, primary, bucket_iso,
            "同一事件内多事实/多截图合并；30 分钟固定窗口内同一对象合并",
            tz=tz,
        ))

    # 4) 同一对象同一窗口的多个独立事件合并为一个单元。
    merged: dict[str, list[SupportUnit]] = {}
    for unit in units:
        merged.setdefault(unit.grouping_key, []).append(unit)
    out: list[SupportUnit] = []
    for key, group in merged.items():
        members: list[Observation] = []
        for unit in group:
            members.extend(unit.members)
        primary = _choose_primary(members)
        reason = group[0].dedupe_reason
        if len(group) > 1 and not reason.startswith("同一接续链"):
            reason = "30 分钟固定窗口内重复打开同一对象，合并为一个支持单元（保留全部事实/截图）"
        bucket_iso = group[0].bucket_start
        out.append(_make_unit(concept_key, key, members, primary, bucket_iso, reason, tz=tz))
    out.sort(key=lambda unit: (unit.primary.observed_ts, unit.unit_id))
    return out


def group_pattern_units(
    observations: Iterable[Observation],
    *,
    scene: str,
    app: str = "",
    window_minutes: int = 30,
    tz: ZoneInfo | None = None,
) -> list[SupportUnit]:
    """重复模式：同一场景/应用在固定 30 分钟窗口内只计一次出现。"""
    tz = tz or ZoneInfo("Asia/Shanghai")
    matching = [
        obs for obs in observations
        if obs.scene == scene and (not app or obs.app == app)
    ]
    if not matching:
        return []
    by_bucket: dict[str, list[Observation]] = {}
    for obs in matching:
        bucket_iso, _ = _bucket(obs.observed_ts, window_minutes, tz)
        key = f"pattern:{scene}:{app}:{bucket_iso}"
        by_bucket.setdefault(key, []).append(obs)
    out = []
    for key, members in by_bucket.items():
        # 窗口内同事件/接续链仍只算一次；窗口本身即一次独立出现。
        events: dict[str, Observation] = {}
        for obs in sorted(members, key=lambda item: item.observed_ts):
            events.setdefault(obs.chain_root, obs)
        chosen = list(events.values())
        primary = _choose_primary(chosen)
        out.append(_make_unit(
            f"pattern:{scene}:{app}", key, chosen, primary,
            _bucket(primary.observed_ts, window_minutes, tz)[0],
            "重复模式按固定 30 分钟窗口计一次独立出现；同窗口同事件/接续链不重复计",
            tz=tz,
        ))
    out.sort(key=lambda unit: (unit.primary.observed_ts, unit.unit_id))
    return out


def group_intent_units(
    observations: Iterable[Observation],
    intent_key: str,
    *,
    window_minutes: int = 30,
    tz: ZoneInfo | None = None,
) -> list[SupportUnit]:
    """同一意图目标的步骤：先按事件/接续链分组，再合并短时重复的同一动作组。"""
    tz = tz or ZoneInfo("Asia/Shanghai")
    matching = [
        obs for obs in observations
        if obs.intent and obs.intent.get("key") == intent_key
    ]
    if not matching:
        return []
    by_root: dict[str, list[Observation]] = {}
    for obs in matching:
        by_root.setdefault(obs.chain_root, []).append(obs)

    def signature(members: list[Observation]) -> str:
        items = sorted({
            f"{obs.action_kind}|{((obs.result or obs.object_label) or '').strip()[:100]}"
            for obs in members
            if obs.self_authored or (obs.intent or {}).get("goal_hit")
        })
        return "||".join(items[:8])

    merged: dict[str, list[Observation]] = {}
    for root, members in by_root.items():
        primary = _choose_primary(members)
        bucket_iso, _ = _bucket(primary.observed_ts, window_minutes, tz)
        key = f"sig:{signature(members)}:{bucket_iso}"
        merged.setdefault(key, []).extend(members)

    out = []
    for key, members in merged.items():
        primary = _choose_primary(members)
        bucket_iso, _ = _bucket(primary.observed_ts, window_minutes, tz)
        roots = {obs.chain_root for obs in members}
        reason = "同一事件/接续链对同一意图只计一个支持单元"
        if len(members) > 1:
            reason = "同一接续链或短时重复的同一动作组合并为一个支持单元，步骤仍保留"
        out.append(_make_unit(
            f"intent:{intent_key}", f"intent:{intent_key}:{key}",
            members, primary, bucket_iso, reason, tz=tz,
        ))
    out.sort(key=lambda unit: (unit.primary.observed_ts, unit.unit_id))
    return out


def _make_unit(concept_key: str, grouping_key: str, members: list[Observation],
               primary: Observation, bucket_start: str, dedupe_reason: str,
               *, tz: ZoneInfo) -> SupportUnit:
    event_ids = sorted({obs.event_id for obs in members})
    fact_ids = sorted({obs.fact_id for obs in members})
    frame_ids = sorted({frame for obs in members for frame in obs.frame_ids})
    action_kinds = sorted({obs.action_kind for obs in members})
    first = min(obs.observed_time for obs in members)
    last = max(obs.observed_time for obs in members)
    content = hashlib.sha256(
        "|".join([concept_key, grouping_key, *fact_ids, *frame_ids]).encode("utf-8")
    ).hexdigest()
    return SupportUnit(
        grouping_key=grouping_key,
        concept_key=concept_key,
        event_ids=event_ids,
        fact_ids=fact_ids,
        frame_ids=frame_ids,
        primary=primary,
        first_observed=first,
        last_observed=last,
        bucket_start=bucket_start,
        dedupe_reason=dedupe_reason,
        content_hash=content,
        action_kinds=action_kinds,
        members=members,
    )


def _has_concept(obs: Observation, concept_key: str) -> bool:
    return any(item.get("key") == concept_key for item in obs.concepts)


__all__ = [
    "SupportUnit",
    "group_concept_units",
    "group_pattern_units",
    "group_intent_units",
]
