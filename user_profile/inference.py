"""从去重证据生成画像/意图候选与版本草稿（不写库）。

类型门槛（``profile-rules-v1``）：

* 兴趣：1 个独立支持单元 → 候选；≥3 个且关键证据核实 → 有支持；
* 选择偏好：≥3 个可核实选择且能识别比较维度；纯浏览不升级；
* 重复模式：≥3 个独立 30 分钟时段；只表述本观测范围；
* 意图：单个清晰输入/比较/办理动作链可支持；纯浏览只产生候选。

支持程度：limited / some / strong；用户确认状态单列（见 store/overrides）。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from user_profile import taxonomy
from user_profile.config import ProfileConfig
from user_profile.features import Observation
from user_profile.grouping import (
    SupportUnit,
    group_concept_units,
    group_intent_units,
    group_pattern_units,
)


@dataclass
class CounterDraft:
    event_id: str
    fact_id: str
    frame_id: str
    sha256: str
    observed_time: str
    reason: str
    text: str = ""

    def public(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "fact_id": self.fact_id,
            "frame_id": self.frame_id,
            "sha256": self.sha256,
            "observed_time": self.observed_time,
            "reason": self.reason,
            "text": self.text,
        }


@dataclass
class IntentStepDraft:
    step_no: int
    action: str
    object_label: str
    observed_time: str
    stage_before: str
    stage_after: str
    fact_id: str
    frame_ids: list[str]
    basis: str


@dataclass
class AssertionDraft:
    assertion_type: str
    concept_key: str
    concept_name: str
    object_label: str
    scene_label: str
    identity_key: str
    text: str
    maturity: str
    support_level: str
    intent_stage: str
    support_count: int
    distinct_action_types: int
    units: list[SupportUnit]
    alternatives: list[str] = field(default_factory=list)
    counter_evidence: list[CounterDraft] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    steps: list[IntentStepDraft] = field(default_factory=list)
    eligible_for_support: bool = False
    needs_verification: bool = False
    review_state: str = "none"
    review_reason: str = ""
    grouping_rule: str = "event/chain dedupe + 30m fixed window"

    def public(self) -> dict[str, Any]:
        return {
            "type": self.assertion_type,
            "concept_key": self.concept_key,
            "name": self.concept_name,
            "object": self.object_label,
            "scene": self.scene_label,
            "identity_key": self.identity_key,
            "text": self.text,
            "maturity": self.maturity,
            "support_level": self.support_level,
            "intent_stage": self.intent_stage,
            "support_count": self.support_count,
            "distinct_action_types": self.distinct_action_types,
            "alternatives": self.alternatives,
            "counter_evidence": [item.public() for item in self.counter_evidence],
            "coverage": self.coverage,
            "eligible_for_support": self.eligible_for_support,
            "needs_verification": self.needs_verification,
            "review_state": self.review_state,
            "review_reason": self.review_reason,
        }


def _identity(kind: str, concept_key: str, object_label: str, scene: str) -> str:
    body = "|".join([kind, concept_key, object_label, scene])
    return "id-" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]


def _dedupe_choice_units(observations: list[Observation]) -> list[list[Observation]]:
    groups: dict[str, list[Observation]] = {}
    for obs in observations:
        groups.setdefault(obs.chain_root, []).append(obs)
    return [groups[key] for key in sorted(groups, key=lambda key: min(
        item.observed_ts for item in groups[key]
    ))]


def _counter_evidence(observations: Iterable[Observation], *, reason: str) -> list[CounterDraft]:
    out = []
    for obs in sorted(observations, key=lambda item: item.observed_ts):
        if obs.disclaimer or (
            obs.self_authored and taxonomy.has_dislike(
                " ".join([obs.result, obs.object_label])
            )
        ):
            out.append(CounterDraft(
                event_id=obs.event_id, fact_id=obs.fact_id,
                frame_id=obs.primary_frame_id, sha256=obs.primary_sha256,
                observed_time=obs.observed_time,
                reason="同一对象/场景下出现直接否定或“替他人”声明",
                text=obs.result or obs.object_label,
            ))
    return out


def _meaningful_types(units: list[SupportUnit]) -> int:
    """只把输入/发送/完成算作“不同动作类型”；浏览+打开不构成强支持。"""
    kinds = {
        kind for unit in units for kind in unit.action_kinds
        if kind in {"input", "send", "complete"}
    }
    return len(kinds)


def _support_level(*, maturity: str, verified: bool, distinct_actions: int,
                   counter: int, direct_proof: bool = False) -> str:
    if maturity != "supported" or not verified or counter:
        return "limited"
    if distinct_actions >= 2 or direct_proof:
        return "strong"
    return "some"


def _time_range(units: list[SupportUnit]) -> str:
    if not units:
        return "—"
    return f"{units[0].first_observed} ~ {units[-1].last_observed}"


def _interest_text(name: str, units: list[SupportUnit], *, supported: bool,
                   threshold: int, counter: int, eligible: bool = False) -> str:
    last = units[-1].last_observed if units else "—"
    if supported:
        text = (
            f"当前记录范围内关注「{name}」相关内容：{len(units)} 个独立支持单元，"
            f"最近一次 {last}。该结论仅表示本范围/本设备内关注该主题。"
        )
        if counter:
            text += "同时存在直接否定或“替他人”声明，已标待复核，暂不按无争议结论使用。"
        return text
    if eligible:
        return (
            f"可能关注「{name}」：已有 {len(units)} 个独立支持单元，达到 {threshold} 个门槛，"
            f"但关键证据核验尚未完成，暂按候选展示。最近一次 {last}。"
        )
    return (
        f"可能关注「{name}」：只有 {len(units)} 个独立支持单元"
        f"（升级需要 {threshold} 个），最近一次 {last}。当前仅为候选。"
    )


def _pattern_text(scene: str, units: list[SupportUnit], *, supported: bool,
                  threshold: int, eligible: bool = False) -> str:
    if supported:
        return (
            f"本次观测范围内，{scene}相关操作在 {len(units)} 个独立 30 分钟时段重复出现"
            f"（{_time_range(units)}）。这是本范围的重复模式，不表示每天或长期都会如此。"
        )
    if eligible:
        return (
            f"{scene}相关操作在本次范围内出现 {len(units)} 个独立时段，达到 {threshold} 个门槛，"
            "但关键证据核验尚未完成，暂按候选展示。"
        )
    return (
        f"{scene}相关操作在本次范围内出现 {len(units)} 个独立时段，"
        f"未达到 {threshold} 个，暂不作为重复模式。"
    )


INTENT_COMPLETION_RULES: dict[str, tuple[str, ...]] = {
    # 只有对象一致的“完成”动作才算完成；发送消息只完成该消息，不自动完成更远目标。
    "breakfast_confirm": ("已发确认", "发确认", "确认数量", "回复够"),
    "project_meeting": ("会开完了", "例会开完", "汇报完成", "汇报完了", "已组织", "已经组织"),
    "knowledge_graph": ("讨论完", "问完", "确认完", "结论确定"),
    "lining_endorsement": ("问到", "客服回复", "已了解", "咨询完"),
    "sleep_review": ("看完", "已了解", "复查完"),
}


def _intent_stage(observations: list[Observation], intent_key: str = "") -> tuple[str, str]:
    for obs in sorted(observations, key=lambda item: item.observed_ts, reverse=True):
        if obs.abandon:
            return "abandoned", "用户明确说明放弃"
    # 目标特定的“完成”规则：例如确认早餐数量可由一条回复完成；
    # 项目例会/汇报不会因为发了一条消息就自动算完成。
    if intent_key == "breakfast_confirm" and any(
        obs.action_kind == "send" and obs.self_authored
        for obs in observations
    ):
        return "completed", "机主发送了对象一致的确认消息；只表示该确认步骤完成"
    for obs in sorted(observations, key=lambda item: item.observed_ts, reverse=True):
        if obs.completion and obs.self_authored:
            return "completed", "机主本人在同目标动作中给出完成/发送证据"
        if obs.action_kind in {"send", "complete"} and obs.self_authored:
            continue
    if any(obs.self_authored or (obs.intent or {}).get("goal_hit") for obs in observations):
        return "in_progress", "出现机主本人的输入/发送/目标导向动作，尚未见完成证据"
    return "unknown", "只有浏览或间接内容，无法判断阶段"


def _intent_text(label: str, steps: list[IntentStepDraft], stage: str,
                 stage_reason: str, support: int) -> str:
    stage_label = {
        "unknown": "阶段未知", "in_progress": "进行中",
        "completed": "已完成", "abandoned": "用户声明放弃",
    }.get(stage, "阶段未知")
    step_text = "；".join(
        f"{index + 1}) {step.observed_time[11:16]} {step.action}{step.object_label[:60]}"
        for index, step in enumerate(steps[:6])
    )
    return f"{label}：{stage_label}（{stage_reason}）。已观察步骤：{step_text or '无'}。"


def draft_assertions(
    observations: list[Observation],
    config: ProfileConfig,
    *,
    concept_labels: dict[str, str] | None = None,
    tz: ZoneInfo | None = None,
) -> list[AssertionDraft]:
    tz = tz or ZoneInfo("Asia/Shanghai")
    labels = concept_labels or {}
    drafts: list[AssertionDraft] = []
    interest_keys: dict[str, list[Observation]] = {}
    for obs in observations:
        for concept in obs.concepts:
            interest_keys.setdefault(str(concept["key"]), []).append(obs)

    # ---------------------------------------------------------------- 兴趣
    for concept_key, members in sorted(interest_keys.items()):
        concept = members[0].concepts and next(
            (item for item in members[0].concepts if item.get("key") == concept_key), {}
        )
        name = labels.get(concept_key) or (concept or {}).get("name") or concept_key
        scene = (concept or {}).get("scene") or taxonomy.detect_scene(
            members[0].text, members[0].object_label
        )
        units = group_concept_units(
            observations, concept_key,
            window_minutes=config.dedupe_window_minutes, tz=tz,
        )
        if not units:
            continue
        counter = _counter_evidence(
            [obs for unit in units for obs in unit.members], reason="interest"
        )
        threshold = int(config.thresholds.get("interest", 3))
        eligible = len(units) >= threshold
        drafts.append(AssertionDraft(
            assertion_type="interest",
            concept_key=concept_key,
            concept_name=name,
            object_label=name,
            scene_label=scene,
            identity_key=_identity("interest", concept_key, name, scene),
            text=_interest_text(name, units, supported=False, threshold=threshold,
                                counter=len(counter), eligible=eligible),
            maturity="candidate",
            support_level="limited",
            intent_stage="unknown",
            support_count=len(units),
            distinct_action_types=_meaningful_types(units),
            units=units,
            alternatives=[
                "短时算法推荐/信息流聚集，未必代表持续兴趣",
                "内容可能来自他人分享、工作安排或替他人查看",
            ],
            counter_evidence=counter,
            coverage={"observations": len(members), "unique_events": len({m.event_id for m in members})},
            eligible_for_support=eligible,
            needs_verification=eligible,
            review_state="needs_review" if counter else "none",
            review_reason="存在未解决的直接反证" if counter else "",
            grouping_rule=f"event/chain dedupe + {config.dedupe_window_minutes}m fixed window (same object)",
        ))

    # ---------------------------------------------------------------- 偏好
    for concept_key, members in sorted(interest_keys.items()):
        def _dims(obs: Observation) -> list[str]:
            return taxonomy.comparison_dimensions(
                " ".join([obs.summary, obs.object_label, obs.result])
            )
        relevant = [
            obs for obs in members
            if taxonomy.has_choice(obs.summary + " " + obs.object_label + " " + obs.result)
            or taxonomy.has_comparison(obs.summary + " " + obs.object_label + " " + obs.result)
            or _dims(obs)
        ]
        if not relevant:
            continue
        # 偏好只对“选择/比较”有意义的对象/场景生成候选，避免把泛主题误当偏好。
        pref_scenes = {"购物消费", "股票投资"}
        if members[0].scene not in pref_scenes and concept_key not in {
            "new_energy_car", "huawei_harmony", "home_goods"
        }:
            continue
        concept = next((item for item in members[0].concepts if item.get("key") == concept_key), {})
        name = labels.get(concept_key) or concept.get("name") or concept_key
        scene = concept.get("scene") or taxonomy.detect_scene(members[0].text, members[0].object_label)
        # 可核实选择必须来自机主本人的输入/办理/完成动作；页面上的
        # “加入购物车/立即购买”按钮文字只是浏览，不能计入选择次数。
        # 可核实选择必须有完成/选择语义的机主动作；单纯查看商品页不计。
        choice_groups = _dedupe_choice_units([
            obs for obs in relevant
            if obs.completion or obs.action_kind == "complete"
        ])
        dims = sorted({dim for obs in relevant for dim in _dims(obs)})
        threshold = int(config.thresholds.get("preference", 3))
        eligible = len(choice_groups) >= threshold and bool(dims)
        counter = _counter_evidence(relevant, reason="preference")
        if eligible:
            text = (
                f"在「{name}」相关选择中，本次范围内有 {len(choice_groups)} 次可核实选择/比较，"
                f"识别到比较维度：{'、'.join(dims)}。偏好限定在该对象/场景，不外推到全部消费。"
            )
        else:
            text = (
                f"暂不能形成「{name}」的选择偏好：只有 {len(choice_groups)} 次可核实选择/比较，"
                f"门槛为 {threshold} 次"
                + (f"，比较维度：{'、'.join(dims)}" if dims else "，且未能识别比较维度")
                + "。当前只有浏览候选，不能把浏览频次当作选择偏好；"
                + "偏好限定在该对象/场景，不外推到全部消费或性格。"
            )
        drafts.append(AssertionDraft(
            assertion_type="preference",
            concept_key=concept_key,
            concept_name=name,
            object_label=name,
            scene_label=scene,
            identity_key=_identity("preference", concept_key, name, scene),
            text=text,
            maturity="candidate",
            support_level="limited",
            intent_stage="unknown",
            support_count=len(choice_groups),
            distinct_action_types=len({
                obs.action_kind for group in choice_groups for obs in group
                if obs.action_kind in {"input", "send", "complete"}
            }),
            units=[
                # 偏好支持单元沿用事件/接续链去重；同一事件内多事实只算一次。
                UnitShim(group[0], concept_key, config.dedupe_window_minutes, tz)
                for group in choice_groups
            ],
            alternatives=[
                "浏览/算法推荐不等于实际购买或选择",
                "可能是在替他人挑选或只是了解行情",
            ],
            counter_evidence=counter,
            coverage={"observations": len(relevant), "dimensions": dims},
            eligible_for_support=eligible,
            needs_verification=eligible,
            review_state="needs_review" if counter else "none",
            review_reason="存在未解决的直接反证" if counter else "",
            grouping_rule="choice event/chain dedupe; browsing excluded from choice count",
        ))

    # ---------------------------------------------------------------- 重复模式
    scenes: dict[str, list[Observation]] = {}
    for obs in observations:
        scenes.setdefault(obs.scene, []).append(obs)
    for scene, members in sorted(scenes.items()):
        if scene in {"其他", "系统设置"}:
            continue
        units = group_pattern_units(
            observations, scene=scene,
            window_minutes=config.dedupe_window_minutes, tz=tz,
        )
        if len(units) < 2:
            continue
        threshold = int(config.thresholds.get("pattern", 3))
        eligible = len(units) >= threshold
        counter = _counter_evidence([obs for unit in units for obs in unit.members],
                                    reason="pattern")
        drafts.append(AssertionDraft(
            assertion_type="pattern",
            concept_key="pattern_" + hashlib.sha256(scene.encode("utf-8")).hexdigest()[:12],
            concept_name=f"{scene}重复模式",
            object_label=scene,
            scene_label=scene,
            identity_key=_identity("pattern", scene, scene, scene),
            text=_pattern_text(scene, units, supported=False, threshold=threshold,
                               eligible=eligible),
            maturity="candidate",
            support_level="limited",
            intent_stage="unknown",
            support_count=len(units),
            distinct_action_types=_meaningful_types(units),
            units=units,
            alternatives=[
                "本次观测窗口内的短时重复，不代表长期习惯或每日固定行为",
                "可能由当天特定任务/信息流造成",
            ],
            counter_evidence=counter,
            coverage={"observations": len(members), "unique_events": len({m.event_id for m in members})},
            eligible_for_support=eligible,
            needs_verification=eligible,
            review_state="needs_review" if counter else "none",
            review_reason="存在未解决的直接反证" if counter else "",
            grouping_rule=f"{config.dedupe_window_minutes}m fixed-window occurrence count",
        ))

    # ---------------------------------------------------------------- 意图
    intent_groups: dict[str, list[Observation]] = {}
    for obs in observations:
        if obs.intent:
            intent_groups.setdefault(str(obs.intent["key"]), []).append(obs)
    for key, members in sorted(intent_groups.items()):
        label = str(members[0].intent.get("label") or key)
        scene = str(members[0].intent.get("scene") or members[0].scene)
        units = group_intent_units(
            observations, key, window_minutes=config.dedupe_window_minutes, tz=tz,
        )
        if not units:
            continue
        has_goal = any((obs.intent or {}).get("goal_hit") or obs.self_authored for obs in members)
        stage, stage_reason = _intent_stage(members, key)
        steps = _intent_steps(members, stage)
        eligible = has_goal and len(units) >= int(config.thresholds.get("intent", 1))
        counter = _counter_evidence(members, reason="intent")
        drafts.append(AssertionDraft(
            assertion_type="intent",
            concept_key=f"intent_{key}",
            concept_name=label,
            object_label=label,
            scene_label=scene,
            identity_key=_identity("intent", key, label, scene),
            text=_intent_text(label, steps, stage, stage_reason, len(units)),
            maturity="candidate",
            support_level="limited",
            intent_stage=stage,
            support_count=len(units),
            distinct_action_types=_meaningful_types(units),
            units=units,
            alternatives=[
                "可能只是了解信息或浏览，实际计划尚未确认",
                "目标可能与工作/他人安排有关，机主是否主导仍需复核",
            ],
            counter_evidence=counter,
            coverage={
                "observations": len(members),
                "steps": len(steps),
                "latest": max(obs.observed_time for obs in members),
                "stage_reason": stage_reason,
            },
            steps=steps,
            eligible_for_support=eligible,
            needs_verification=eligible,
            review_state="needs_review" if counter else "none",
            review_reason="存在未解决的直接反证" if counter else "",
            grouping_rule="same intent target, event/chain dedupe; steps preserved",
        ))

    return drafts


class UnitShim(SupportUnit):
    """为偏好快速构造事件级支持单元（不改 grouping 的窗口语义）。"""

    def __init__(self, obs: Observation, concept_key: str, window_minutes: int,
                 tz: ZoneInfo) -> None:
        bucket_start = datetime.fromtimestamp(
            int(obs.observed_ts // (window_minutes * 60)) * window_minutes * 60, tz=tz
        ).isoformat(timespec="seconds")
        super().__init__(
            grouping_key=f"choice:{obs.chain_root}:{concept_key}",
            concept_key=concept_key,
            event_ids=[obs.event_id],
            fact_ids=[obs.fact_id],
            frame_ids=list(obs.frame_ids),
            primary=obs,
            first_observed=obs.observed_time,
            last_observed=obs.observed_time,
            bucket_start=bucket_start,
            dedupe_reason="偏好选择事件/接续链去重；同一事件只计一次",
            content_hash=obs.content_hash,
            action_kinds=[obs.action_kind],
            members=[obs],
        )


def _intent_steps(members: list[Observation], final_stage: str) -> list[IntentStepDraft]:
    ordered = sorted(members, key=lambda item: (item.observed_ts, item.event_id, item.fact_id))
    # 去除输入法逐字快照：同一事件内只保留有意义的最后一个/目标导向输入；
    # 短时重复的同一发送只保留一次。步骤上限 8，避免把键盘快照当成多个动作。
    per_event: dict[str, list[Observation]] = {}
    for obs in ordered:
        per_event.setdefault(obs.event_id, []).append(obs)
    selected: list[Observation] = []
    for event_id, items in per_event.items():
        sends = [item for item in items if item.action_kind == "send"]
        inputs = [item for item in items if item.action_kind == "input"]
        others = [item for item in items if item.action_kind not in {"send", "input"}]
        picked = list(sends[:4])
        meaningful = [
            item for item in inputs
            if item.result and len(item.result) >= 2 and "wo'" not in item.result
        ]

        def _priority(item: Observation) -> tuple[int, int]:
            text = item.result or item.object_label
            if any(word in text for word in (
                "打算", "准备", "计划", "组织", "周五", "汇报", "例会",
                "知识图谱", "代言", "到期", "问问",
            )):
                return (0, -len(text))
            if any(word in text for word in ("之前我都是", "一般", "怎么")):
                return (1, -len(text))
            return (2, -len(text))

        # 优先保留目标导向输入，再保留上下文/最长输入。
        meaningful.sort(key=_priority)
        picked.extend(meaningful[:4])
        view_with_quote = [
            item for item in others
            if (item.intent or {}).get("visible_quote")
        ]
        picked.extend(view_with_quote[:1])
        picked.extend(item for item in others if (item.intent or {}).get("entry"))
        seen_text: set[str] = set()
        for item in sorted(picked, key=lambda item: item.observed_ts):
            text = (item.result or item.object_label or "").strip()
            if not text or text in seen_text:
                continue
            seen_text.add(text)
            selected.append(item)
    # 跨事件合并 30 分钟内完全相同的重复动作/同一句话，避免“够吧”出现三次。
    deduped: list[Observation] = []
    seen_actions: dict[tuple[str, str, int], Observation] = {}
    for obs in selected:
        text = (obs.result or obs.object_label or "").strip()
        bucket = int(obs.observed_ts // 1800)
        key = (obs.action_kind, text, bucket)
        if text and key in seen_actions:
            continue
        if text:
            seen_actions[key] = obs
        deduped.append(obs)
    selected = deduped[:8]
    steps: list[IntentStepDraft] = []
    for index, obs in enumerate(selected):
        stage_after = "unknown"
        if obs.abandon:
            stage_after = "abandoned"
        elif obs.self_authored and obs.completion:
            stage_after = "completed"
        elif obs.self_authored or (obs.intent or {}).get("goal_hit"):
            stage_after = "in_progress"
        before = steps[-1].stage_after if steps else "unknown"
        visible_quote = (obs.intent or {}).get("visible_quote") or ""
        steps.append(IntentStepDraft(
            step_no=index + 1,
            action="咨询" if visible_quote else obs.action,
            object_label=visible_quote or obs.result or obs.object_label,
            observed_time=obs.observed_time,
            stage_before=before,
            stage_after=stage_after,
            fact_id=obs.fact_id,
            frame_ids=list(obs.frame_ids),
            basis=taxonomy.primary_intent_text(
                obs.summary, action=obs.action, object_label=obs.object_label,
                result=obs.result, partner=obs.chat_partner,
            ),
        ))
    if steps and final_stage in {"completed", "abandoned"}:
        steps[-1].stage_after = final_stage
    return steps


def finalize_with_verification(draft: AssertionDraft, *,
                               verified: bool, coverage: dict[str, Any] | None = None,
                               direct_proof: bool = False) -> AssertionDraft:
    """核验结果回填：达到门槛且核验通过才升级为有支持。"""
    counter = len(draft.counter_evidence)
    if draft.eligible_for_support and verified and not counter:
        draft.maturity = "supported"
        draft.support_level = _support_level(
            maturity="supported", verified=True,
            distinct_actions=draft.distinct_action_types,
            counter=0, direct_proof=direct_proof,
        )
        draft.text = _final_supported_text(draft)
    else:
        draft.maturity = "candidate"
        draft.support_level = "limited"
        if draft.eligible_for_support and not verified:
            draft.review_reason = (
                draft.review_reason or "达到次数门槛，但关键证据核验未完成，按候选展示"
            )
    if coverage:
        draft.coverage.update(coverage)
    return draft


def _final_supported_text(draft: AssertionDraft) -> str:
    if draft.assertion_type == "interest":
        base = _interest_text(
            draft.concept_name, draft.units, supported=True,
            threshold=0, counter=len(draft.counter_evidence),
        )
        if draft.support_level == "strong":
            base += "另有不同动作类型的独立支持或直接证明。"
        return base
    if draft.assertion_type == "preference":
        dims = draft.coverage.get("dimensions") or []
        return (
            f"在「{draft.concept_name}」相关选择中，本次范围内有 {draft.support_count} 次"
            f"可核实选择/比较，识别到比较维度：{'、'.join(dims) or '未列出'}。"
            "偏好限定在该对象/场景，不外推到全部消费或性格。"
        )
    if draft.assertion_type == "pattern":
        text = _pattern_text(draft.scene_label, draft.units, supported=True,
                             threshold=0)
        if draft.support_level == "strong":
            text += "重复出现在不同动作类型中。"
        return text
    if draft.assertion_type == "intent":
        stage_reason = str(
            draft.coverage.get("stage_reason")
            or {
                "in_progress": "已见目标导向动作，尚未见完成证据",
                "completed": "存在同目标完成/发送证据",
                "abandoned": "用户明确说明放弃",
                "unknown": "阶段无法判断",
            }.get(draft.intent_stage, "阶段无法判断")
        )
        return _intent_text(
            draft.concept_name, draft.steps, draft.intent_stage, stage_reason,
            draft.support_count,
        )
    return draft.text


__all__ = [
    "AssertionDraft",
    "CounterDraft",
    "IntentStepDraft",
    "draft_assertions",
    "finalize_with_verification",
]
