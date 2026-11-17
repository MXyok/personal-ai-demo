"""分析范围：时间、设备与源版本绑定。

画像默认跟随检索页面的时间/设备筛选，最近默认过去 24 小时；不要求跨天。
范围边界与源水位显式保存，切换范围必须重新计数和判断门槛。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from retrieval.config import RetrievalConfig
from retrieval.query import TimeRange, interpret_time
from retrieval.source import SourceSnapshot


def _scope_key(payload: dict[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return "scope-" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:20]


@dataclass
class AnalysisScope:
    start: str | None
    end: str | None
    start_ts: float | None
    end_ts: float | None
    preset: str
    expression: str
    timezone: str
    now: str
    device_ids: list[str] = field(default_factory=list)
    all_devices: bool = False
    scope_key: str = ""
    label: str = ""

    @classmethod
    def from_filters(
        cls,
        filters: dict[str, Any] | None,
        *,
        now: datetime,
        config: RetrievalConfig,
        default_preset: str = "24h",
    ) -> "AnalysisScope":
        explicit = dict(filters or {})
        if not any(explicit.get(key) for key in ("preset", "start", "end", "all_time")):
            explicit["preset"] = default_preset
        if explicit.get("all_time"):
            explicit["preset"] = "all"
        if explicit.get("preset") == "auto":
            explicit["preset"] = default_preset
        time_range: TimeRange = interpret_time("", now=now, config=config, explicit=explicit)
        device_ids = [str(item) for item in (explicit.get("device_ids") or []) if item]
        all_devices = bool(explicit.get("all_devices"))
        if not device_ids and not all_devices and config.default_device_id:
            device_ids = [config.default_device_id]
        # “全部已有记录”不绑定 now：否则每次刷新都会因 end 漂移触发重算。
        # 数据截止由源快照/水位单独显示。
        end_value = None if time_range.preset == "all" else time_range.end
        end_ts_value = None if time_range.preset == "all" else time_range.end_ts
        obj = cls(
            start=time_range.start,
            end=end_value,
            start_ts=time_range.start_ts,
            end_ts=end_ts_value,
            preset=time_range.preset,
            expression=time_range.expression,
            timezone=time_range.timezone,
            now=time_range.now,
            device_ids=device_ids,
            all_devices=all_devices,
        )
        # 相对时间预设使用稳定 scope_key：同一“最近24小时/全部”范围复用
        # 同一组结论，边界变化由 ensure_analysis 核对后重算；自定义范围
        # 必须绑定精确起止，避免把不同历史窗口混在一起。
        key_payload: dict[str, Any] = {
            "timezone": obj.timezone,
            "preset": obj.preset,
            "device_ids": obj.device_ids,
            "all_devices": obj.all_devices,
        }
        if obj.preset == "custom":
            key_payload["start"] = obj.start
            key_payload["end"] = obj.end
        obj.scope_key = _scope_key(key_payload)
        obj.label = obj._make_label()
        return obj

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisScope":
        start_ts = data.get("start_ts")
        end_ts = data.get("end_ts")
        if start_ts is None and data.get("start"):
            try:
                start_ts = datetime.fromisoformat(
                    str(data["start"]).replace("Z", "+00:00")
                ).timestamp()
            except ValueError:
                start_ts = None
        if end_ts is None and data.get("end"):
            try:
                end_ts = datetime.fromisoformat(
                    str(data["end"]).replace("Z", "+00:00")
                ).timestamp()
            except ValueError:
                end_ts = None
        return cls(
            start=data.get("start"), end=data.get("end"),
            start_ts=start_ts, end_ts=end_ts,
            preset=str(data.get("preset") or "custom"),
            expression=str(data.get("expression") or ""),
            timezone=str(data.get("timezone") or "Asia/Shanghai"),
            now=str(data.get("now") or ""),
            device_ids=list(data.get("device_ids") or []),
            all_devices=bool(data.get("all_devices")),
            scope_key=str(data.get("scope_key") or ""),
            label=str(data.get("label") or ""),
        )

    def _make_label(self) -> str:
        if self.preset == "all":
            return "全部已有记录"
        if self.start and self.end:
            return f"{_fmt(self.start)} ~ {_fmt(self.end)}"
        if self.start:
            return f"{_fmt(self.start)} 起"
        if self.end:
            return f"至 {_fmt(self.end)}"
        return self.expression or "当前范围"

    def public(self) -> dict[str, Any]:
        return {
            "scope_key": self.scope_key,
            "start": self.start,
            "end": self.end,
            # 内部任务/版本绑定需要使用时间戳做范围过滤；页面展示只用
            # start/end/label。必须序列化，否则后台任务会丢掉范围边界。
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "preset": self.preset,
            "expression": self.expression,
            "label": self.label,
            "timezone": self.timezone,
            "now": self.now,
            "device_ids": list(self.device_ids),
            "all_devices": self.all_devices,
        }

    def contains(self, observed_iso: str | None) -> bool:
        if not observed_iso:
            return False
        try:
            ts = datetime.fromisoformat(str(observed_iso).replace("Z", "+00:00")).timestamp()
        except ValueError:
            return False
        if self.start_ts is not None and ts < self.start_ts:
            return False
        if self.end_ts is not None and ts >= self.end_ts:
            return False
        return True

    def contains_ts(self, ts: float | None) -> bool:
        if ts is None:
            return False
        if self.start_ts is not None and ts < self.start_ts:
            return False
        if self.end_ts is not None and ts >= self.end_ts:
            return False
        return True

    def source_binding(self, snapshot: SourceSnapshot, *, rules_version: str,
                       prompt_version: str = "") -> dict[str, Any]:
        return {
            "run_id": snapshot.run_id,
            "active_run_id": snapshot.active_run_id,
            "run_status": snapshot.run_status,
            "state_version": snapshot.state_version,
            "observed_seq": snapshot.observed_seq,
            "stable_seq": snapshot.stable_seq,
            "data_start": snapshot.data_start,
            "data_end": snapshot.data_end,
            "snapshot_id": snapshot.snapshot_id,
            "captured_at": snapshot.captured_at,
            "rules_version": rules_version,
            "prompt_version": prompt_version,
        }

    def binding_key(self, snapshot: SourceSnapshot, *, rules_version: str,
                    prompt_version: str = "") -> str:
        payload = {
            "scope": self.scope_key,
            "run_id": snapshot.run_id,
            "state_version": snapshot.state_version,
            "observed_seq": snapshot.observed_seq,
            "stable_seq": snapshot.stable_seq,
            "rules_version": rules_version,
            "prompt_version": prompt_version,
        }
        return "bind-" + hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]


def _fmt(value: str | None) -> str:
    if not value:
        return "—"
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return dt.strftime("%m-%d %H:%M")


__all__ = ["AnalysisScope"]
