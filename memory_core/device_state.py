"""限定截图采集端可携带的前台设备状态。"""
from __future__ import annotations

from typing import Any

FLAGS = ("screen_on", "locked", "do_not_disturb", "in_call", "full_screen_video", "gaming", "focused", "charging")


def normalize_device_state(raw: Any) -> dict:
    if not isinstance(raw, dict):
        return {}
    state = {key: raw[key] for key in FLAGS if type(raw.get(key)) is bool}
    for key, limit in (("foreground_app", 80), ("foreground_package", 120), ("foreground_window", 160)):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            state[key] = value.strip()[:limit]
    return state
