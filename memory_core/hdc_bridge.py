"""Bounded, single-target HarmonyOS state and screenshot collection."""
from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from memory_core.device_state import normalize_device_state
from memory_core.live_ingest import LiveInputError, atomic_write

_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:%-]{0,159}")
_FAILURE = re.compile(r"\[fail\]|(?:^|\n)\s*(?:error:|permission denied|failed to |no target)", re.I)
_STATE_PROBES = (
    "hidumper -s PowerManagerService -a '-s'",
    "hidumper -s 3704 -a '-all'",
    "hidumper -s WindowManagerService -a '-a'",
    "hidumper -s AbilityManagerService -a '-l'",
    "hidumper -s 3203",
    "hidumper -s 4005 -a '-call_manager_info'",
)
_INTERRUPTIONS = ("locked", "do_not_disturb", "in_call", "full_screen_video", "gaming")


class HdcError(RuntimeError):
    pass


def _field(text: str, *names: str) -> str:
    pattern = "|".join(re.escape(name) for name in names)
    match = re.search(rf"^\s*(?:{pattern})\s*[:=]\s*([^\r\n]+)", text, flags=re.I | re.M)
    return match[1].strip() if match else ""


def _boolean(value: str) -> bool | None:
    word = value.strip(" ,;{}").casefold()
    if word in {"true", "yes", "1", "on", "locked", "active", "screen_on", "display_on",
                "awake", "ringing", "dialing", "alerting", "offhook", "holding"}:
        return True
    if word in {"false", "no", "0", "off", "unlocked", "inactive", "screen_off", "display_off",
                "asleep", "sleep", "idle", "disconnected", "suspend"}:
        return False
    return None


def parse_state(power: str, lock: str, windows: str, abilities: str, notifications: str, calls: str) -> dict:
    focus = _field(windows, "Focus window")
    foreground = _field(windows, "foregroundWindow", "focusedWindowName")
    if focus.isdecimal():
        for line in windows.splitlines():
            parts = line.split()
            if len(parts) >= 9 and parts[3] == focus and parts[1].isdigit() and parts[2].isdigit():
                foreground = parts[0]
                break
    locked = _boolean(_field(lock, "locked", "isLocked", "isScreenLocked", "screenLockState")
                      or _field(windows, "isScreenLocked", "screenLocked"))
    if locked is None:
        lock_values = set(re.findall(r"^\s*\*\s+screenLocked\s+(true|false)\s+\d+\s*$", lock, re.M))
        if len(lock_values) == 1:
            locked = _boolean(lock_values.pop())
    if foreground and "screenlock" in foreground.casefold():
        locked = True
    explicit_call = _field(calls, "inCall", "isInCall", "HasCall")
    call_state = _field(calls, "callState", "telCallState")
    # Numeric CallState values vary by service. HasCall is a boolean on the OpenHarmony dump.
    call = _boolean(explicit_call or (call_state if not call_state.isdigit() else ""))
    if _boolean(_field(calls, "RingingCallState")) is True:
        call = True
    display = _field(power, "screenOn", "isScreenOn", "displayState", "screenState")
    if not display:
        screen_info = re.search(r"^\s*\*\s+screenState\s+(true|false)\b", lock, re.M)
        current = _field(power, "powerState", "Current State").split()
        display = screen_info[1] if screen_info else current[0] if current else ""
    dnd = _field(notifications, "doNotDisturb", "do_not_disturb", "isDoNotDisturb", "dndEnabled")
    package = _field(windows, "foregroundPackage", "focusedBundleName")
    if not package:
        top = re.search(r"(?:^|\n)\s*(?:topAbility|foregroundAbility)\s*[:=]\s*([\w.]+)", abilities, re.I)
        package = top[1] if top and "." in top[1] else ""
    app = _field(windows, "foregroundApp", "appLabel", "foregroundAppName")
    state = normalize_device_state({
        "screen_on": _boolean(display),
        "locked": locked, "do_not_disturb": _boolean(dnd), "in_call": call,
        "full_screen_video": _boolean(_field(windows, "fullScreenVideo", "isFullScreenVideo")),
        "gaming": _boolean(_field(windows, "gaming", "isGaming", "gameMode")),
        "focused": _boolean(_field(notifications, "focusMode", "isFocusMode")),
        "charging": _boolean(_field(power, "charging", "isCharging")),
        "foreground_window": foreground, "foreground_package": package,
        "foreground_app": app or package or foreground,
    })
    if state.get("screen_on") is False:
        state["locked"] = True
    return state


class HdcBridge:
    def __init__(self, settings, *, run=None, which=None):
        self.settings = settings
        self._run = run or subprocess.run
        self._which = which or shutil.which
        self._pinned = str(settings.get("hdc.device_serial") or "").strip()
        self.enabled = settings.get("hdc.enabled", False) is True
        self.poll_seconds = max(5.0, float(settings.get("hdc.poll_seconds", 30)))
        self.state_path = settings.path("hdc.device_state_path", "data/layered/hdc_device_state.json")
        self.timeout = min(10.0, max(1.0, float(settings.get("hdc.command_timeout_seconds", 3))))
        self._lock = threading.Lock()
        self._target_lock = threading.Lock()
        self._state = {}
        self._status = {"connected": False, "reason": "not_checked"}

    def command(self, *args: str, target: str | None = None, timeout=None) -> str:
        executable = self._which(str(self.settings.get("hdc.executable") or "hdc"))
        if not executable:
            raise HdcError("hdc_unavailable")
        command = [executable]
        if target:
            if not _TARGET.fullmatch(target):
                raise HdcError("invalid_target")
            command.extend(("-t", target))
        try:
            result = self._run([*command, *args], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout or self.timeout,
                               check=False)
        except subprocess.TimeoutExpired as exc:
            raise HdcError("hdc_timeout") from exc
        except OSError as exc:
            raise HdcError("hdc_unavailable") from exc
        output = result.stdout.strip()
        if result.returncode or _FAILURE.search(output + "\n" + result.stderr):
            raise HdcError("hdc_command_failed")
        return output

    def target(self) -> str:
        with self._target_lock:
            return self._select_target()

    def _select_target(self) -> str:
        output = self.command("list", "targets")
        targets = list(dict.fromkeys(line.strip() for line in output.splitlines() if _TARGET.fullmatch(line.strip())))
        if not targets:
            raise HdcError("no_device")
        if self._pinned:
            if self._pinned not in targets:
                raise HdcError("configured_device_offline")
            return self._pinned
        if len(targets) != 1:
            raise HdcError("multiple_devices")
        self._pinned = targets[0]
        return self._pinned

    def status(self) -> dict:
        return {**self._status, "enabled": self.enabled, "poll_seconds": self.poll_seconds,
                "state": dict(self._state),
                "light_touch": self.settings.get("hdc.light_touch", False) is True}

    def _offline(self, reason: str) -> dict:
        self._status = {"connected": False, "reason": reason}
        self._state = {}
        return self.status()

    def probe(self) -> dict:
        if not self._lock.acquire(blocking=False):
            return self.status()
        try:
            self.target()
            self._status = {"connected": True, "reason": "connected"}
            return self.status()
        except HdcError as exc:
            return self._offline(str(exc))
        finally:
            self._lock.release()

    def device_state(self) -> dict:
        return dict(self._state) if self.enabled and self._status["connected"] else {}

    def capture(self, live, *, periodic: bool = False) -> dict:
        if not self._lock.acquire(blocking=False):
            return {**self.status(), "capture": "busy"}
        try:
            if periodic and not self.enabled:
                return self.status()
            target = self.target()
            self._status = {"connected": True, "reason": "connected"}
            outputs = []
            for command in _STATE_PROBES:
                if periodic and not self.enabled:
                    return self.status()
                try:
                    outputs.append(self.command("shell", command, target=target))
                except HdcError as exc:
                    if str(exc) != "hdc_command_failed":
                        raise
                    outputs.append("")
            observed = datetime.now(timezone.utc).isoformat()
            state = parse_state(*outputs)
            state.update(device_id=live.device_id, observed_at=observed)
            self._state = state
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(self.state_path, json.dumps(state, ensure_ascii=False).encode("utf-8"))
            result = {**self.status(), "state_complete": all(key in state for key in _INTERRUPTIONS)}
            if state.get("locked") is not False or state.get("screen_on") is not True:
                return {**result, "capture": "locked_or_unknown"}
            if periodic and not self.enabled:
                return self.status()

            name = f"hdc-{uuid4().hex}.jpeg"
            remote = f"/data/local/tmp/{name}"
            with TemporaryDirectory(prefix=".hdc-", dir=live.incoming) as directory:
                local = Path(directory) / name
                try:
                    observed = datetime.now(timezone.utc).isoformat()
                    self.command("shell", f"snapshot_display -f {shlex.quote(remote)}", target=target, timeout=8)
                    self.command("file", "recv", remote, str(local), target=target, timeout=12)
                    with local.open("rb") as reader:
                        content = reader.read(live.max_bytes + 1)
                    if periodic and not self.enabled:
                        return self.status()
                    frame = live.receive(name, content, captured_at=observed,
                                         device_id=live.device_id, device_state=state)
                    return {**result, "capture": frame["stage"], "frame": frame}
                finally:
                    try:
                        self.command("shell", f"rm -f {shlex.quote(remote)}", target=target)
                    except HdcError:
                        pass
        except HdcError as exc:
            return self._offline(str(exc))
        except (OSError, LiveInputError) as exc:
            return {**self.status(), "capture": "failed", "error": type(exc).__name__}
        finally:
            self._lock.release()
