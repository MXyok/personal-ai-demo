"""Execute explicitly confirmed transfers and keep an audit trail."""
from __future__ import annotations

import json
import re
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from memory_core.hdc_bridge import HdcError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS confirmed_drafts (
    decision_id TEXT PRIMARY KEY, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hdc_execution_audit (
    id INTEGER PRIMARY KEY, decision_id TEXT NOT NULL, format TEXT NOT NULL,
    requested_at REAL NOT NULL, finished_at REAL, status TEXT NOT NULL,
    result TEXT
);
CREATE INDEX IF NOT EXISTS hdc_execution_lookup
    ON hdc_execution_audit(decision_id,format,id);
"""
_KINDS = {"compare", "research", "notes"}


class HdcExecutor:
    def __init__(self, path: Path, bridge):
        self.path = path
        self.bridge = bridge

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.executescript(_SCHEMA)
        return conn

    def remember(self, decision_id: str, draft: dict) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO confirmed_drafts VALUES(?,?)",
                         (decision_id, json.dumps(draft, ensure_ascii=False)))

    def draft(self, decision_id: str) -> dict:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT payload FROM confirmed_drafts WHERE decision_id=?", (decision_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    @staticmethod
    def content(draft: dict, format: str) -> str:
        if not draft.get("evidence"):
            return ""
        if format == "ics" and draft.get("kind") == "calendar":
            return draft.get("calendar_ics") or ""
        if format == "markdown" and draft.get("kind") in _KINDS:
            return "# " + draft["title"] + "\n\n" + (
                draft.get("markdown") or "\n".join("- " + line for line in draft.get("sections", []))
            )
        return ""

    def push(self, decision_id: str, draft: dict, format: str) -> dict:
        content = self.content(draft, format)
        if not re.fullmatch(r"[a-f0-9]{32}", decision_id) or not content:
            raise ValueError("没有可执行的已核实草稿")
        now = time()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute(
                "SELECT status,result,requested_at FROM hdc_execution_audit "
                "WHERE decision_id=? AND format=? ORDER BY id DESC LIMIT 1",
                (decision_id, format),
            ).fetchone()
            if previous and previous[0] == "sent":
                return {**json.loads(previous[1]), "already_sent": True}
            if previous and previous[0] == "running" and now - previous[2] < 90:
                return {"ok": False, "reason": "in_progress"}
            audit_id = conn.execute(
                "INSERT INTO hdc_execution_audit(decision_id,format,requested_at,status) VALUES(?,?,?,'running')",
                (decision_id, format, now),
            ).lastrowid
        try:
            result = self._send(decision_id, content, format)
        except (HdcError, OSError) as exc:
            result = {"ok": False, "reason": str(exc) if isinstance(exc, HdcError) else "local_io_error",
                      "fallback": "web_download"}
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE hdc_execution_audit SET finished_at=?,status=?,result=? WHERE id=?",
                         (time(), "sent" if result["ok"] else "failed", json.dumps(result), audit_id))
        return result

    def _send(self, decision_id: str, content: str, format: str) -> dict:
        target = self.bridge.target()
        suffix = "md" if format == "markdown" else "ics"
        filename = f"personal-ai-{decision_id}.{suffix}"
        with TemporaryDirectory(prefix="personal-ai-send-") as directory:
            source = Path(directory) / filename
            source.write_bytes(content.encode("utf-8"))
            for folder in ("/storage/media/100/local/files/Download", "/data/local/tmp"):
                remote = f"{folder}/{filename}"
                try:
                    output = self.bridge.command("file", "send", str(source), remote, target=target, timeout=12)
                    if "filetransfer finish" not in output.casefold():
                        raise HdcError("hdc_command_failed")
                except HdcError as exc:
                    if str(exc) != "hdc_command_failed" or folder == "/data/local/tmp":
                        raise
                else:
                    break
        opened = False
        if format == "ics":
            uri = shlex.quote(f"file://{remote}")
            try:
                output = self.bridge.command(
                    "shell", f"aa start -A ohos.want.action.viewData -U {uri} -t text/calendar", target=target,
                )
                opened = "success" in output.casefold()
            except HdcError:
                pass
        return {"ok": True, "path": remote, "opened": opened,
                "manual_import": format == "ics" and not opened}
