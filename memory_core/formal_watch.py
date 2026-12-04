"""从采集端提交已写完的正式清单，沿用事件引擎的断点和租约。"""
from __future__ import annotations

import hashlib
import sqlite3
from copy import deepcopy
from contextlib import closing

from retrieval.config import RetrievalConfig
from tools.event_engine import EventEngine
from tools.event_ingest import PreflightError, load_manifest


class FormalMicroBatch:
    def __init__(self, config: RetrievalConfig) -> None:
        settings = config.raw
        self.inbox = settings.path("layered.formal_watch.manifest_dir").resolve()
        self.input_root = settings.path("layered.formal_watch.input_root").resolve()
        self.stream = str(settings.get("layered.formal_watch.stream_id") or "")
        self.device = str(settings.get("layered.formal_watch.device_id") or config.default_device_id or "")
        self.frame_limit = max(1, int(settings.get("layered.formal_watch.frames_per_poll", 16)))
        if not self.stream or not self.device:
            raise ValueError("正式微批需要设备和时间流")
        if config.source_run_id or config.is_acceptance_fixture:
            raise ValueError("正式微批需要使用活动正式来源")
        if config.default_device_id and config.default_device_id not in {self.device, self.stream}:
            raise ValueError("正式微批设备和检索来源不一致")
        if settings.get("layered.formal_watch.events_store"):
            settings = deepcopy(settings)
            settings.set("events.store", str(settings.path("layered.formal_watch.events_store")))
            for key, directory in (("evidence_root", "evidence"), ("derived_root", "derived"),
                                   ("export_root", "exports")):
                settings.set("events." + key, str(config.source_db.parent / directory))
        if settings.path("events.store").resolve() != config.source_db.resolve():
            raise ValueError("正式微批要求 events.store 与 retrieval.source_db 指向同一数据库")
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.input_root.mkdir(parents=True, exist_ok=True)
        self.engine = EventEngine(settings)
        self.receipts = settings.path("layered.data_dir", "data/layered") / "formal_batches.sqlite3"
        self.receipts.parent.mkdir(parents=True, exist_ok=True)
        self.invalid_manifest = None
        with closing(sqlite3.connect(self.receipts, timeout=10)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")

    def processed_keys(self, keys: list[str]) -> set[str]:
        store = self.engine.store
        if not store.db_path.is_file():
            return set()
        result = set()
        with closing(store.connect(readonly=True)) as conn:
            for start in range(0, len(keys), 400):
                batch = keys[start:start + 400]
                markers = ",".join("?" for _ in batch)
                rows = conn.execute(
                    "SELECT f.source_key FROM streams s JOIN checkpoints c ON c.run_id=s.active_run_id "
                    "JOIN run_frames r ON r.run_id=c.run_id AND r.seq<=c.observed_seq "
                    "JOIN frames f ON f.frame_id=r.frame_id "
                    f"WHERE s.stream_id=? AND s.device_id=? AND f.source_key IN ({markers})",
                    (self.stream, self.device, *batch),
                )
                result.update(row[0] for row in rows)
        return result

    def step(self) -> int:
        self.invalid_manifest = None
        with closing(sqlite3.connect(self.receipts, timeout=10)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS processed_batches(batch_key TEXT PRIMARY KEY)")
            done = {row[0] for row in conn.execute("SELECT batch_key FROM processed_batches")}
            for path in sorted(self.inbox.glob("*.jsonl")):
                if path.name.startswith(".") or not path.is_file() or path.is_symlink():
                    continue
                payload = path.read_bytes()
                fingerprint = hashlib.sha256(payload).hexdigest()
                key = f"{self.engine.store.db_path}:{self.stream}:{fingerprint}"
                if key in done:
                    continue
                try:
                    batch = load_manifest(self.engine.settings, path, input_root=self.input_root)
                except PreflightError:
                    self.invalid_manifest = path.name
                    conn.execute("INSERT OR IGNORE INTO processed_batches VALUES (?)", (key,))
                    break
                if path.read_bytes() != payload:
                    raise ValueError("正式微批清单写入尚未完成")
                self.engine.ensure_preflight()
                try:
                    self.engine.ingest(batch, stream_id=self.stream, device_id=self.device)
                except PreflightError:
                    self.invalid_manifest = path.name
                conn.execute("INSERT OR IGNORE INTO processed_batches VALUES (?)", (key,))
                break
        active = self.engine.store.active_run(self.stream) if self.engine.store.db_path.is_file() else None
        if active is None:
            return 0
        checkpoint = self.engine.store.checkpoint(active["run_id"])
        total = self.engine.store.query_one(
            "SELECT COUNT(*) n FROM run_frames WHERE run_id=?", (active["run_id"],),
        )["n"]
        if checkpoint["observed_seq"] >= total:
            return 0
        outcome = self.engine.run(self.stream, limit=self.frame_limit)
        return outcome.processed_now
