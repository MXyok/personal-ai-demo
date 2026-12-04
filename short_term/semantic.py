"""Cached similarity using the same local encoder as retrieval."""
import hashlib
import logging
import sqlite3
from contextlib import closing
from functools import lru_cache
from threading import RLock

import numpy as np

LOGGER = logging.getLogger(__name__)


class SemanticSimilarity:
    def __init__(self, encoder, path):
        self.encoder = encoder
        self.path = path
        self.lock = RLock()
        self.failed = False
        self.vector = lru_cache(maxsize=4096)(self._vector)

    def _vector(self, text):
        key = hashlib.sha256((self.encoder.identity_id() + "\0" + text).encode()).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
            row = conn.execute("SELECT value FROM vectors WHERE key=?", (key,)).fetchone()
            if row:
                return np.frombuffer(row[0], dtype=np.float32)
            vector = np.asarray(self.encoder.encode_documents([text])[0], dtype=np.float32)
            conn.execute("INSERT OR IGNORE INTO vectors VALUES(?,?)", (key, vector.tobytes()))
            return vector

    def __call__(self, left, right):
        if not left or not right or self.failed:
            return 0.0
        try:
            with self.lock:
                a, b = self.vector(left[:600]), self.vector(right[:600])
                norm = float(np.linalg.norm(a) * np.linalg.norm(b))
                return max(0.0, min(1.0, float(np.dot(a, b)) / norm)) if norm else 0.0
        except Exception as exc:
            self.failed = True
            LOGGER.info("记忆语义匹配降级 (%s)", type(exc).__name__)
            return 0.0
