"""多索引管理：截图级 / 事件级的关键词、语义、实体、时间、应用、活动索引。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from episodic_memory.api import EmbeddingClient
from episodic_memory.config import EpisodicConfig
from episodic_memory.storage import Repository
from episodic_memory.util import chunked, cosine_scores, normalize_entity, to_epoch
from retrieval.tokenize import (fts_match_expr, tokenize_document, tokenize_query)

LOGGER = logging.getLogger("episodic.indexing")


@dataclass
class Hit:
    screenshot_id: str
    score: float
    channel: str

    def public(self) -> dict[str, Any]:
        return {"screenshot_id": self.screenshot_id, "score": round(self.score, 6),
                "channel": self.channel}


class IndexManager:
    """SQLite FTS5 + 实体/时间倒排 + 向量矩阵的统一检索入口。"""

    def __init__(self, repo: Repository, config: EpisodicConfig,
                 embedding: EmbeddingClient | None = None) -> None:
        self.repo = repo
        self.config = config
        self.embedding = embedding
        self._matrix = None
        self._ids: list[str] = []
        self._event_matrix = None
        self._event_ids: list[str] = []

    # ------------------------------------------------------------------ 文档
    @staticmethod
    def document_text(shot: dict[str, Any], understanding: dict[str, Any]) -> str:
        entities = " ".join(item.get("name", "") for item in understanding.get("entities") or [])
        topics = " ".join(understanding.get("topics") or [])
        return "\n".join([
            str(shot.get("captured_at") or ""),
            str(understanding.get("app_name") or ""),
            str(understanding.get("activity_type") or ""),
            str(understanding.get("activity_description") or ""),
            topics,
            entities,
            str(understanding.get("content_summary") or ""),
            str(understanding.get("visible_text") or "")[:1200],
        ]).strip()

    @staticmethod
    def event_document(event: dict[str, Any], entities: Sequence[dict[str, Any]],
                       activities: Sequence[str], apps: Sequence[str]) -> str:
        return "\n".join([
            str(event.get("title") or ""),
            str(event.get("summary") or ""),
            " ".join(item.get("name", "") for item in entities),
            " ".join(activities),
            " ".join(apps),
        ]).strip()

    def _fts_text(self, document: str) -> str:
        return " ".join(tokenize_document(document))

    # ------------------------------------------------------------------ 构建
    def rebuild(self, *, include_vectors: bool = True, limit: int = 0,
                progress: Any | None = None) -> dict[str, Any]:
        started = 0
        self.repo.clear_derived_indexes()
        rows = self.repo.conn.execute(
            "SELECT s.*, u.content_summary, u.app_name, u.activity_type,"
            " u.activity_description, u.topics_json, u.entities_json, u.visible_text,"
            " u.visual_description"
            " FROM screenshots s JOIN understandings u ON u.screenshot_id=s.screenshot_id"
            " ORDER BY s.captured_epoch ASC"
        ).fetchall()
        if limit and limit > 0:
            rows = rows[:limit]
        documents: list[tuple[str, str]] = []
        for row in rows:
            shot = dict(row)
            understanding = {
                "app_name": shot.get("app_name") or "",
                "activity_type": shot.get("activity_type") or "",
                "activity_description": shot.get("activity_description") or "",
                "topics": _json_list(shot.get("topics_json")),
                "entities": _json_list(shot.get("entities_json")),
                "content_summary": shot.get("content_summary") or "",
                "visible_text": shot.get("visible_text") or "",
            }
            documents.append((shot["screenshot_id"], self.document_text(shot, understanding)))
        self._write_fts("screenshot_fts", documents)
        vectors = 0
        if include_vectors and self.embedding is not None and self.embedding.available:
            vectors = self._build_vectors(documents, progress=progress)
        event_count = self.rebuild_events(include_vectors=include_vectors)
        self._invalidate_cache()
        stats = {"screenshots": len(documents), "vectors": vectors, "events": event_count}
        LOGGER.info("索引重建完成：%s", stats)
        return stats

    def _write_fts(self, table: str, documents: Sequence[tuple[str, str]]) -> None:
        column = "screenshot_id" if table == "screenshot_fts" else "event_id"
        rows = [(item_id, self._fts_text(text)) for item_id, text in documents]
        with self.repo.transaction() as conn:
            conn.executemany(
                f"INSERT INTO {table}({column}, text) VALUES(?, ?)", rows,
            )

    def _build_vectors(self, documents: Sequence[tuple[str, str]],
                       *, progress: Any | None = None) -> int:
        if not documents:
            return 0
        identity = self.embedding.identity
        model = str(self.config.get("embedding.model") or "")
        written = 0
        total = len(documents)
        for batch in chunked(list(documents), int(self.config.get("embedding.batch_size") or 8)):
            vectors = self.embedding.encode_documents([text for _, text in batch])
            if vectors is None:
                break
            rows = []
            for (shot_id, _), vector in zip(batch, np.asarray(vectors, dtype="float32")):
                rows.append((shot_id, int(vector.shape[0]), vector.tobytes(), model, identity))
            with self.repo.transaction() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO screenshot_vectors(screenshot_id, dim, vector,"
                    " model, identity) VALUES(?, ?, ?, ?, ?)", rows,
                )
            written += len(rows)
            if progress and written % 200 == 0:
                progress(written, total)
        return written

    def rebuild_events(self, *, include_vectors: bool = True) -> int:
        events = [dict(row) for row in self.repo.conn.execute(
            "SELECT * FROM events WHERE status='active'"
        ).fetchall()]
        documents = []
        for event in events:
            entities = self.repo.event_entities(event["event_id"])
            activities = [row[0] for row in self.repo.conn.execute(
                "SELECT activity FROM event_activities WHERE event_id=?", (event["event_id"],)
            )]
            apps = [row[0] for row in self.repo.conn.execute(
                "SELECT app FROM event_apps WHERE event_id=?", (event["event_id"],)
            )]
            documents.append((event["event_id"],
                              self.event_document(event, entities, activities, apps)))
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM event_fts")
        if documents:
            with self.repo.transaction() as conn:
                conn.executemany(
                    "INSERT INTO event_fts(event_id, text) VALUES(?, ?)",
                    [(event_id, self._fts_text(text)) for event_id, text in documents],
                )
        if include_vectors and self.embedding is not None and self.embedding.available and documents:
            model = str(self.config.get("embedding.model") or "")
            identity = self.embedding.identity
            for batch in chunked(documents, int(self.config.get("embedding.batch_size") or 8)):
                vectors = self.embedding.encode_documents([text for _, text in batch])
                if vectors is None:
                    break
                rows = [(event_id, int(vector.shape[0]), vector.tobytes(), model, identity)
                        for (event_id, _), vector in
                        zip(batch, np.asarray(vectors, dtype="float32"))]
                with self.repo.transaction() as conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO event_vectors(event_id, dim, vector, model,"
                        " identity) VALUES(?, ?, ?, ?, ?)", rows,
                    )
        return len(documents)

    def sync(self, *, include_vectors: bool = True) -> dict[str, Any]:
        """补齐缺失的 FTS / 向量行（首次构建或增量接入后调用）。"""
        missing = [row[0] for row in self.repo.conn.execute(
            "SELECT s.screenshot_id FROM screenshots s JOIN understandings u"
            " ON u.screenshot_id=s.screenshot_id WHERE s.screenshot_id NOT IN"
            " (SELECT screenshot_id FROM screenshot_fts)"
        )]
        documents = []
        for screenshot_id in missing:
            shot = self.repo.get_screenshot(screenshot_id)
            understanding = self.repo.get_understanding(screenshot_id)
            if shot and understanding:
                documents.append((screenshot_id, self.document_text(shot, understanding)))
        if documents:
            self._write_fts("screenshot_fts", documents)
        vectors = 0
        if include_vectors and self.embedding is not None and self.embedding.available:
            missing_vectors = [row[0] for row in self.repo.conn.execute(
                "SELECT screenshot_id FROM screenshots WHERE screenshot_id IN"
                " (SELECT screenshot_id FROM understandings) AND screenshot_id NOT IN"
                " (SELECT screenshot_id FROM screenshot_vectors)"
            )]
            vector_docs = []
            for screenshot_id in missing_vectors:
                shot = self.repo.get_screenshot(screenshot_id)
                understanding = self.repo.get_understanding(screenshot_id)
                if shot and understanding:
                    vector_docs.append((screenshot_id, self.document_text(shot, understanding)))
            vectors = self._build_vectors(vector_docs)
        self._invalidate_cache()
        return {"fts_added": len(documents), "vectors_added": vectors}

    # ------------------------------------------------------------------ 向量
    def _invalidate_cache(self) -> None:
        self._matrix = None
        self._ids = []
        self._event_matrix = None
        self._event_ids = []

    def _vector_matrix(self):
        if self._matrix is not None:
            return self._matrix, self._ids
        rows = self.repo.conn.execute(
            "SELECT screenshot_id, dim, vector FROM screenshot_vectors"
        ).fetchall()
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        dim = 0
        for row in rows:
            vector = np.frombuffer(row["vector"], dtype="float32")
            if dim and vector.shape[0] != dim:
                continue
            dim = vector.shape[0]
            ids.append(row["screenshot_id"])
            vectors.append(vector)
        self._matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype="float32")
        self._ids = ids
        return self._matrix, self._ids

    def _event_vector_matrix(self):
        if self._event_matrix is not None:
            return self._event_matrix, self._event_ids
        rows = self.repo.conn.execute(
            "SELECT event_id, dim, vector FROM event_vectors"
        ).fetchall()
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            ids.append(row["event_id"])
            vectors.append(np.frombuffer(row["vector"], dtype="float32"))
        self._event_matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype="float32")
        self._event_ids = ids
        return self._event_matrix, self._event_ids

    # ------------------------------------------------------------------ 过滤
    def _allowed_ids(self, time_range: dict[str, Any] | None) -> set[str] | None:
        if not time_range:
            return None
        start = time_range.get("start")
        end = time_range.get("end")
        if not start and not end:
            return None
        clauses, params = [], []
        if start:
            clauses.append("captured_epoch >= ?")
            params.append(to_epoch(start))
        if end:
            clauses.append("captured_epoch <= ?")
            params.append(to_epoch(end))
        rows = self.repo.conn.execute(
            "SELECT screenshot_id FROM screenshots WHERE " + " AND ".join(clauses), params
        ).fetchall()
        return {row[0] for row in rows}

    # ------------------------------------------------------------------ 检索
    def ssearch_keyword(self, query: str, *, top_k: int = 20,
                        time_range: dict[str, Any] | None = None) -> list[Hit]:
        terms = tokenize_query(query)
        if not terms:
            return []
        expression = fts_match_expr(terms)
        if not expression:
            return []
        allowed = self._allowed_ids(time_range)
        rows = self.repo.conn.execute(
            "SELECT screenshot_id, bm25(screenshot_fts) AS rank FROM screenshot_fts"
            " WHERE screenshot_fts MATCH ? ORDER BY rank LIMIT ?",
            (expression, max(top_k * 5, top_k)),
        ).fetchall()
        hits = []
        for row in rows:
            if allowed is not None and row["screenshot_id"] not in allowed:
                continue
            hits.append(Hit(row["screenshot_id"], -float(row["rank"]), "keyword"))
            if len(hits) >= top_k:
                break
        return hits

    def search_semantic(self, query: str, *, top_k: int = 20,
                        time_range: dict[str, Any] | None = None) -> list[Hit]:
        if self.embedding is None or not self.embedding.available:
            return [Hit(hit.screenshot_id, hit.score, "semantic_lexical")
                    for hit in self.ssearch_keyword(query, top_k=top_k, time_range=time_range)]
        matrix, ids = self._vector_matrix()
        if matrix.shape[0] == 0:
            return []
        vector = self.embedding.encode_query(query)
        if vector is None:
            return []
        scores = cosine_scores(matrix, vector)
        allowed = self._allowed_ids(time_range)
        order = np.argsort(-scores)
        threshold = float(self.config.get("retrieval.semantic_min_score") or 0.25)
        hits: list[Hit] = []
        for index in order:
            score = float(scores[index])
            if score < threshold:
                break
            screenshot_id = ids[int(index)]
            if allowed is not None and screenshot_id not in allowed:
                continue
            hits.append(Hit(screenshot_id, score, "semantic"))
            if len(hits) >= top_k:
                break
        return hits

    def search_entity(self, names: Sequence[str], *, top_k: int = 20,
                      time_range: dict[str, Any] | None = None) -> list[Hit]:
        norms = sorted({normalize_entity(name) for name in names if normalize_entity(name)})
        if not norms:
            return []
        marks = ",".join("?" for _ in norms)
        allowed = self._allowed_ids(time_range)
        rows = self.repo.conn.execute(
            "SELECT screenshot_id, COUNT(DISTINCT norm) AS score FROM screenshot_entities"
            f" WHERE norm IN ({marks}) GROUP BY screenshot_id ORDER BY score DESC LIMIT ?",
            (*norms, max(top_k * 5, top_k)),
        ).fetchall()
        hits = []
        for row in rows:
            if allowed is not None and row["screenshot_id"] not in allowed:
                continue
            hits.append(Hit(row["screenshot_id"], float(row["score"]), "entity"))
            if len(hits) >= top_k:
                break
        return hits

    def search_app(self, apps: Sequence[str], *, top_k: int = 20,
                   time_range: dict[str, Any] | None = None) -> list[Hit]:
        values = sorted({str(app).strip() for app in apps if str(app).strip()})
        if not values:
            return []
        marks = ",".join("?" for _ in values)
        allowed = self._allowed_ids(time_range)
        rows = self.repo.conn.execute(
            f"SELECT screenshot_id FROM screenshot_apps WHERE app IN ({marks})"
            " ORDER BY screenshot_id LIMIT ?", (*values, max(top_k * 20, top_k)),
        ).fetchall()
        hits = []
        for row in rows:
            if allowed is not None and row["screenshot_id"] not in allowed:
                continue
            hits.append(Hit(row["screenshot_id"], 1.0, "app"))
            if len(hits) >= top_k:
                break
        return hits

    def search_activity(self, activities: Sequence[str], *, top_k: int = 20,
                        time_range: dict[str, Any] | None = None) -> list[Hit]:
        values = sorted({str(item).strip() for item in activities if str(item).strip()})
        if not values:
            return []
        marks = ",".join("?" for _ in values)
        allowed = self._allowed_ids(time_range)
        rows = self.repo.conn.execute(
            f"SELECT screenshot_id FROM screenshot_activities WHERE activity IN ({marks})"
            " ORDER BY screenshot_id LIMIT ?", (*values, max(top_k * 20, top_k)),
        ).fetchall()
        hits = []
        for row in rows:
            if allowed is not None and row["screenshot_id"] not in allowed:
                continue
            hits.append(Hit(row["screenshot_id"], 1.0, "activity"))
            if len(hits) >= top_k:
                break
        return hits

    def search_temporal(self, start: str, end: str, *, top_k: int = 200,
                        step: int = 1) -> list[Hit]:
        rows = self.repo.conn.execute(
            "SELECT screenshot_id, captured_epoch FROM screenshots"
            " WHERE captured_epoch BETWEEN ? AND ? ORDER BY captured_epoch",
            (to_epoch(start), to_epoch(end)),
        ).fetchall()
        if not rows:
            return []
        hits = []
        for index, row in enumerate(rows):
            if index % max(1, int(step)) != 0:
                continue
            hits.append(Hit(row["screenshot_id"], 1.0, "temporal"))
            if len(hits) >= top_k:
                break
        return hits

    # ------------------------------------------------------------------ 融合
    def fuse(self, channel_hits: Sequence[Sequence[Hit]], *, k: int | None = None
             ) -> list[dict[str, Any]]:
        smooth = int(k if k is not None else self.config.get("retrieval.rrf_k") or 60)
        scores: dict[str, float] = {}
        channels: dict[str, set[str]] = {}
        for hits in channel_hits:
            ranked = sorted(hits, key=lambda hit: hit.score, reverse=True)
            for rank, hit in enumerate(ranked, 1):
                scores[hit.screenshot_id] = scores.get(hit.screenshot_id, 0.0) + 1.0 / (smooth + rank)
                channels.setdefault(hit.screenshot_id, set()).add(hit.channel)
        return [
            {"screenshot_id": screenshot_id, "score": score,
             "channels": sorted(channels.get(screenshot_id, set()))}
            for screenshot_id, score in sorted(scores.items(), key=lambda item: -item[1])
        ]

    # ------------------------------------------------------------------ 事件检索
    def search_events(self, query: str, *, top_k: int = 10,
                      time_range: dict[str, Any] | None = None,
                      kind: str | None = None) -> list[dict[str, Any]]:
        terms = tokenize_query(query)
        results: dict[str, dict[str, Any]] = {}
        allowed: set[str] | None = None
        if kind:
            allowed = {row[0] for row in self.repo.conn.execute(
                "SELECT event_id FROM events WHERE kind=? AND status='active'", (kind,)
            )}
        if terms:
            expression = fts_match_expr(terms)
            if expression:
                rows = self.repo.conn.execute(
                    "SELECT event_fts.event_id, bm25(event_fts) AS rank"
                    " FROM event_fts JOIN events e ON e.event_id = event_fts.event_id"
                    " WHERE event_fts MATCH ? AND e.status='active'"
                    " ORDER BY rank LIMIT ?",
                    (expression, max(top_k * 5, top_k)),
                ).fetchall()
                for row in rows:
                    if allowed is not None and row["event_id"] not in allowed:
                        continue
                    results[row["event_id"]] = {"event_id": row["event_id"],
                                                "score": -float(row["rank"]),
                                                "channel": "keyword"}
                    if len(results) >= top_k:
                        break
        if self.embedding is not None and self.embedding.available:
            matrix, ids = self._event_vector_matrix()
            vector = self.embedding.encode_query(query)
            if matrix.shape[0] and vector is not None:
                scores = cosine_scores(matrix, vector)
                for index in np.argsort(-scores)[: max(top_k * 5, top_k)]:
                    score = float(scores[int(index)])
                    if score < 0.25:
                        break
                    event_id = ids[int(index)]
                    if allowed is not None and event_id not in allowed:
                        continue
                    results.setdefault(event_id, {"event_id": event_id, "score": score,
                                                  "channel": "semantic"})
                    if len(results) >= top_k:
                        break
        return sorted(results.values(), key=lambda item: -item["score"])[:top_k]

    # ------------------------------------------------------------------ 统计
    def stats(self) -> dict[str, Any]:
        def count(table: str) -> int:
            return int(self.repo.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

        return {
            "screenshots": count("screenshots"),
            "understood": count("understandings"),
            "fts_documents": count("screenshot_fts"),
            "vectors": count("screenshot_vectors"),
            "entities": count("screenshot_entities"),
            "events": count("events"),
            "event_vectors": count("event_vectors"),
            "embedding": self.embedding.state() if self.embedding else {"mode": "none"},
        }


def _json_list(value: Any) -> list[Any]:
    import json

    try:
        parsed = json.loads(value or "[]")
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


__all__ = ["Hit", "IndexManager"]
