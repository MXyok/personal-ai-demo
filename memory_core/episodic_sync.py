"""送已确认的正式截图到 v2 索引，复用现有描述和证据图。"""
from __future__ import annotations

from contextlib import closing

from episodic_memory.api import EmbeddingClient
from episodic_memory.config import EpisodicConfig
from episodic_memory.indexing import IndexManager
from episodic_memory.ingestion import STATUS_PENDING, _screenshot_id
from episodic_memory.storage import Repository, connect, init_db
from episodic_memory.understanding import UnderstandingService
from episodic_memory.util import iso_at
from retrieval.source import SourceData, SourceReader, parse_iso


def sync_confirmed(data: SourceData, source: SourceReader, config: EpisodicConfig) -> int:
    if data.snapshot.device_id != config.get("device_id"):
        raise ValueError("正式截图的设备与 v2 情景记忆配置不一致")
    config.db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(config.db_path)) as conn:
        init_db(conn)
        repo = Repository(conn)
        understanding = UnderstandingService(repo, config)
        wanted = {}
        for members in data.event_members.values():
            for frame_id in members:
                frame = data.frames.get(frame_id)
                if not frame:
                    continue
                sha = frame["sha256"]
                if sha in wanted or repo.find_by_sha(sha) is not None:
                    continue
                stored_path = (data.blobs.get(sha) or {}).get("evidence_path")
                image = source.evidence_path(sha, stored_path)
                stamp = parse_iso(frame["capture_utc"])
                if image is not None and stamp is not None and stamp.tzinfo is not None:
                    wanted[sha] = (frame_id, image, stamp.timestamp())
        text = source.frame_texts(data.snapshot.run_id, [row[0] for row in wanted.values()])
        inserted = 0
        with repo.transaction():
            for sha, (frame_id, image, epoch) in wanted.items():
                if repo.find_by_sha(sha) is not None:
                    continue
                shot = {
                    "screenshot_id": _screenshot_id(sha), "sha256": sha, "image_path": str(image),
                    "rel_path": "formal/" + image.name, "captured_at": iso_at(epoch, config.tz),
                    "captured_epoch": epoch, "device_id": data.snapshot.device_id,
                    "source": "formal_events", "status": STATUS_PENDING,
                }
                repo.upsert_screenshot(shot, commit=False)
                caption = text.get(frame_id) or {}
                if caption.get("description"):
                    understanding.import_description(
                        shot, caption["description"], caption.get("ocr", ""), commit=False,
                    )
                inserted += 1
        IndexManager(repo, config, EmbeddingClient({"mode": "disabled"})).sync(include_vectors=False)
        return inserted
