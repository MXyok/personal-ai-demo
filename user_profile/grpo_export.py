"""Export dated, evidence-backed examples for an external LUPE GRPO run."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from user_profile.lupe_evolver import blocks, evolution_prompt, interactions, transition
from user_profile.predictor_eval import target_metadata


def _splits(events: Iterable[Mapping[str, Any]], chunk_size: int
            ) -> Iterator[tuple[list[dict[str, Any]], dict[str, Any] | None]]:
    if chunk_size < 1:
        raise ValueError("画像分块大小需至少为 1")
    records = interactions(events)
    if not records:
        return
    target_index = 0
    for block in blocks(records, as_of=records[-1]["timestamp"], chunk_size=chunk_size,
                        min_timed=min(3, chunk_size)):
        target_index += len(block)
        # Strict temporal split. Simultaneous interaction is not a future target.
        candidate_index = target_index
        while candidate_index < len(records) and records[candidate_index]["timestamp"] <= block[-1]["timestamp"]:
            candidate_index += 1
        yield block, records[candidate_index] if candidate_index < len(records) else None


def training_examples(events: Iterable[Mapping[str, Any]], *, chunk_size: int = 15
                      ) -> Iterator[dict[str, Any]]:
    previous = []
    for block, target in _splits(events, chunk_size):
        updated, changes = transition(previous, block)
        if target is not None:
            yield {
                "data_source": "personal_ai_lupe", "ability": "profile_evolution",
                "prompt": [{"role": "user", "content": evolution_prompt(previous, block, changes)}],
                "reward_model": {"style": "rule", "ground_truth": {
                    "item": target_metadata(target), "rating": target["rating"],
                }},
                "extra_info": {"chunk_end": block[-1]["timestamp"], "target_time": target["timestamp"]},
            }
        previous = updated


def preview_examples(events: Iterable[Mapping[str, Any]], *, chunk_size: int = 15) -> dict[str, Any]:
    count = 0
    start = end = example = None
    for block, target in _splits(events, chunk_size):
        if target is None:
            continue
        count += 1
        end = target["timestamp"]
        if example is None:
            start = block[0]["timestamp"]
            example = {
                "data_source": "personal_ai_lupe", "ability": "profile_evolution",
                "prompt": [{"role": "user", "content": "〔已隐去的历史画像与过去行为〕"}],
                "reward_model": {"style": "rule", "ground_truth": {
                    "item": {key: "〔已隐去〕" for key in target_metadata(target)}, "rating": "〔1–5〕",
                }},
                "extra_info": {"chunk_end": block[-1]["timestamp"], "target_time": end},
            }
    return {"count": count, "start": start, "end": end, "example": example}


def jsonl_lines(events: Iterable[Mapping[str, Any]], *, chunk_size: int = 15) -> Iterator[str]:
    for example in training_examples(events, chunk_size=chunk_size):
        yield json.dumps(example, ensure_ascii=False) + "\n"


def export_jsonl(events: Iterable[Mapping[str, Any]], destination: str | Path, *,
                 chunk_size: int = 15) -> int:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            for line in jsonl_lines(events, chunk_size=chunk_size):
                stream.write(line)
                count += 1
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count
