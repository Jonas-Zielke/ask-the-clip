from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

DEFAULT_TOP_K = int(os.environ.get("TOP_K", "100"))


def clean_ranking(
    video_ids: Sequence[str], known: set[str] | None, *, top_k: int | None = DEFAULT_TOP_K
) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for video_id in map(str, video_ids):
        if video_id in seen or (known is not None and video_id not in known):
            continue
        seen.add(video_id)
        out.append(video_id)
        if top_k is not None and len(out) >= top_k:
            break
    return out


def write_predictions(
    run: Mapping[str, Sequence[str]],
    path: Path,
    *,
    query_ids: Iterable[str] | None = None,
    known_video_ids: set[str] | None = None,
    top_k: int | None = DEFAULT_TOP_K,
) -> int:
    ids = list(query_ids) if query_ids is not None else list(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for query_id in ids:
            videos = clean_ranking(run.get(query_id, []), known_video_ids, top_k=top_k)
            f.write(json.dumps({"query_id": str(query_id), "video_ids": videos}) + "\n")
    os.replace(tmp, path)
    return len(ids)
