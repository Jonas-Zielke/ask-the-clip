from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from avcsr.paths import ANNOTATIONS


@dataclass(frozen=True)
class ClipMeta:
    clip_id: str
    annotation_file: Path
    eventful_reason: str
    n_agents: int
    has_light: bool
    duration_s: float


def annotation_files(root: Path = ANNOTATIONS) -> list[Path]:
    return sorted(root.glob("batch_*/*.json"))


@cache
def load_corpus(root: Path = ANNOTATIONS) -> dict[str, ClipMeta]:
    out: dict[str, ClipMeta] = {}
    for p in annotation_files(root):
        payload = json.loads(p.read_text(encoding="utf-8"))
        ann = payload["annotation"]
        cid = str(payload["video"]["clip_id"])
        out[cid] = ClipMeta(
            clip_id=cid,
            annotation_file=p,
            eventful_reason=str(ann.get("eventful_reason") or "none"),
            n_agents=len(ann.get("agents") or []),
            has_light=bool(ann.get("traffic_lights")),
            duration_s=float(payload["video"].get("duration_s") or 0.0),
        )
    return out
