from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from avcsr.data.queries import load_queries
from avcsr.data.splits import holdout, train_clips
from avcsr.jsonl import write_jsonl
from avcsr.paths import VIDEOS


def main() -> None:
    ap = argparse.ArgumentParser(description="Fold 0 plus extra train clips as a container input.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=int, default=100)
    args = ap.parse_args()
    extra = random.Random(20261013).sample(sorted(train_clips(0)), args.extra)
    clips = sorted(holdout(0)) + sorted(extra)
    (args.out / "videos").mkdir(parents=True, exist_ok=True)
    for clip_id in clips:
        target = args.out / "videos" / f"{clip_id}.mp4"
        if not target.exists():
            os.link(VIDEOS / f"{clip_id}.mp4", target)
    write_jsonl(
        args.out / "videos.jsonl",
        [{"video_id": c, "path": f"videos/{c}.mp4"} for c in clips],
    )
    write_jsonl(
        args.out / "queries.jsonl",
        [{"query_id": it.query_id, "text": it.text} for it in load_queries("val")],
    )
    print(f"{args.out}: {len(clips)} videos, queries written")


if __name__ == "__main__":
    main()
