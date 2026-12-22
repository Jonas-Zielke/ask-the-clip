from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from avcsr.data.queries import load_queries
from avcsr.data.splits import holdout
from avcsr.jsonl import write_jsonl
from avcsr.paths import REPO_ROOT, VIDEOS


def main() -> None:
    ap = argparse.ArgumentParser(description="A tiny container input from fold 0.")
    ap.add_argument("--clips", type=int, default=5)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "submission" / "smoke")
    args = ap.parse_args()
    clips = sorted(holdout(args.fold))[: args.clips]
    pool = set(clips)
    items = [it for it in load_queries("val") if it.matches & pool][: args.queries]
    inputs = args.out / "input"
    (inputs / "videos").mkdir(parents=True, exist_ok=True)
    for clip_id in clips:
        target = inputs / "videos" / f"{clip_id}.mp4"
        if not target.exists():
            shutil.copyfile(VIDEOS / f"{clip_id}.mp4", target)
    write_jsonl(
        inputs / "queries.jsonl",
        [{"query_id": it.query_id, "text": it.text} for it in items],
    )
    write_jsonl(
        inputs / "videos.jsonl",
        [{"video_id": c, "path": f"videos/{c}.mp4"} for c in clips],
    )
    write_jsonl(
        args.out / "qrels.jsonl",
        [
            {"query_id": it.query_id, "relevant_video_ids": sorted(it.matches & pool)}
            for it in items
        ],
    )
    print(f"wrote {len(items)} queries, {len(clips)} videos -> {args.out}")


if __name__ == "__main__":
    main()
