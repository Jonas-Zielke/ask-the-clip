from __future__ import annotations

import argparse
import random
from pathlib import Path

from avcsr.engine.model import load_corpus_clips
from avcsr.jsonl import write_jsonl
from avcsr.paths import ANNOTATIONS
from avcsr.perception.sft_data import SEED, build_verify
from avcsr.synth.contrast import build as build_contrast
from avcsr.synth.contrast import merge


def main() -> None:
    ap = argparse.ArgumentParser(description="Training rows from all families and all clips.")
    ap.add_argument("--out", type=Path, default=Path("outputs/sft_all"))
    args = ap.parse_args()
    rng = random.Random(SEED)
    clips = load_corpus_clips(ANNOTATIONS)
    pool = set(clips)
    rows: list[dict] = []
    for index, split in enumerate(("train", "val")):
        base = build_verify(
            split, pool, clips, per_family_pos=40, per_family_neg=80, hard_frac=0.6, rng=rng
        )
        contrast, _ = build_contrast(split, pool, clips, per_family=40, atom_per_family=8, rng=rng)
        merged = merge(base, contrast, atom_cap=0.15, rng=rng)
        for row in merged:
            row["family"] = int(row.get("family", 0)) + 10000 * index
            row["split"] = split
        print(f"{split}: base {len(base)} contrast {len(contrast)} merged {len(merged)}")
        rows += merged
    rng.shuffle(rows)
    path = args.out / "verify.all.train.jsonl"
    write_jsonl(path, rows)
    print(f"{path}: {len(rows)} rows, {len({r['clip_id'] for r in rows})} clips")


if __name__ == "__main__":
    main()
