from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout
from avcsr.data.video_io import load_frames
from avcsr.jsonl import read_jsonl
from avcsr.paths import VIDEOS
from avcsr.perception.infer_hf import DEFAULT_MODEL, VLM


def _query_texts(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.texts_file:
        rows = read_jsonl(args.texts_file)
        queries = [(r.get("query_id", f"t{i}"), r["text"]) for i, r in enumerate(rows)]
    else:
        items = load_queries(args.split)
        if args.all_paraphrases:
            queries = [(it.query_id, it.text) for it in items]
        else:
            families = group_families(items)
            ordered = sorted(families.items(), key=lambda kv: sorted(kv[0])[0])
            queries = [(members[0].query_id, members[0].text) for _, members in ordered]
    first_by_text: dict[str, str] = {}
    for query_id, text in queries:
        first_by_text.setdefault(text, query_id)
    return [(query_id, text) for text, query_id in first_by_text.items()]


def _clips(args: argparse.Namespace) -> list[str]:
    if args.clips_list:
        lines = args.clips_list.read_text(encoding="utf-8").splitlines()
        return sorted({line.strip() for line in lines if line.strip()})
    clips = sorted(holdout(args.fold))
    random.Random(20261006).shuffle(clips)
    return sorted(clips[: args.n_clips])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score every query text against a set of clips.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--quant", default=None, choices=[None, "nf4"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-clips", type=int, default=100, help="seeded subset of the fold")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--all-paraphrases", action="store_true")
    ap.add_argument("--batched", type=int, default=0, help="queries per pass, 0 = sequential")
    ap.add_argument("--texts-file", type=Path, default=None, help="jsonl of {query_id, text}")
    ap.add_argument("--clips-list", type=Path, default=None, help="one clip_id per line")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    queries = _query_texts(args)
    texts = [text for _, text in queries]
    clips = _clips(args)
    print(
        f"{len(queries)} query texts x {len(clips)} clips = {len(queries) * len(clips)} pairs",
        flush=True,
    )

    vlm = VLM(args.model, adapter=args.adapter, quant=args.quant)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if args.out.exists():
        done = {r["clip_id"] for r in read_jsonl(args.out)}
        print(f"resuming: {len(done)} clips already scored")
    started = time.time()
    with args.out.open("a", encoding="utf-8") as out:
        for i, clip_id in enumerate(clips, 1):
            if clip_id in done:
                continue
            video = VIDEOS / f"{clip_id}.mp4"
            frames, times, _ = load_frames(video, args.fps, (args.width, args.height))
            if args.batched:
                scores = vlm.verify_many_batched(frames, times, texts, chunk=args.batched)
            else:
                scores = vlm.verify_many(frames, times, texts)
            for (query_id, text), p_yes in zip(queries, scores):
                row = {
                    "query_id": query_id,
                    "query": text,
                    "clip_id": clip_id,
                    "p_yes": round(p_yes, 5),
                }
                out.write(json.dumps(row) + "\n")
            out.flush()
            elapsed = time.time() - started
            print(
                f"[{i}/{len(clips)}] {elapsed / max(1, i - len(done)):.1f} s/clip, "
                f"elapsed {elapsed / 60:.1f} min",
                flush=True,
            )
    print(f"done -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
