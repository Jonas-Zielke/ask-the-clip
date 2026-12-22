from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout, train_clips
from avcsr.jsonl import read_jsonl, write_jsonl


def _family_scores(matrix: Path, family_of_text: dict[str, int], pool: set[str]) -> dict:
    scores: dict[int, dict[str, float]] = collections.defaultdict(dict)
    for record in read_jsonl(matrix):
        family = family_of_text.get(record.get("query", ""))
        if family is not None and record["clip_id"] in pool:
            scores[family][record["clip_id"]] = float(record["p_yes"])
    return scores


def mine(
    matrix: Path,
    *,
    split: str = "train",
    fold: int,
    depth: float,
    max_neg: int,
    max_pos: int,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    grouped = group_families(load_queries(split))
    families = sorted(grouped.items(), key=lambda kv: sorted(kv[0])[0])
    pool = train_clips(fold) if split == "train" else holdout(fold)
    texts_of = [[q.text for q in queries] for _, queries in families]
    family_of_text = {text: i for i, texts in enumerate(texts_of) for text in texts}
    scores = _family_scores(matrix, family_of_text, pool)

    rows: list[dict] = []
    stats: collections.Counter = collections.Counter()

    def add(clip_id: str, family: int, label: int, source: str) -> None:
        rows.append(
            {
                "clip_id": clip_id,
                "query": rng.choice(texts_of[family]),
                "label": label,
                "family": family,
                "hard": label == 0,
                "source": source,
            }
        )

    for family, (matches, _) in enumerate(families):
        clip_scores = scores.get(family)
        if not clip_scores:
            continue
        positives = set(matches) & set(clip_scores)
        if not positives:
            continue
        relevant = len(positives)
        ranked = sorted(clip_scores, key=lambda c: -clip_scores[c])
        top = ranked[: max(relevant, int(round(depth * relevant)))]
        false_positives = [c for c in top if c not in positives][:max_neg]
        missed = [c for c in ranked[relevant:] if c in positives][:max_pos]
        stats["families"] += 1
        stats["rprec_hits"] += sum(1 for c in ranked[:relevant] if c in positives)
        stats["R"] += relevant
        for clip_id in false_positives:
            add(clip_id, family, 0, "mined-fp")
        for clip_id in missed:
            add(clip_id, family, 1, "mined-fn")
        stats["neg"] += len(false_positives)
        stats["pos"] += len(missed)
    stats["train_rprec"] = round(stats["rprec_hits"] / max(1, stats["R"]), 4)
    rng.shuffle(rows)
    return rows, dict(stats)


def _mix(
    base: list[dict], mined: list[dict], ratio: float, rng: random.Random
) -> tuple[list[dict], int]:
    rng.shuffle(base)
    base = base[: int(ratio * len(mined))]
    seen = {(r["clip_id"], r["query"]) for r in base}
    merged = base + [r for r in mined if (r["clip_id"], r["query"]) not in seen]
    rng.shuffle(merged)
    return merged, len(merged) - len(base)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mine hard negatives from a verifier's own mistakes.")
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--split", default="train")
    ap.add_argument("--depth", type=float, default=2.0, help="search the top depth x R")
    ap.add_argument("--max-neg", type=int, default=30)
    ap.add_argument("--max-pos", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merge-with", type=Path, default=None, help="base training file")
    ap.add_argument("--merged-out", type=Path, default=None)
    ap.add_argument("--base-ratio", type=float, default=1.0, help="base rows per mined row")
    ap.add_argument("--seed", type=int, default=20261022)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    rows, stats = mine(
        args.matrix,
        split=args.split,
        fold=args.fold,
        depth=args.depth,
        max_neg=args.max_neg,
        max_pos=args.max_pos,
        rng=rng,
    )
    write_jsonl(args.out, rows)
    print(json.dumps(stats))
    if args.merge_with and args.merged_out:
        merged, added = _mix(read_jsonl(args.merge_with), rows, args.base_ratio, rng)
        write_jsonl(args.merged_out, merged)
        print(f"{args.merged_out}: {len(merged)} rows ({added} mined added)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
