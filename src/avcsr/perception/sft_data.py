from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout, train_clips
from avcsr.engine.evaluate import DEFAULT, evaluate
from avcsr.engine.model import load_corpus_clips
from avcsr.jsonl import write_jsonl
from avcsr.parser.ir import Expr
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS, OUTPUTS
from avcsr.perception.timeline_format import format_timeline

SEED = 20261006
_LIGHT = re.compile(r"\b(?:traffic light|light|arrow signal)\b", re.IGNORECASE)


def _atom_sets(expr: Expr, clips: dict) -> list[set[str]]:
    out = []
    for atom in expr.atoms():
        e = Expr.atom(atom)
        out.append({cid for cid, c in clips.items() if evaluate(e, c, DEFAULT)})
    return out


def _hard_negatives(query: str, candidates: list[str], clips: dict) -> set[str]:
    expr = parse_query(query).expr
    if expr is None or expr.op == "atom":
        return set()
    return set().union(*_atom_sets(expr, {c: clips[c] for c in candidates}))


def build_verify(
    split: str,
    clip_pool: set[str],
    clips: dict,
    *,
    per_family_pos: int,
    per_family_neg: int,
    hard_frac: float,
    rng: random.Random,
) -> list[dict]:
    families = group_families(load_queries(split))
    ordered = sorted(families.items(), key=lambda kv: sorted(kv[0])[0])
    rows: list[dict] = []
    for family, (matches, queries) in enumerate(ordered):
        positive_pool = sorted(set(matches) & clip_pool)
        negative_pool = sorted(clip_pool - set(matches))
        if not positive_pool or not negative_pool:
            continue
        texts = [q.text for q in queries]
        hard = _hard_negatives(texts[0], negative_pool, clips)
        positives = rng.sample(positive_pool, min(per_family_pos, len(positive_pool)))
        n_negative = min(per_family_neg, len(negative_pool))
        n_hard = min(int(round(n_negative * hard_frac)), len(hard))
        negatives = rng.sample(sorted(hard), n_hard) + rng.sample(
            [c for c in negative_pool if c not in hard], n_negative - n_hard
        )
        light = any(_LIGHT.search(t) for t in texts)
        for label, chosen in ((1, positives), (0, negatives)):
            for clip_id in chosen:
                rows.append(
                    {
                        "clip_id": clip_id,
                        "query": rng.choice(texts),
                        "label": label,
                        "family": family,
                        "hard": label == 0 and clip_id in hard,
                        "light": light,
                    }
                )
    rng.shuffle(rows)
    return rows


def build_timeline(clip_ids: set[str], clips: dict) -> list[dict]:
    return [{"clip_id": cid, "text": format_timeline(clips[cid])} for cid in sorted(clip_ids)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the fine-tuning data from the frozen folds.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUTPUTS / "sft")
    ap.add_argument("--pos-per-family", type=int, default=40)
    ap.add_argument("--neg-per-family", type=int, default=80)
    ap.add_argument("--hard-frac", type=float, default=0.6)
    args = ap.parse_args(argv)
    rng = random.Random(SEED)
    clips = load_corpus_clips(ANNOTATIONS)
    train, held_out = train_clips(args.fold), holdout(args.fold)

    def dump(name: str, rows: list[dict]) -> None:
        write_jsonl(args.out / name, rows)
        print(f"{name}: {len(rows)} rows")

    def verify(split: str, pool: set[str], n_pos: int, n_neg: int) -> list[dict]:
        return build_verify(
            split,
            pool,
            clips,
            per_family_pos=n_pos,
            per_family_neg=n_neg,
            hard_frac=args.hard_frac,
            rng=rng,
        )

    dump("timeline.train.jsonl", build_timeline(train, clips))
    dump("timeline.holdout.jsonl", build_timeline(held_out, clips))
    rows = verify("train", train, args.pos_per_family, args.neg_per_family)
    dump("verify.train.jsonl", rows)
    dump("verify.holdout.jsonl", verify("val", held_out, 10, 20))
    positives = sum(r["label"] for r in rows)
    hard = sum(1 for r in rows if r["hard"])
    print(
        f"verify.train: positives {positives} ({positives / len(rows):.1%}), "
        f"hard negatives {hard} ({hard / max(1, len(rows) - positives):.1%} of negatives), "
        f"clips used {len({r['clip_id'] for r in rows})}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
