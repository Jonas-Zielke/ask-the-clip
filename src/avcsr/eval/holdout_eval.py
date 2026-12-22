from __future__ import annotations

import argparse
import random

from avcsr.data.cascade_corpus import load_corpus
from avcsr.data.queries import QueryItem, load_queries, qrels_of
from avcsr.data.splits import holdout
from avcsr.engine.evaluate import DEFAULT
from avcsr.engine.evaluate import evaluate as evaluate_expr
from avcsr.engine.model import Clip, load_corpus_clips
from avcsr.eval.metrics import evaluate_run
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS, OUTPUTS
from avcsr.rank.predictions import write_predictions


def oracle_perfect(items: list[QueryItem], corpus: set[str]) -> dict[str, list[str]]:
    return {it.query_id: sorted(it.matches & corpus) for it in items}


def oracle_symbolic(
    items: list[QueryItem], corpus: set[str], clips: dict[str, Clip] | None = None
) -> dict[str, list[str]]:
    clips = clips or load_corpus_clips(ANNOTATIONS)
    cache: dict[str, list[str]] = {}
    run: dict[str, list[str]] = {}
    for it in items:
        expr = parse_query(it.text).expr
        if expr is None:
            run[it.query_id] = []
            continue
        label = expr.label()
        if label not in cache:
            scored = []
            for clip_id, clip in clips.items():
                if clip_id in corpus and (matches := evaluate_expr(expr, clip, DEFAULT)):
                    scored.append((-len(matches), clip_id))
            cache[label] = [clip_id for _, clip_id in sorted(scored)]
        run[it.query_id] = cache[label]
    return run


def oracle_random(
    items: list[QueryItem], corpus: set[str], *, seed: int = 0, top_k: int = 100
) -> dict[str, list[str]]:
    rng = random.Random(seed)
    pool = sorted(corpus)
    return {it.query_id: rng.sample(pool, min(top_k, len(pool))) for it in items}


def evaluate(
    run: dict[str, list[str]],
    items: list[QueryItem],
    corpus: set[str] | None,
    *,
    min_relevant: int = 1,
) -> dict:
    qrels = {q: r for q, r in qrels_of(items, corpus).items() if len(r) >= min_relevant}
    if not qrels:
        raise ValueError("no queries left after restriction")
    result = evaluate_run(run, qrels)
    result["min_relevant"] = min_relevant
    return result


def slices(run: dict[str, list[str]], items: list[QueryItem], corpus: set[str] | None) -> str:
    qrels = {q: r for q, r in qrels_of(items, corpus).items() if r}
    by_size: dict[str, dict] = {"R3-5": {}, "R6-20": {}, "R>20": {}}
    by_depth: dict[str, dict] = {"1 atom": {}, "2 atoms": {}, "3+ / not / causal": {}}
    for it in items:
        if it.query_id not in qrels:
            continue
        r = len(qrels[it.query_id])
        size = "R3-5" if r <= 5 else "R6-20" if r <= 20 else "R>20"
        by_size[size][it.query_id] = qrels[it.query_id]
        expr = parse_query(it.text).expr
        depth = list(by_depth)[(expr.complexity() if expr else 3) - 1]
        by_depth[depth][it.query_id] = qrels[it.query_id]
    return " | ".join(
        f"{name}: {evaluate_run(run, q)['average_r_precision']:.3f} (n={len(q)})"
        for group in (by_size, by_depth)
        for name, q in group.items()
        if q
    )


def summarize(result: dict) -> str:
    return (
        f"R-Prec {result['average_r_precision']:.4f}  MAP {result['map']:.4f}  "
        f"R@10 {result['recall_at_k']['10']:.4f}  P@10 {result['precision_at_k']['10']:.4f}  "
        f"queries {result['num_scored_queries']}/{result['num_queries']}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Oracle runs on the full corpus and a holdout fold.")
    ap.add_argument("--split", default="val")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--write", action="store_true", help="write runs under outputs/oracles")
    ap.add_argument("--symbolic", action="store_true", help="also run the annotation oracle")
    args = ap.parse_args(argv)

    items = load_queries(args.split)
    full = set(load_corpus())
    held_out = holdout(args.fold)
    print(
        f"{args.split}: {len(items)} queries; corpus {len(full)}; "
        f"holdout fold {args.fold}: {len(held_out)} clips"
    )
    for name, corpus in (("full", full), ("holdout", held_out)):
        scope = corpus if name == "holdout" else None
        runs = {"perfect": oracle_perfect(items, corpus), "random": oracle_random(items, corpus)}
        if args.symbolic:
            runs["symbolic"] = oracle_symbolic(items, corpus)
        for min_rel in (1, 3):
            for kind, run in runs.items():
                scores = summarize(evaluate(run, items, scope, min_relevant=min_rel))
                print(f"[{name:7s} min_relevant={min_rel}] {kind:8s}: {scores}")
        if args.symbolic:
            print(f"[{name:7s}] symbolic slices: {slices(runs['symbolic'], items, scope)}")
        if args.write:
            for kind, run in runs.items():
                path = OUTPUTS / "oracles" / f"{args.split}.{name}.{kind}.jsonl"
                write_predictions(run, path, top_k=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
