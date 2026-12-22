from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from avcsr.data.queries import QueryItem, load_queries, qrels_of
from avcsr.data.splits import holdout
from avcsr.eval.gate import evaluate
from avcsr.perception.egoflow import clip_scores
from avcsr.rank.ego_atoms import ego_requirements, mean_atom_logit
from avcsr.rank.fusion import cv_tune, verifier_scores
from avcsr.rank.scores import logit, rank_matrix, zscore_rows

EPS = 1e-4


def clip_family_logits(model_path: Path, feats: Path, cids: list[str]) -> dict[str, np.ndarray]:
    model = pickle.loads(model_path.read_bytes())
    probabilities = {f: np.zeros(len(cids), np.float32) for f in model["models"]}
    for i, clip_id in enumerate(cids):
        curves = clip_scores(model, np.load(feats / f"{clip_id}.npz")["F"])
        for family, curve in curves.items():
            probabilities[family][i] = float(curve.max())
    return {f: logit(p, EPS) for f, p in probabilities.items()}


def ego_signal(
    requirements: list[list[set[str]]], logits: dict[str, np.ndarray], like: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    signal = np.zeros_like(like)
    has_ego = np.zeros(len(requirements), bool)
    for row, required in enumerate(requirements):
        if required:
            signal[row] = mean_atom_logit(required, logits)
            has_ego[row] = True
    if has_ego.any():
        signal[has_ego] = zscore_rows(signal[has_ego])
    return signal, has_ego


def _tiers(result: dict) -> dict[str, float]:
    slices = result["slices"]
    return {
        "all": result["all"]["average_r_precision"],
        "easy": slices["easy(large R)"]["rprec"],
        "medium": slices["medium"]["rprec"],
        "hard": slices["hard(small R)"]["rprec"],
    }


def _tiers_line(scores: dict[str, float]) -> str:
    return (
        f"All {scores['all']:.4f}  E {scores['easy']:.4f}  "
        f"M {scores['medium']:.4f}  H {scores['hard']:.4f}"
    )


def _per_family_cv(
    args: argparse.Namespace,
    items: list[QueryItem],
    cids: list[str],
    verifier: np.ndarray,
    logits: dict[str, np.ndarray],
    families: set[str],
) -> None:
    corpus = set(cids)
    qids = [it.query_id for it in items]
    all_requirements = [ego_requirements(it.text, families) for it in items]
    signals = {"ver": verifier}
    for family in sorted(families):
        requirements = [[alt for alt in req if family in alt] for req in all_requirements]
        signal, has_ego = ego_signal(requirements, logits, verifier)
        if has_ego.any():
            signals[family] = signal
    qrels = {q: r for q, r in qrels_of(items, corpus).items() if len(r) >= args.min_rel}
    init = {k: (1.0 if k == "ver" else 0.5) for k in signals}
    grid = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
    tuned = cv_tune(signals, qids, cids, qrels, items, init=init, grid=grid)
    print(json.dumps(tuned, indent=1, default=float))
    weights = tuned["weights_all"]
    fused = sum(weights.get(k, 0.0) * s for k, s in signals.items())
    result = evaluate(rank_matrix(fused, qids, cids), items, corpus, min_rel=args.min_rel)
    print(f"per-family in-sample: {_tiers_line(_tiers(result))}")
    if args.json:
        args.json.write_text(json.dumps(tuned, indent=1, default=float))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fuse the ego-motion head into verifier scores.")
    ap.add_argument("--verifier", type=Path, action="append", required=True)
    ap.add_argument("--model", type=Path, default=Path("outputs/egoflow/model.pkl"))
    ap.add_argument("--feats", type=Path, default=Path("outputs/egoflow/feats"))
    ap.add_argument("--families", default="left_turn,right_turn,stop,reverse,u_turn")
    ap.add_argument("--weights", default="0,0.25,0.5,0.75,1,1.5,2,3")
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-rel", type=int, default=3)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--cv", action="store_true", help="per-family weights with family-grouped CV")
    args = ap.parse_args(argv)

    items = load_queries(args.split)
    corpus = holdout(0)
    cids = sorted(corpus)
    qids = [it.query_id for it in items]
    verifier = sum(
        zscore_rows(logit(verifier_scores(path, items, cids, default=EPS), EPS))
        for path in args.verifier
    )
    families = set(args.families.split(","))
    logits = clip_family_logits(args.model, args.feats, cids)
    requirements = [ego_requirements(it.text, families) for it in items]
    ego, has_ego = ego_signal(requirements, logits, verifier)
    print(f"queries with a usable ego atom: {has_ego.sum()} of {len(items)}")

    if args.cv:
        _per_family_cv(args, items, cids, verifier, logits, families)
        return 0

    results = {}
    for weight in [float(x) for x in args.weights.split(",")]:
        run = rank_matrix(verifier + weight * ego, qids, cids)
        results[weight] = _tiers(evaluate(run, items, corpus, min_rel=args.min_rel))
        print(f"w={weight:<5} {_tiers_line(results[weight])}", flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "families": sorted(families),
            "n_ego_queries": int(has_ego.sum()),
            "results": results,
        }
        args.json.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
