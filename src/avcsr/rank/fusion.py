from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from avcsr.data.queries import QueryItem, group_families, load_queries, qrels_of
from avcsr.data.splits import holdout
from avcsr.engine.evaluate import DEFAULT, evaluate
from avcsr.engine.model import Clip, load_corpus_clips
from avcsr.eval.metrics import evaluate_run
from avcsr.jsonl import read_jsonl
from avcsr.parser.ir import Expr
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS
from avcsr.perception.timeline_format import parse_timeline
from avcsr.rank.predictions import write_predictions
from avcsr.rank.scores import EPS, rank_matrix, zscore_rows


def dense_scores(
    videos_npz: Path, queries_npz: Path, qids: list[str], cids: list[str]
) -> np.ndarray:
    videos, queries = np.load(videos_npz), np.load(queries_npz)
    video_row = {str(x): i for i, x in enumerate(videos["ids"])}
    query_row = {str(x): i for i, x in enumerate(queries["ids"])}
    video_emb = videos["emb"][[video_row[c] for c in cids]]
    query_emb = queries["emb"][[query_row[q] for q in qids]]
    return query_emb @ video_emb.T


def _partial_credit_row(expr: Expr, clips: dict, cids: list[str], partial: bool) -> np.ndarray:
    row = np.zeros(len(cids), dtype=np.float32)
    atoms = [Expr.atom(a) for a in expr.atoms()] if partial else []
    for i, clip_id in enumerate(cids):
        clip = clips[clip_id]
        if evaluate(expr, clip, DEFAULT):
            row[i] = 1.0
        elif atoms:
            satisfied = sum(1 for atom in atoms if evaluate(atom, clip, DEFAULT))
            row[i] = 0.8 * satisfied / len(atoms)
    return row


def symbolic_scores(
    items: list[QueryItem], clips: dict, cids: list[str], *, partial: bool = True
) -> np.ndarray:
    scores = np.full((len(items), len(cids)), 0.5, dtype=np.float32)
    cache: dict[str, np.ndarray] = {}
    for row, it in enumerate(items):
        expr = parse_query(it.text).expr
        if expr is None:
            continue
        label = expr.label()
        if label not in cache:
            cache[label] = _partial_credit_row(expr, clips, cids, partial)
        scores[row] = cache[label]
    return scores


def _rows_by_text(items: list[QueryItem]) -> dict[str, set[int]]:
    row_of = {it.query_id: i for i, it in enumerate(items)}
    rows: dict[str, set[int]] = {}
    for queries in group_families(items).values():
        family_rows = [row_of[q.query_id] for q in queries]
        for query in queries:
            rows.setdefault(query.text, set()).update(family_rows)
    return rows


def verifier_scores(
    path: Path, items: list[QueryItem], cids: list[str], *, default: float = 0.0
) -> np.ndarray:
    column_of = {c: i for i, c in enumerate(cids)}
    row_of = {it.query_id: i for i, it in enumerate(items)}
    rows_by_text = _rows_by_text(items)
    scores = np.full((len(items), len(cids)), default, dtype=np.float32)
    filled = 0
    for record in read_jsonl(path):
        column = column_of.get(record["clip_id"])
        if column is None:
            continue
        p_yes = float(record.get("p_yes", record.get("p", default)))
        if record.get("query") in rows_by_text:
            targets = rows_by_text[record["query"]]
        else:
            targets = [row_of[record["query_id"]]] if record.get("query_id") in row_of else []
        for row in targets:
            scores[row, column] = p_yes
            filled += 1
    print(f"verifier: filled {filled} cells of {scores.size}")
    return scores


def clip_prior_correct(probs: np.ndarray, weight: float, *, eps: float = EPS) -> np.ndarray:
    missing = probs < 0
    logits = np.log(np.clip(probs, eps, 1 - eps)) - np.log(np.clip(1 - probs, eps, 1 - eps))
    observed = np.where(missing, np.nan, logits)
    prior = 0.0
    if (~missing).any():
        prior = np.nan_to_num(np.nanmean(observed, axis=0, keepdims=True))
    out = logits - weight * prior
    out[missing] = -1e9
    return out


def fuse(signals: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    weighted = [weights[k] * s for k, s in signals.items() if weights.get(k, 0.0) != 0.0]
    if not weighted:
        return np.zeros_like(next(iter(signals.values())))
    return sum(weighted[1:], weighted[0])


def rprec(
    scores: np.ndarray, qids: list[str], cids: list[str], qrels: dict[str, set[str]]
) -> float:
    run = rank_matrix(scores, qids, cids)
    return evaluate_run({q: run[q] for q in qrels}, qrels)["average_r_precision"]


def tune(
    signals: dict[str, np.ndarray],
    qids,
    cids,
    qrels,
    *,
    init: dict[str, float] | None = None,
    grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
    rounds: int = 3,
) -> tuple[dict[str, float], float]:
    weights = dict(init or {name: 1.0 for name in signals})
    best = rprec(fuse(signals, weights), qids, cids, qrels)
    for _ in range(rounds):
        improved = False
        for name in signals:
            for value in grid:
                candidate = weights | {name: value}
                if all(v == 0.0 for v in candidate.values()):
                    continue
                score = rprec(fuse(signals, candidate), qids, cids, qrels)
                if score > best + 1e-6:
                    best, weights, improved = score, candidate, True
        if not improved:
            break
    return weights, best


def cv_tune(
    signals: dict[str, np.ndarray],
    qids,
    cids,
    qrels,
    items: list[QueryItem],
    *,
    folds: int = 2,
    seed: int = 20261010,
    **tune_args,
) -> dict:
    family_of = {it.query_id: it.family for it in items}
    families = sorted({family_of[q] for q in qrels}, key=lambda f: sorted(f)[0])
    random.Random(seed).shuffle(families)
    fold_of = {f: i % folds for i, f in enumerate(families)}
    held_out_hits, per_fold = [], []
    for fold in range(folds):
        train = {q: r for q, r in qrels.items() if fold_of[family_of[q]] != fold}
        test = {q: r for q, r in qrels.items() if fold_of[family_of[q]] == fold}
        weights, _ = tune(signals, qids, cids, train, **tune_args)
        score = rprec(fuse(signals, weights), qids, cids, test)
        per_fold.append({"weights": weights, "rprec_heldout": round(score, 4), "n": len(test)})
        held_out_hits.append(score * len(test))
    weights, best = tune(signals, qids, cids, qrels, **tune_args)
    return {
        "cv_rprec": round(sum(held_out_hits) / len(qrels), 4),
        "folds": per_fold,
        "weights_all": weights,
        "rprec_all_in_sample": round(best, 4),
    }


def _symbolic_clips(source: str) -> dict[str, Clip]:
    annotated = load_corpus_clips(ANNOTATIONS)
    if source == "gt":
        return annotated
    return {
        r["clip_id"]: parse_timeline(
            r["text"], clip_id=r["clip_id"], duration=annotated[r["clip_id"]].duration
        )
        for r in read_jsonl(Path(source))
    }


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fuse dense, symbolic and verifier scores.")
    ap.add_argument("--split", default="val")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--dense", nargs=2, type=Path, metavar=("VIDEOS_NPZ", "QUERIES_NPZ"))
    ap.add_argument("--symbolic", default=None, help="'gt' or a predicted-timeline jsonl")
    ap.add_argument("--verifier", type=Path, default=None)
    ap.add_argument("--clips-from-verifier", action="store_true")
    ap.add_argument("--weights", default=None, help="json dict of weights")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--cv", action="store_true", help="with --tune: family-grouped CV")
    ap.add_argument("--clip-prior", type=float, default=0.0)
    ap.add_argument("--save-weights", type=Path, default=None)
    ap.add_argument("--min-relevant", type=int, default=1)
    ap.add_argument("--write", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    items = load_queries(args.split)
    qids = [it.query_id for it in items]
    cids = sorted(holdout(args.fold))
    if args.verifier and args.clips_from_verifier:
        scored = {r["clip_id"] for r in read_jsonl(args.verifier)}
        cids = [c for c in cids if c in scored]
        print(f"corpus restricted to the {len(cids)} clips scored by the verifier")
    clips = _symbolic_clips(args.symbolic) if args.symbolic else None
    if clips is not None and (missing := [c for c in cids if c not in clips]):
        print(f"symbolic: {len(missing)} holdout clips without timeline -> restricting corpus")
        cids = [c for c in cids if c in clips]
    qrels = {q: r for q, r in qrels_of(items, set(cids)).items() if len(r) >= args.min_relevant}

    signals: dict[str, np.ndarray] = {}
    if args.dense:
        signals["dense"] = zscore_rows(dense_scores(*args.dense, qids, cids))
    if clips is not None:
        signals["symbolic"] = symbolic_scores(items, clips, cids)
    if args.verifier:
        probs = verifier_scores(args.verifier, items, cids, default=-1.0)
        signals["verifier"] = zscore_rows(clip_prior_correct(probs, args.clip_prior))
    if not signals:
        ap.error("no signals given")
    for name, scores in signals.items():
        print(f"{name:9s} alone: R-Prec {rprec(scores, qids, cids, qrels):.4f}  (n={len(qrels)})")

    weights = json.loads(args.weights) if args.weights else {k: 1.0 for k in signals}
    if args.tune and args.cv:
        cv = cv_tune(signals, qids, cids, qrels, items, init=weights)
        print("cv:", json.dumps(cv))
        weights = cv["weights_all"]
    elif args.tune:
        weights, best = tune(signals, qids, cids, qrels, init=weights)
        print("tuned weights", weights, f"R-Prec {best:.4f}")
    if args.save_weights:
        args.save_weights.parent.mkdir(parents=True, exist_ok=True)
        args.save_weights.write_text(json.dumps(weights), encoding="utf-8")

    run = rank_matrix(fuse(signals, weights), qids, cids)
    result = evaluate_run({q: run[q] for q in qrels}, qrels)
    print(
        json.dumps(
            {
                "weights": weights,
                "r_prec": result["average_r_precision"],
                "map": result["map"],
                "r@10": result["recall_at_k"]["10"],
                "p@10": result["precision_at_k"]["10"],
                "n": len(qrels),
            }
        )
    )
    if args.write:
        write_predictions(run, args.write, query_ids=qids, known_video_ids=set(cids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
