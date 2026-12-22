from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from avcsr.data.queries import QueryItem, load_queries, qrels_of
from avcsr.data.splits import holdout
from avcsr.eval.metrics import evaluate_run
from avcsr.jsonl import read_jsonl
from avcsr.parser.rules import parse_query
from avcsr.rank.scores import rank_matrix

SUBMISSION1_SCORES = {"easy": 0.263, "medium": 0.194, "hard": 0.057, "all": 0.170}
TERCILES = ("easy(large R)", "medium", "hard(small R)")
BANDS = ("R3-5", "R6-20", "R>20")
DEPTHS = ("1 atom", "2 atoms", "3+/not/causal")


def load_run(path: Path) -> dict[str, list[str]]:
    return {r["query_id"]: r["video_ids"] for r in read_jsonl(path)}


def clips_in_verifier(path: Path) -> list[str]:
    return sorted({r["clip_id"] for r in read_jsonl(path)})


def run_from_verifier(
    path: Path, items: list[QueryItem], clip_ids: list[str], *, clip_prior: float = 0.0
) -> dict[str, list[str]]:
    from avcsr.rank.fusion import clip_prior_correct, verifier_scores

    scores = verifier_scores(path, items, clip_ids, default=-1.0)
    if clip_prior:
        scores = clip_prior_correct(scores, clip_prior)
    return rank_matrix(scores, [it.query_id for it in items], clip_ids)


def query_features(items: list[QueryItem]) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    for it in items:
        if it.text in cache:
            continue
        expr = parse_query(it.text).expr
        if expr is None:
            cache[it.text] = {"depth": 3, "light": False, "causal_or_not": True}
        else:
            cache[it.text] = {
                "depth": expr.complexity(),
                "light": any(a.pred == "light" or a.entity.kind == "light" for a in expr.atoms()),
                "causal_or_not": expr.is_causal_or_negated(),
            }
    return {it.query_id: cache[it.text] for it in items}


def _rprec(run: dict[str, list[str]], qrels: dict[str, set[str]]) -> float:
    if not qrels:
        return float("nan")
    return evaluate_run({q: run.get(q, []) for q in qrels}, qrels)["average_r_precision"]


def _slices(qrels: dict[str, set[str]], features: dict[str, dict]) -> tuple[dict, tuple]:
    sizes = sorted(len(r) for r in qrels.values())
    low, high = sizes[len(sizes) // 3], sizes[(2 * len(sizes)) // 3]
    groups: dict[str, dict] = {
        name: {}
        for name in (
            "hard(small R)",
            "medium",
            "easy(large R)",
            *BANDS,
            *DEPTHS,
            "has-light",
            "no-light",
            "has-because/not",
        )
    }
    for query_id, relevant in qrels.items():
        r, feature = len(relevant), features[query_id]
        names = [
            "hard(small R)" if r <= low else "medium" if r <= high else "easy(large R)",
            "R3-5" if r <= 5 else "R6-20" if r <= 20 else "R>20",
            DEPTHS[feature["depth"] - 1],
            "has-light" if feature["light"] else "no-light",
        ]
        if feature["causal_or_not"]:
            names.append("has-because/not")
        for name in names:
            groups[name][query_id] = relevant
    return groups, (low, high)


def evaluate(
    run: dict[str, list[str]], items: list[QueryItem], corpus: set[str], *, min_rel: int = 3
) -> dict:
    qrels = {q: r for q, r in qrels_of(items, corpus).items() if len(r) >= min_rel}
    features = query_features([it for it in items if it.query_id in qrels])
    overall = evaluate_run({q: run.get(q, []) for q in qrels}, qrels)
    groups, bounds = _slices(qrels, features)
    slices = {name: {"rprec": _rprec(run, q), "n": len(q)} for name, q in groups.items()}
    reference = np.array([SUBMISSION1_SCORES[k] for k in ("easy", "medium", "hard")])
    reference /= SUBMISSION1_SCORES["all"]
    total = overall["average_r_precision"] or 1e-9
    profiles = {
        name: np.array([slices[key]["rprec"] for key in keys]) / total
        for name, keys in (("R-terciles", TERCILES), ("IR-depth", DEPTHS))
    }
    return {
        "all": overall,
        "n_scored": len(qrels),
        "tercile_bounds": bounds,
        "slices": slices,
        "profile_l1_vs_leaderboard": {
            name: float(np.abs(v - reference).sum()) for name, v in profiles.items()
        },
    }


def corpus_decay(
    run: dict[str, list[str]],
    items: list[QueryItem],
    corpus: set[str],
    *,
    min_rel: int,
    sizes=(100, 250, 500),
    seed: int = 20261006,
) -> dict[int, float]:
    out = {}
    pool = sorted(corpus)
    for size in sizes:
        if size > len(pool):
            continue
        subset = set(random.Random(seed + size).sample(pool, size))
        qrels = {q: r & subset for q, r in qrels_of(items, corpus).items()}
        qrels = {q: r for q, r in qrels.items() if len(r) >= min_rel}
        restricted = {q: [c for c in run.get(q, []) if c in subset] for q in qrels}
        out[size] = _rprec(restricted, qrels)
    return out


def _fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.3f}"


def report(name: str, result: dict, decay: dict[int, float] | None) -> str:
    overall, slices = result["all"], result["slices"]
    low, high = result["tercile_bounds"]

    def line(label: str, keys) -> str:
        parts = (f"{k} {_fmt(slices[k]['rprec'])} (n={slices[k]['n']})" for k in keys)
        return label + " | ".join(parts)

    profile = ", ".join(f"{k} {v:.2f}" for k, v in result["profile_l1_vs_leaderboard"].items())
    lines = [
        f"## gate: {name}",
        f"All R-Prec **{overall['average_r_precision']:.4f}**  MAP {overall['map']:.4f}  "
        f"R@10 {overall['recall_at_k']['10']:.4f}  P@10 {overall['precision_at_k']['10']:.4f}  "
        f"queries {result['n_scored']} (min_rel), tercile bounds R<={low} / R<={high}",
        line("R-terciles: ", TERCILES),
        line("R bands:    ", BANDS),
        line("IR depth:   ", DEPTHS),
        line("light:      ", ("has-light", "no-light", "has-because/not")),
        f"tier-profile L1 distance to leaderboard shape (lower = better match): {profile}",
    ]
    if decay:
        lines.append(
            "corpus decay: " + " | ".join(f"{k} clips {_fmt(v)}" for k, v in decay.items())
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a run on a holdout fold with tier proxies.")
    ap.add_argument("--pred", type=Path, help="predictions.jsonl")
    ap.add_argument("--restrict-run", action="store_true", help="drop --pred clips off the fold")
    ap.add_argument("--verifier", type=Path, help="verify_matrix jsonl, ranked by p_yes")
    ap.add_argument("--clips-from-verifier", action="store_true")
    ap.add_argument(
        "--clip-prior", type=float, default=0.0, help="weight of the per-clip mean logit to remove"
    )
    ap.add_argument("--symbolic", action="store_true", help="annotations + rule parser oracle")
    ap.add_argument("--split", default="val")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--min-rel", type=int, default=3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--decay", action="store_true", help="corpus-decay curve 100/250/500")
    ap.add_argument("--json", type=Path, default=None, help="write the full result as json")
    args = ap.parse_args(argv)

    items = load_queries(args.split)
    corpus = holdout(args.fold)
    if args.verifier and args.clips_from_verifier:
        corpus = set(clips_in_verifier(args.verifier)) & corpus
    if args.pred:
        run, name = load_run(args.pred), args.pred.name
        if args.restrict_run:
            run = {q: [c for c in ranking if c in corpus] for q, ranking in run.items()}
    elif args.verifier:
        run = run_from_verifier(args.verifier, items, sorted(corpus), clip_prior=args.clip_prior)
        name = args.verifier.name
    elif args.symbolic:
        from avcsr.eval.holdout_eval import oracle_symbolic

        run, name = oracle_symbolic(items, corpus), "symbolic oracle"
    else:
        ap.error("one of --pred / --verifier / --symbolic is required")
    name = args.name or name
    result = evaluate(run, items, corpus, min_rel=args.min_rel)
    decay = corpus_decay(run, items, corpus, min_rel=args.min_rel) if args.decay else None
    print(report(name, result, decay))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"name": name, "eval": result, "decay": decay}
        args.json.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
