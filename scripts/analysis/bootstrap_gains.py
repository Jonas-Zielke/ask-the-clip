from __future__ import annotations

from pathlib import Path

import numpy as np

from avcsr.data.queries import group_families, load_queries, qrels_of
from avcsr.data.splits import holdout
from avcsr.eval.gate import load_run
from avcsr.rank.ego_atoms import ego_requirements
from avcsr.rank.egofuse import EPS, clip_family_logits, ego_signal
from avcsr.rank.fusion import verifier_scores
from avcsr.rank.scores import logit, rank_matrix, zscore_rows

FAMILIES = {"left_turn", "right_turn", "lane_change_left", "lane_change_right", "nudge"}
MEMBERS = {
    "r1": "r1b.canon_r2.fold0.500.jsonl",
    "v2": "v2_bd_s500.canon_r2.fold0.500.jsonl",
    "d4": "d4v2.canon_r2.fold0.500.jsonl",
}
COMPARISONS = (
    ("S2probe", "S3probe"),
    ("r1+v2", "r1+v2+d4"),
    ("r1+v2+d4", "r1+v2+d4+ego1.0"),
    ("r1+v2", "r1+v2+ego1.0"),
    ("r1+v2", "r1+v2+d4+ego1.0"),
)


def main() -> None:
    items = load_queries("val")
    corpus = holdout(0)
    clip_ids = sorted(corpus)
    query_ids = [it.query_id for it in items]
    qrels = {q: r for q, r in qrels_of(items, corpus).items() if len(r) >= 3}
    scored = sorted(qrels)

    def per_query(run: dict[str, list[str]]) -> np.ndarray:
        return np.array(
            [
                sum(c in qrels[q] for c in run.get(q, [])[: len(qrels[q])]) / len(qrels[q])
                for q in scored
            ]
        )

    def ranked(scores: np.ndarray) -> np.ndarray:
        return per_query(rank_matrix(scores, query_ids, clip_ids))

    z = {
        name: zscore_rows(
            logit(verifier_scores(Path("outputs/verify") / file, items, clip_ids, default=EPS), EPS)
        )
        for name, file in MEMBERS.items()
    }
    logits = clip_family_logits(
        Path("outputs/egoflow/model_v3.pkl"), Path("outputs/egoflow/feats_v3"), clip_ids
    )
    requirements = [ego_requirements(it.text, FAMILIES) for it in items]
    ego, has_ego = ego_signal(requirements, logits, z["r1"])

    pair = z["r1"] + z["v2"]
    trio = pair + z["d4"]
    runs = {
        "S2probe": per_query(load_run(Path("outputs/probe600/pred.fold0only.jsonl"))),
        "S3probe": per_query(load_run(Path("outputs/probe_s3/pred.fold0.jsonl"))),
        **{name: ranked(scores) for name, scores in z.items()},
        "r1+v2": ranked(pair),
        "r1+v2+d4": ranked(trio),
        **{f"r1+v2+d4+ego{w}": ranked(trio + w * ego) for w in (0.5, 1.0, 1.5)},
        "r1+v2+ego1.0": ranked(pair + ego * (2 / 3)),
    }

    family_of = {
        q.query_id: i for i, queries in enumerate(group_families(items).values()) for q in queries
    }
    families = np.array([family_of[q] for q in scored])
    unique = np.unique(families)
    members = {u: np.where(families == u)[0] for u in unique}
    rng = np.random.default_rng(0)
    samples = [
        np.concatenate([members[u] for u in rng.choice(unique, len(unique))]) for _ in range(2000)
    ]
    ego_query = np.array([has_ego[query_ids.index(q)] for q in scored])

    print(f"queries {len(scored)}, families {len(unique)}, with ego atom {ego_query.sum()}")
    for name, values in runs.items():
        print(f"{name:22s} {values.mean():.4f}")
    for base, other in COMPARISONS:
        delta = runs[other] - runs[base]
        boot = np.array([delta[s].mean() for s in samples])
        low, high = np.percentile(boot, [2.5, 97.5])
        print(
            f"{other:22s} - {base:12s} {delta.mean():+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  "
            f"P(>0) {np.mean(boot > 0):.2f}  ego-queries {delta[ego_query].mean():+.4f} "
            f"other {delta[~ego_query].mean():+.4f}"
        )


if __name__ == "__main__":
    main()
