from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from avcsr.data.cascade_corpus import load_corpus
from avcsr.paths import SPLITS

FOLDS_PATH = SPLITS / "folds.json"
SEED = 20261006
N_FOLDS = 3
FOLD_SIZE = 500


def _stratum(meta) -> str:
    tier = "0" if meta.n_agents == 0 else "1" if meta.n_agents == 1 else "2+"
    return f"{meta.eventful_reason}|light={int(meta.has_light)}|agents={tier}"


def make_folds(*, seed: int = SEED, n_folds: int = N_FOLDS, fold_size: int = FOLD_SIZE) -> dict:
    corpus = load_corpus()
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for cid, meta in sorted(corpus.items()):
        by_stratum[_stratum(meta)].append(cid)
    rng = random.Random(seed)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    total = len(corpus)
    for _stratum_key, cids in sorted(by_stratum.items()):
        rng.shuffle(cids)
        per_fold = round(len(cids) * fold_size / total)
        for f in range(n_folds):
            folds[f].extend(cids[f * per_fold : (f + 1) * per_fold])
    assigned = {c for f in folds for c in f}
    spare = [c for c in sorted(corpus) if c not in assigned]
    rng.shuffle(spare)
    for f in range(n_folds):
        while len(folds[f]) > fold_size:
            spare.append(folds[f].pop())
        while len(folds[f]) < fold_size and spare:
            folds[f].append(spare.pop())
    return {
        "seed": seed,
        "fold_size": fold_size,
        "n_clips": total,
        "strata": {k: len(v) for k, v in sorted(by_stratum.items())},
        "folds": [sorted(f) for f in folds],
    }


def write_folds(path: Path = FOLDS_PATH, **kw) -> dict:
    if path.exists():
        raise FileExistsError(f"{path} exists: folds are frozen; delete deliberately to regenerate")
    data = make_folds(**kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def load_folds(path: Path = FOLDS_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def holdout(fold: int = 0) -> set[str]:
    return set(load_folds()["folds"][fold])


def train_clips(fold: int = 0) -> set[str]:
    return set(load_corpus()) - holdout(fold)
