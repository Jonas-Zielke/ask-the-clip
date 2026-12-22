from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from avcsr.data.queries import load_queries
from avcsr.data.splits import holdout
from avcsr.paths import DATA, OUTPUTS, VIDEOS
from avcsr.perception.egoflow import clip_scores
from avcsr.rank.canonical import group_queries
from avcsr.runtime.context import Context
from avcsr.runtime.ego import ego_job, finish_ego, start_ego


def main() -> None:
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUTS / "egoflow/model_v3.pkl"
    os.environ.update(
        INPUT_DIR=str(DATA),
        OUTPUT_DIR=str(OUTPUTS / "ego_stage_test"),
        AVCSR_EGO_MODEL=str(model_path),
        AVCSR_EGO_WORKERS="4",
    )
    context = Context()
    clip_ids = sorted(holdout(0))[:16]
    videos = [{"video_id": c, "path": f"videos/{c}.mp4"} for c in clip_ids]
    groups = group_queries([(it.query_id, it.text) for it in load_queries("val")[:300]])
    started = time.time()
    signal = finish_ego(context, start_ego(context, videos), groups, 600)
    nonzero = (np.abs(signal).sum(1) > 0).sum()
    print(f"signal {signal.shape}, nonzero rows {nonzero}, {time.time() - started:.0f}s")

    model = pickle.loads(model_path.read_bytes())
    version = model.get("feat_version", 2)
    features = OUTPUTS / "egoflow" / f"feats_v{version}"
    stored = [np.load(features / f"{c}.npz")["F"] for c in clip_ids[:2]]
    fresh = [ego_job(str(VIDEOS / f"{c}.mp4"), version) for c in clip_ids[:2]]
    reference = np.array([clip_scores(model, f)["left_turn"].max() for f in stored])
    recomputed = np.array([clip_scores(model, f)["left_turn"].max() for f in fresh])
    print("left_turn max stored vs recomputed:", reference.round(4), recomputed.round(4))
    print("PASS" if np.allclose(reference, recomputed, atol=1e-4) else "FAIL")


if __name__ == "__main__":
    main()
