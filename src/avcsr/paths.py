from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("AVCSR_ROOT", Path(__file__).resolve().parents[2]))
DATA = REPO_ROOT / "data"
CASCADE_ROOT = DATA / "cascade"
ANNOTATIONS = CASCADE_ROOT / "data"
RETRIEVAL_TASKS = CASCADE_ROOT / "tasks" / "retrieval"
PAIAV = DATA / "paiav"
VIDEOS = DATA / "videos"
VIDEO_META = DATA / "videos_meta"
SPLITS = DATA / "splits"
OUTPUTS = REPO_ROOT / "outputs"
DEVKIT = REPO_ROOT / "third_party" / "cascade-devkit"
SELF_EVAL_KIT = DEVKIT / "self-evaluation-kit"
