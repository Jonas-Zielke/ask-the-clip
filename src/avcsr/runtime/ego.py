from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from avcsr.perception.egoflow import clip_features, clip_scores
from avcsr.rank.canonical import Group
from avcsr.rank.ego_atoms import ego_requirements, mean_atom_logit
from avcsr.rank.scores import logit
from avcsr.runtime.context import Context

MIN_DONE_SHARE = 0.95


def effective_cpus() -> int:
    has_affinity = hasattr(os, "sched_getaffinity")
    cpus = len(os.sched_getaffinity(0)) if has_affinity else os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota:
        cpus = min(cpus, max(1, quota))
    return max(1, cpus)


def _cgroup_cpu_quota() -> int | None:
    with contextlib.suppress(Exception):
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        return None if quota == "max" else int(float(quota) / float(period))
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return quota // period if quota > 0 else None
    except Exception:
        return None


def ego_job(path: str, version: int = 2) -> np.ndarray:
    import cv2

    cv2.setNumThreads(1)
    with contextlib.suppress(Exception):
        os.nice(15)
    return clip_features(Path(path), version)[0]


def _load_model(path: str) -> dict:
    return pickle.loads(Path(path).read_bytes())


def start_ego(context: Context, videos: list[dict]):
    settings = context.settings
    present = Path(settings.ego_model).exists()
    if "ego" not in settings.stages or not present:
        state = "present" if present else "missing"
        context.log(f"ego stage off (model {settings.ego_model} {state})")
        return None
    workers = settings.ego_workers or max(1, min(4, effective_cpus() // 4))
    version = int(_load_model(settings.ego_model).get("feat_version", 2))
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    futures = [pool.submit(ego_job, str(settings.input_dir / v["path"]), version) for v in videos]
    context.log(f"ego stage: {len(futures)} clips submitted to {workers} CPU workers")
    return pool, futures


def _collect(context: Context, model: dict, futures: list, timeout_s: float):
    probabilities = {f: np.zeros(len(futures), dtype=np.float32) for f in model["models"]}
    done = np.zeros(len(futures), dtype=bool)
    deadline = time.time() + max(10.0, timeout_s)
    for i, future in enumerate(futures):
        try:
            features = future.result(timeout=max(0.1, deadline - time.time()))
            curves = clip_scores(model, features)
            for family in probabilities:
                probabilities[family][i] = float(curves[family].max())
            done[i] = True
        except Exception as exc:
            if i < 3 or not done.any():
                context.log(f"ego clip {i} failed: {type(exc).__name__}: {exc}")
    return probabilities, done


def _group_signal(required: list[set[str]], logits: dict, done: np.ndarray) -> np.ndarray:
    row = mean_atom_logit(required, logits)
    row[~done] = row[done].min()
    return (row - row.mean()) / (row.std() + 1e-6)


def finish_ego(context: Context, handle, groups: list[Group], timeout_s: float):
    pool, futures = handle
    started = time.time()
    model = _load_model(context.settings.ego_model)
    families = set(model.get("fuse_families", model["models"]))
    probabilities, done = _collect(context, model, futures, timeout_s)
    pool.shutdown(wait=False, cancel_futures=True)
    context.timings["ego_collect"] = time.time() - started
    total = len(futures)
    if done.mean() < MIN_DONE_SHARE:
        context.log(f"ego stage: only {int(done.sum())}/{total} clips -> not used")
        return None
    logits = {f: logit(p, 1e-4) for f, p in probabilities.items()}
    signal = np.zeros((len(groups), total), dtype=np.float32)
    with_atom = 0
    for i, group in enumerate(groups):
        if required := ego_requirements(group.reps(1)[0], families):
            signal[i] = _group_signal(required, logits, done)
            with_atom += 1
    context.log(
        f"ego stage: {with_atom}/{len(groups)} groups with an ego atom, "
        f"{int(done.sum())}/{total} clips"
    )
    return signal
