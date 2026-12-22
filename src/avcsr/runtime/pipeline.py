from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avcsr.jsonl import read_jsonl
from avcsr.rank.canonical import Group
from avcsr.rank.scores import zscore_rows
from avcsr.runtime.context import Context
from avcsr.runtime.ego import effective_cpus, finish_ego, start_ego
from avcsr.runtime.verifier import load_groups, run_isolated


@dataclass
class Task:
    queries: list[dict]
    videos: list[dict]

    def __post_init__(self):
        self.query_ids = [str(q["query_id"]) for q in self.queries]
        self.video_ids = [str(v["video_id"]) for v in self.videos]

    def group_of_query(self, groups: list[Group]) -> np.ndarray:
        row_of = {query_id: i for i, query_id in enumerate(self.query_ids)}
        owner = np.zeros(len(self.queries), dtype=np.int64)
        for i, group in enumerate(groups):
            for query_id in group.qids:
                owner[row_of[query_id]] = i
        return owner


def start_watchdog(context: Context) -> None:
    limit = context.settings.abs_s

    def fire():
        context.log(
            f"watchdog: {limit / 3600:.2f} h since container start "
            "-> exit 0 with the last written predictions"
        )
        sys.stdout.flush()
        os._exit(0)

    timer = threading.Timer(max(1.0, limit - context.elapsed()), fire)
    timer.daemon = True
    timer.start()


def _total_memory() -> str:
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        return next(line for line in lines if line.startswith("MemTotal")).split()[1]
    except Exception:
        return "?"


def _log_environment(context: Context, task: Task) -> None:
    s = context.settings
    context.log(
        f"{len(task.queries)} queries, {len(task.videos)} videos, TOP_K={s.top_k}, budget "
        f"{s.budget_s / 3600:.2f}/{s.hard_s / 3600:.2f}/{s.abs_s / 3600:.2f} h since container "
        f"start (already {context.elapsed():.0f}s), cpus {effective_cpus()} of "
        f"{os.cpu_count()}, MemTotal {_total_memory()} kB, stages {sorted(s.stages)}"
    )


def _log_torch(context: Context) -> None:
    import torch

    available = torch.cuda.is_available()
    device = torch.cuda.get_device_name(0) if available else ""
    context.log(
        f"torch {torch.__version__} cuda={available} {device} archs={torch.cuda.get_arch_list()}"
    )


def _fusion_weights(context: Context) -> dict[str, float]:
    weights = {"dense": 1.0, "verifier": 1.0}
    path = Path(context.settings.weights)
    if path.exists():
        weights.update(json.loads(path.read_text()))
    context.log(f"fusion weights {weights}")
    return weights


def _group(context: Context, task: Task) -> list[Group]:
    started = time.time()
    groups = load_groups(task.queries)
    context.timings["canonical"] = time.time() - started
    unparsed = sum(not g.parsed for g in groups)
    context.log(
        f"canonical: {len(groups)} groups ({unparsed} unparsed) for {len(task.queries)} queries"
    )
    return groups


def _start_ego(context: Context, task: Task):
    try:
        return start_ego(context, task.videos)
    except Exception as exc:
        context.log(f"ego stage could not start: {type(exc).__name__}: {exc}")
        return None


def _dense(context: Context, task: Task) -> np.ndarray | None:
    settings = context.settings
    if "dense" not in settings.stages:
        return None
    path = settings.embed_model
    if path.startswith("/") and not Path(path).exists():
        context.log(f"dense model {path} not shipped -> dense stage skipped")
        return None
    from avcsr.runtime.dense import stage_dense

    scores = stage_dense(context, task.queries, task.videos, task.query_ids, task.video_ids)
    context.log(f"dense done in {context.timings['dense']:.0f}s")
    return scores


def _normalised_dense(dense: np.ndarray | None, weights: dict) -> np.ndarray | None:
    if dense is None or not weights.get("dense", 0.0):
        return None
    valid = dense > -1e8
    floor = dense[valid].min() if valid.any() else 0.0
    return zscore_rows(np.where(dense < -1e8, floor, dense))


@dataclass
class Ensemble:
    scores: np.ndarray
    done: np.ndarray


def _run_ensemble(
    context: Context,
    task: Task,
    owner: np.ndarray,
    weights: dict[str, float],
    dense: np.ndarray | None,
) -> Ensemble | None:
    settings = context.settings
    dense_z = _normalised_dense(dense, weights)
    total = None
    used = 0
    last_duration = 0.0
    ensemble = None
    for i, adapter in enumerate(settings.adapters):
        started = time.time()
        if i > 0 and context.elapsed() + last_duration > settings.budget_s:
            context.log(f"budget: skipping adapter {adapter} (projected {last_duration:.0f}s more)")
            break
        result = run_isolated(context, adapter, settings.hard_s - context.elapsed())
        last_duration = time.time() - started
        if result is None:
            break
        logits, done = result
        context.log(
            f"verifier {adapter} done in {last_duration:.0f}s on "
            f"{int(done.sum())}/{len(task.videos)} clips"
        )
        if not done.all() and dense is not None:
            context.log("verifier incomplete -> not used")
            break
        z = zscore_rows(logits[owner])
        total = z if total is None else total + z
        used += 1
        scores = weights["verifier"] * total / used
        if dense_z is not None:
            scores = scores + weights["dense"] * dense_z
        scores[:, ~done] = -1e9
        context.write_scores(scores, task.query_ids, task.video_ids, f"v2 fused, {used} adapter(s)")
        ensemble = Ensemble(scores, done)
    context.timings["adapters_used"] = used
    return ensemble


def _add_ego(
    context: Context,
    task: Task,
    groups: list[Group],
    ensemble: Ensemble,
    handle,
    weight: float,
) -> None:
    try:
        timeout = context.settings.hard_s - context.elapsed()
        signal = finish_ego(context, handle, groups, timeout)
        if signal is None:
            return
        scores = ensemble.scores + weight * signal[task.group_of_query(groups)]
        scores[:, ~ensemble.done] = -1e9
        context.write_scores(scores, task.query_ids, task.video_ids, "v3 + ego head")
    except Exception as exc:
        context.log(f"ego stage failed: {type(exc).__name__}: {exc}; v2 predictions stay")


def _run_stages(context: Context, task: Task) -> None:
    _log_torch(context)
    groups = _group(context, task)
    owner = task.group_of_query(groups)
    weights = _fusion_weights(context)
    ego = _start_ego(context, task)
    dense = _dense(context, task)
    settings = context.settings
    if "verifier" in settings.stages and context.elapsed() < settings.budget_s:
        ensemble = _run_ensemble(context, task, owner, weights, dense)
        if ensemble is not None and ego is not None and weights.get("ego", 0.0):
            _add_ego(context, task, groups, ensemble, ego, weights["ego"])
            ego = None
    if ego is not None:
        ego[0].shutdown(wait=False, cancel_futures=True)


def _save_timings(context: Context) -> None:
    context.timings["total"] = context.elapsed()
    rounded = {k: round(v, 1) for k, v in context.timings.items()}
    context.log("stage timings: " + json.dumps(rounded))
    try:
        path = context.settings.output_dir / "timings.json"
        path.write_text(json.dumps(context.timings, indent=1))
    except Exception:
        pass


def run(context: Context) -> int:
    input_dir = context.settings.input_dir
    task = Task(read_jsonl(input_dir / "queries.jsonl"), read_jsonl(input_dir / "videos.jsonl"))
    start_watchdog(context)
    _log_environment(context, task)
    context.write({}, task.query_ids, set(task.video_ids))
    try:
        _run_stages(context, task)
    except Exception:
        context.log("FATAL in pipeline; predictions file keeps the last valid state")
        traceback.print_exc()
    finally:
        _save_timings(context)
    predictions = context.settings.output_dir / "predictions.jsonl"
    context.log(f"done: predictions for {len(task.query_ids)} queries in {predictions}")
    return 0
