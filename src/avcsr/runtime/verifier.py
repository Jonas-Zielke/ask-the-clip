from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from avcsr.jsonl import read_jsonl
from avcsr.perception.infer_hf import VLM
from avcsr.rank.canonical import Group, group_queries
from avcsr.rank.scores import logit
from avcsr.runtime.context import Context
from avcsr.runtime.videos import prefetch


def _sampling(context: Context, adapter_dir: Path) -> tuple[float, tuple[int, int]]:
    fps, size = context.settings.vlm_fps, context.settings.vlm_size
    override = adapter_dir / "video.json"
    if override.exists():
        config = json.loads(override.read_text())
        fps = float(config.get("fps", fps))
        size = (int(config.get("width", size[0])), int(config.get("height", size[1])))
    return fps, size


class Questions:
    def __init__(self, groups: list[Group], reps: int):
        pairs = [(text, i) for i, group in enumerate(groups) for text in group.reps(reps)]
        self.groups = groups
        self.texts = [text for text, _ in pairs]
        self.owner = np.array([owner for _, owner in pairs])

    def keep_one_per_group(self) -> None:
        keep = [
            k
            for k, (text, owner) in enumerate(zip(self.texts, self.owner))
            if text == self.groups[owner].reps(1)[0]
        ]
        self.texts = [self.texts[k] for k in keep]
        self.owner = self.owner[keep]


def _over_budget(
    context: Context, questions: Questions, seconds_per_clip: float, remaining: int
) -> bool:
    projected = context.elapsed() + seconds_per_clip * remaining
    context.log(
        f"verifier pilot: {seconds_per_clip:.2f} s/clip for {len(questions.texts)} texts, "
        f"projected end {projected / 3600:.2f} h"
    )
    return projected > context.settings.budget_s


def stage_verifier(
    context: Context, groups: list[Group], videos: list[dict], adapter_path: str
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    settings = context.settings
    started = time.time()
    adapter = adapter_path if Path(adapter_path).exists() else None
    vlm = VLM(settings.vlm_model, adapter=adapter)
    context.log(
        f"verifier: {settings.vlm_model} adapter={adapter} loaded in {time.time() - started:.0f}s"
    )
    fps, size = _sampling(context, Path(adapter_path))
    context.log(f"verifier: sampling {fps} fps at {size[0]}x{size[1]}")

    questions = Questions(groups, settings.reps)
    logit_sum = np.zeros((len(groups), len(videos)), dtype=np.float64)
    logit_count = np.zeros((len(groups), len(videos)), dtype=np.int32)
    done = np.zeros(len(videos), dtype=bool)
    loop_started, scored = time.time(), 0
    for i, video, frames, times, info in prefetch(settings.input_dir, videos, fps, size):
        if frames is None:
            context.log(f"verifier: video {video['video_id']} failed: {info}")
            continue
        if context.elapsed() > settings.hard_s:
            context.log(f"verifier: hard budget reached after {scored} clips")
            break
        probs = vlm.verify_many_batched(frames, times, questions.texts, chunk=settings.chunk)
        np.add.at(logit_sum[:, i], questions.owner, logit(np.array(probs, dtype=np.float64)))
        np.add.at(logit_count[:, i], questions.owner, 1)
        done[i] = True
        scored += 1
        if scored == settings.pilot and settings.reps > 1:
            per_clip = (time.time() - loop_started) / scored
            if _over_budget(context, questions, per_clip, len(videos) - scored):
                questions.keep_one_per_group()
                context.log(
                    f"verifier: dropping to 1 representative per group "
                    f"({len(questions.texts)} texts)"
                )
        if scored <= 2 or scored % 50 == 0:
            rate = (time.time() - loop_started) / scored
            context.log(f"verifier: clip {scored}/{len(videos)} {rate:.2f} s/clip")
    logits = np.where(logit_count > 0, logit_sum / np.maximum(1, logit_count), 0.0)
    del vlm
    gc.collect()
    torch.cuda.empty_cache()
    context.timings[f"verifier:{Path(adapter_path).name}"] = time.time() - started
    return logits, done


def load_groups(queries: list[dict]) -> list[Group]:
    return group_queries([(str(q["query_id"]), str(q["text"])) for q in queries])


def run_isolated(context: Context, adapter: str, timeout_s: float):
    name = Path(adapter).name
    out = Path("/tmp") / f"verifier_{name}.npz"
    command = [sys.executable, "-m", "avcsr.runtime.verifier", adapter, str(out)]
    context.log(f"verifier worker start: {name} (timeout {timeout_s / 60:.0f} min)")
    try:
        code = subprocess.run(command, timeout=max(60.0, timeout_s)).returncode
    except subprocess.TimeoutExpired:
        context.log("verifier worker timed out")
        return None
    except Exception as exc:
        context.log(f"verifier worker could not start: {type(exc).__name__}: {exc}")
        return None
    if code != 0 or not out.exists():
        context.log(f"verifier worker failed with exit code {code}")
        return None
    result = np.load(out)
    return result["L"], result["done"]


def main(argv: list[str]) -> int:
    adapter, out = argv
    context = Context()
    queries = read_jsonl(context.settings.input_dir / "queries.jsonl")
    videos = read_jsonl(context.settings.input_dir / "videos.jsonl")
    logits, done = stage_verifier(context, load_groups(queries), videos, adapter)
    np.savez(out, L=logits, done=done)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
