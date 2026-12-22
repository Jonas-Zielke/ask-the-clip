from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout
from avcsr.data.video_io import load_frames
from avcsr.paths import VIDEOS
from avcsr.perception.infer_hf import VLM


def main() -> None:
    frames, times, _ = load_frames(VIDEOS / f"{sorted(holdout(0))[3]}.mp4", 2.0, (640, 352))
    families = group_families(load_queries("val"))
    ordered = sorted(families.items(), key=lambda kv: sorted(kv[0])[0])
    texts = [queries[0].text for _, queries in ordered][:64]
    scores = []
    for name in ("Qwen3-VL-4B-q4", "Qwen3-VL-4B-q4rt"):
        vlm = VLM(str(Path.home() / "models" / name), adapter="outputs/adapters/v2_bd_s500")
        scores.append(np.array(vlm.verify_many_batched(frames, times, texts, chunk=64)))
        del vlm
        gc.collect()
        torch.cuda.empty_cache()
    difference = float(np.abs(scores[0] - scores[1]).max())
    verdict = "PASS" if difference < 0.01 else "FAIL"
    print(f"max |q4 loader - roundtrip| = {difference:.4f} {verdict}")


if __name__ == "__main__":
    main()
