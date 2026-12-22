from __future__ import annotations

import sys
import time

import numpy as np

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout
from avcsr.data.video_io import load_frames
from avcsr.paths import VIDEOS
from avcsr.perception.infer_hf import VLM


def timed(function, *args, **kwargs):
    started = time.time()
    result = function(*args, **kwargs)
    return np.array(result), time.time() - started


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    vlm = VLM()
    frames, times, _ = load_frames(VIDEOS / f"{sorted(holdout(0))[0]}.mp4", 2.0, (640, 352))
    families = group_families(load_queries("val"))
    ordered = sorted(families.items(), key=lambda kv: sorted(kv[0])[0])
    texts = [queries[0].text for _, queries in ordered][:count]

    sequential, sequential_s = timed(vlm.verify_many, frames, times, texts)
    batched, batched_s = timed(vlm.verify_many_batched, frames, times, texts, chunk=32)
    single, single_s = timed(lambda: [vlm.verify(frames, times, q) for q in texts[:8]])
    print(
        f"n={count}: sequential {sequential_s:.1f}s, batched {batched_s:.1f}s, "
        f"single-turn(8) {single_s:.1f}s"
    )
    print("max|seq-bat| =", float(np.max(np.abs(sequential - batched))))
    print("max|seq-ref| (first 8) =", float(np.max(np.abs(sequential[:8] - single))))


if __name__ == "__main__":
    main()
