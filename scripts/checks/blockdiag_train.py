from __future__ import annotations

import sys
import time

import torch

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout
from avcsr.data.video_io import load_frames
from avcsr.paths import VIDEOS
from avcsr.perception.infer_hf import VLM
from avcsr.perception.losses import blockdiag_inputs, blockdiag_loss
from avcsr.perception.sft_dataset import SftDataset
from avcsr.perception.train_lora import add_lora


def block_probabilities(vlm: VLM, item: dict) -> list[float]:
    with torch.no_grad():
        inputs = blockdiag_inputs(vlm.model, item, torch.device("cuda"))
        logits = vlm.model(**inputs, use_cache=False).logits[0].float()
    return [vlm._p_yes(row) for row in logits]


def training_step_cost(vlm: VLM, item: dict) -> float:
    model = vlm.model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapted = add_lora(model, rank=16, alpha=32, dropout=0.05, resume=None)
    adapted.train()
    torch.cuda.reset_peak_memory_stats()
    for step in range(2):
        started = time.time()
        loss, stats = blockdiag_loss(adapted, item, torch.device("cuda"), (vlm.yes_ids, vlm.no_ids))
        loss.backward()
        torch.cuda.synchronize()
        print(
            f"T=48 step {step}: {time.time() - started:.1f}s, tokens {stats['tokens']}, "
            f"loss {float(loss):.3f}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )
    return torch.cuda.max_memory_allocated() / 2**30


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vlm = VLM()
    frames, times, _ = load_frames(VIDEOS / f"{sorted(holdout(0))[0]}.mp4", 2.0, (640, 352))
    families = group_families(load_queries("val"))
    ordered = sorted(families.items(), key=lambda kv: sorted(kv[0])[0])
    texts = [queries[0].text for _, queries in ordered][:48]

    single = [vlm.verify(frames, times, q) for q in texts[:count]]
    dataset = SftDataset(
        [], vlm.processor, fps=2.0, size=(640, 352), video_dir=VIDEOS, blockdiag=True
    )
    sample = {"queries": texts[:count], "labels": [1] * count}
    blocks = block_probabilities(vlm, dataset.blockdiag_item(sample, frames, times))
    difference = max(abs(a - b) for a, b in zip(single, blocks, strict=True))
    print(f"T={count}: max|single-turn - blockdiag| = {difference:.4f}")

    full = {"queries": texts[:48], "labels": [i % 2 for i in range(48)]}
    peak = training_step_cost(vlm, dataset.blockdiag_item(full, frames, times))
    passed = difference < 0.02 and peak < 14.0
    print("PASS" if passed else "FAIL", f"diff={difference:.4f} peak={peak:.2f}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
