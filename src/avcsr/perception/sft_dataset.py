from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

from avcsr.data.video_io import load_frames
from avcsr.perception.vlm_io import (
    NO,
    YES,
    SpecialIds,
    assistant_label_mask,
    build_inputs,
    first_token_id,
    frames_fps,
    prefix_length,
    suffix_ids,
    timeline_messages,
    verify_messages,
)


def verify_samples(
    rows: list[dict], *, turns: int, pos_frac: float, rng: random.Random
) -> list[dict]:
    by_clip: dict[str, dict[int, list[dict]]] = defaultdict(lambda: {0: [], 1: []})
    for row in rows:
        by_clip[row["clip_id"]][int(row["label"])].append(row)
    samples = []
    positives_per = max(1, int(round(turns * pos_frac)))
    negatives_per = max(1, turns - positives_per)
    for clip_id, by_label in by_clip.items():
        positives, negatives = by_label[1][:], by_label[0][:]
        rng.shuffle(positives)
        rng.shuffle(negatives)
        n_samples = max(1, math.ceil(len(negatives) / negatives_per)) if negatives else 1
        next_positive = 0
        for k in range(n_samples):
            picked = []
            if positives:
                for _ in range(min(positives_per, len(positives))):
                    picked.append(positives[next_positive % len(positives)])
                    next_positive += 1
            picked += negatives[k * negatives_per : (k + 1) * negatives_per]
            rng.shuffle(picked)
            samples.append(
                {
                    "task": "verify",
                    "clip_id": clip_id,
                    "queries": [t["query"] for t in picked],
                    "labels": [int(t["label"]) for t in picked],
                }
            )
    rng.shuffle(samples)
    return samples


def blockdiag_layout(prefix_len: int, suffix_lens: list[int]):
    import torch

    block = torch.cat([torch.full((n,), b, dtype=torch.long) for b, n in enumerate(suffix_lens)])
    offsets = torch.cat([torch.arange(n) for n in suffix_lens])
    total = int(block.numel())
    size = prefix_len + total
    mask = torch.zeros(size, size, dtype=torch.bool)
    mask[:prefix_len, :prefix_len] = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
    mask[prefix_len:, :prefix_len] = True
    same_block = block[:, None] == block[None, :]
    mask[prefix_len:, prefix_len:] = same_block & (offsets[None, :] <= offsets[:, None])
    last = prefix_len + torch.cumsum(torch.tensor(suffix_lens), 0) - 1
    return mask, offsets, last


class SftDataset:
    def __init__(
        self,
        samples: list[dict],
        processor,
        *,
        fps: float,
        size: tuple[int, int],
        video_dir: Path,
        blockdiag: bool = False,
    ):
        self.samples = samples
        self.processor = processor
        self.fps = fps
        self.size = size
        self.video_dir = video_dir
        self.blockdiag = blockdiag
        self.special = SpecialIds.from_tokenizer(processor.tokenizer)
        self.answer_ids = {
            1: first_token_id(processor.tokenizer, YES),
            0: first_token_id(processor.tokenizer, NO),
        }

    def __len__(self) -> int:
        return len(self.samples)

    def blockdiag_item(self, sample: dict, frames, times) -> dict:
        import torch

        messages = verify_messages([sample["queries"][0]])
        encoded = build_inputs(self.processor, frames, times, messages, add_generation_prompt=True)
        length = prefix_length(self.processor.tokenizer, encoded["input_ids"][0].tolist())
        if length is None:
            raise RuntimeError("verify lead-in not found in the prompt")
        suffixes = [suffix_ids(self.processor, q) for q in sample["queries"]]
        inputs = {k: v for k, v in encoded.items() if k not in ("input_ids", "attention_mask")}
        prefix = encoded["input_ids"][:, :length]
        flat = [token for ids in suffixes for token in ids]
        inputs["input_ids"] = torch.cat([prefix, torch.tensor([flat], dtype=prefix.dtype)], dim=1)
        mask, offsets, last = blockdiag_layout(length, [len(ids) for ids in suffixes])
        targets = torch.tensor([self.answer_ids[int(label)] for label in sample["labels"]])
        layout = {
            "prefix_len": length,
            "mask": mask,
            "offsets": offsets,
            "last": last,
            "targets": targets,
        }
        return {"inputs": inputs, "blockdiag": layout, "task": "verify", "n_turns": len(suffixes)}

    def _messages(self, sample: dict, duration: float, times: list[float]) -> list[dict]:
        if sample["task"] == "verify":
            answers = [YES if label else NO for label in sample["labels"]]
            return verify_messages(sample["queries"], answers)
        return timeline_messages(duration, frames_fps(times), sample["text"])

    def __getitem__(self, index: int) -> dict:
        import torch

        sample = self.samples[index]
        video = self.video_dir / f"{sample['clip_id']}.mp4"
        frames, times, info = load_frames(video, self.fps, self.size)
        if sample["task"] == "verify" and self.blockdiag:
            return self.blockdiag_item(sample, frames, times)
        messages = self._messages(sample, info.duration_s, times)
        encoded = build_inputs(self.processor, frames, times, messages, add_generation_prompt=False)
        mask = torch.from_numpy(assistant_label_mask(encoded["input_ids"][0], self.special))
        return {
            "inputs": dict(encoded.items()),
            "label_mask": mask,
            "task": sample["task"],
            "n_turns": len(sample.get("queries", [])) or 1,
        }
