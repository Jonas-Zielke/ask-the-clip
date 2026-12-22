from __future__ import annotations

import random
import sys
import time

import torch
from transformers import AutoProcessor

from avcsr.data.video_io import load_frames
from avcsr.jsonl import read_jsonl
from avcsr.paths import OUTPUTS, VIDEOS
from avcsr.perception.sft_dataset import verify_samples
from avcsr.perception.vlm_io import (
    NO,
    YES,
    SpecialIds,
    assistant_label_mask,
    build_inputs,
    frames_fps,
    prefix_length,
    suffix_ids,
    timeline_messages,
    verify_messages,
)


def check_verify(processor, special: SpecialIds, sample: dict, size: tuple[int, int]) -> None:
    started = time.time()
    frames, times, _ = load_frames(VIDEOS / f"{sample['clip_id']}.mp4", 2.0, size)
    decoded = time.time() - started
    answers = [YES if label else NO for label in sample["labels"]]
    conversation = verify_messages(sample["queries"], answers)
    encoded = build_inputs(processor, frames, times, conversation, add_generation_prompt=False)
    ids = encoded["input_ids"][0]
    mask = torch.from_numpy(assistant_label_mask(ids, special))
    print(
        f"size {size}: {len(frames)} frames decode {decoded:.2f}s, tokens {ids.numel()}, "
        f"labels {int(mask.sum())}"
    )

    def prompt(query: str) -> list[int]:
        messages = verify_messages([query])
        inputs = build_inputs(processor, frames, times, messages, add_generation_prompt=True)
        return inputs["input_ids"][0].tolist()

    single = prompt(sample["queries"][0])
    assert ids.tolist()[: len(single)] == single, "turn 1 differs from the single-turn prompt"
    length = prefix_length(processor.tokenizer, single)
    assert length is not None
    for query in sample["queries"][:5]:
        full = prompt(query)
        assert full[:length] == single[:length], "prefix differs across queries"
        assert full[length:] == suffix_ids(processor, query)
    print(f"  prefix {length} tokens; prefix/suffix split OK")


def check_timeline(processor, special: SpecialIds) -> None:
    row = read_jsonl(OUTPUTS / "sft" / "timeline.train.jsonl")[0]
    frames, times, info = load_frames(VIDEOS / f"{row['clip_id']}.mp4", 2.0, (640, 352))
    conversation = timeline_messages(info.duration_s, frames_fps(times), row["text"])
    encoded = build_inputs(processor, frames, times, conversation, add_generation_prompt=False)
    mask = torch.from_numpy(assistant_label_mask(encoded["input_ids"][0], special))
    print(f"timeline: tokens {encoded['input_ids'].numel()}, labels {int(mask.sum())}")


def main() -> None:
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-VL-4B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    special = SpecialIds.from_tokenizer(processor.tokenizer)
    rows = read_jsonl(OUTPUTS / "sft" / "verify.train.jsonl")
    samples = verify_samples(rows, turns=12, pos_frac=0.4, rng=random.Random(0))
    for size in [(640, 352), (896, 512)]:
        check_verify(processor, special, samples[0], size)
    check_timeline(processor, special)


if __name__ == "__main__":
    main()
