from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from avcsr.data.splits import holdout
from avcsr.data.video_io import load_frames
from avcsr.eval.classification import binary_metrics
from avcsr.jsonl import read_jsonl
from avcsr.paths import OUTPUTS, VIDEOS
from avcsr.perception import quant_store
from avcsr.perception.vlm_io import (
    answer_token_ids,
    build_inputs,
    frames_fps,
    prefix_length,
    suffix_ids,
    timeline_messages,
    verify_messages,
)

DEFAULT_MODEL = os.environ.get("AVCSR_VLM", "Qwen/Qwen3-VL-4B-Instruct")


def _load_base(model_id: str, *, dtype: str, quant: str | None, attn: str):
    import torch
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    torch_dtype = getattr(torch, dtype)
    if quant is None and quant_store.is_quantized(model_id):
        return quant_store.load_model(Path(model_id), dtype=torch_dtype, attn=attn)
    options = {"dtype": torch_dtype, "device_map": {"": 0}, "attn_implementation": attn}
    if quant == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    return Qwen3VLForConditionalGeneration.from_pretrained(model_id, **options)


class VLM:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        adapter: str | Path | None = None,
        dtype: str = "bfloat16",
        quant: str | None = None,
        attn: str = "sdpa",
        merge: bool = True,
    ):
        import torch
        from transformers import AutoProcessor

        model = _load_base(model_id, dtype=dtype, quant=quant, attn=attn)
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter))
            if merge and quant is None:
                model = model.merge_and_unload()
        self.model = model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tok = self.processor.tokenizer
        self.yes_ids, self.no_ids = answer_token_ids(self.tok)
        self.device = torch.device("cuda")

    def _to_device(self, encoded):
        return {k: v.to(self.device) for k, v in encoded.items()}

    def _p_yes(self, logits) -> float:
        import torch

        yes = torch.logsumexp(logits[self.yes_ids], 0)
        no = torch.logsumexp(logits[self.no_ids], 0)
        return float(torch.sigmoid(yes - no))

    def _encode(self, frames, times, messages):
        return build_inputs(self.processor, frames, times, messages, add_generation_prompt=True)

    def timeline(self, frames, times, *, duration: float, max_new_tokens: int = 700) -> str:
        import torch

        messages = timeline_messages(duration, frames_fps(times))
        encoded = self._to_device(self._encode(frames, times, messages))
        with torch.no_grad():
            out = self.model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
        generated = out[0, encoded["input_ids"].shape[1] :]
        return self.tok.decode(generated, skip_special_tokens=True).strip()

    def verify(self, frames, times, query: str) -> float:
        import torch

        encoded = self._to_device(self._encode(frames, times, verify_messages([query])))
        with torch.no_grad():
            logits = self.model(**encoded, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        return self._p_yes(logits)

    def _split_prefix(self, frames, times, first_query: str):
        encoded = self._encode(frames, times, verify_messages([first_query]))
        length = prefix_length(self.tok, encoded["input_ids"][0].tolist())
        if length is None:
            return None, 0
        prefix = {
            k: (v[:, :length] if k in ("input_ids", "attention_mask") else v)
            for k, v in self._to_device(encoded).items()
        }
        return prefix, length

    def _positions(self, start: int, length: int):
        import torch

        return torch.arange(start, start + length, device=self.device)

    def _run_prefix(self, prefix: dict, length: int):
        from transformers import DynamicCache

        cache = DynamicCache()
        output = self.model(
            **prefix,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            cache_position=self._positions(0, length),
        )
        return cache, output

    def verify_many(self, frames, times, queries: list[str]) -> list[float]:
        import torch

        prefix, length = self._split_prefix(frames, times, queries[0])
        if prefix is None:
            return [self.verify(frames, times, q) for q in queries]
        scores: list[float] = []
        with torch.no_grad():
            cache, _ = self._run_prefix(prefix, length)
            for query in queries:
                ids = suffix_ids(self.processor, query)
                cache.crop(length)
                logits = self.model(
                    input_ids=torch.tensor([ids], device=self.device),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                    cache_position=self._positions(length, len(ids)),
                ).logits[0, -1]
                scores.append(self._p_yes(logits.float()))
        return scores

    def _score_block(self, cache, suffixes: list[list[int]], length: int, start: int) -> list:
        import torch

        flat, block, offset, last = [], [], [], []
        for index, ids in enumerate(suffixes):
            last.append(len(flat) + len(ids) - 1)
            flat += ids
            block += [index] * len(ids)
            offset += range(len(ids))
        block_ids = torch.tensor(block, device=self.device)
        offsets = torch.tensor(offset, device=self.device)
        sees_prefix = torch.ones(len(flat), length, dtype=torch.bool, device=self.device)
        same_block = block_ids[:, None] == block_ids[None, :]
        causal = offsets[None, :] <= offsets[:, None]
        mask = torch.cat([sees_prefix, same_block & causal], dim=1)[None, None]
        cache.crop(length)
        logits = self.model(
            input_ids=torch.tensor([flat], device=self.device),
            past_key_values=cache,
            use_cache=True,
            attention_mask=mask,
            position_ids=(start + offsets)[None, :],
            logits_to_keep=torch.tensor(last, device=self.device),
            cache_position=self._positions(length, len(flat)),
        ).logits[0]
        return [self._p_yes(row) for row in logits.float()]

    def verify_many_batched(
        self, frames, times, queries: list[str], *, chunk: int = 64
    ) -> list[float]:
        import torch

        prefix, length = self._split_prefix(frames, times, queries[0])
        if prefix is None:
            return self.verify_many(frames, times, queries)
        scores: list[float] = []
        with torch.no_grad():
            cache, output = self._run_prefix(prefix, length)
            deltas = output.rope_deltas
            start = length + (int(deltas.reshape(-1)[0]) if deltas is not None else 0)
            suffixes = [suffix_ids(self.processor, q) for q in queries]
            for first in range(0, len(suffixes), chunk):
                block = suffixes[first : first + chunk]
                scores += self._score_block(cache, block, length, start)
        return scores


def _run_timelines(vlm: VLM, args: argparse.Namespace, out) -> None:
    clip_ids = sorted(holdout(args.fold))[: args.limit]
    for i, clip_id in enumerate(clip_ids, 1):
        video = VIDEOS / f"{clip_id}.mp4"
        frames, times, info = load_frames(video, args.fps, (args.width, args.height))
        started = time.time()
        text = vlm.timeline(frames, times, duration=info.duration_s)
        elapsed = time.time() - started
        row = {"clip_id": clip_id, "text": text, "seconds": round(elapsed, 1)}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"[{i}/{len(clip_ids)}] {elapsed:.1f}s {clip_id[:8]}:\n{text[:400]}\n", flush=True)


def _run_pairs(vlm: VLM, args: argparse.Namespace, out) -> None:
    rows = read_jsonl(args.pairs)[: args.limit]
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_clip[row["clip_id"]].append(row)
    started = time.time()
    done = 0
    probs, labels = [], []
    for i, (clip_id, clip_rows) in enumerate(sorted(by_clip.items()), 1):
        video = VIDEOS / f"{clip_id}.mp4"
        frames, times, _ = load_frames(video, args.fps, (args.width, args.height))
        queries = [r["query"] for r in clip_rows]
        if args.single_turn:
            scores = [vlm.verify(frames, times, q) for q in queries]
        else:
            scores = vlm.verify_many(frames, times, queries)
        for row, p_yes in zip(clip_rows, scores):
            out.write(json.dumps({**row, "p_yes": round(p_yes, 4)}) + "\n")
            probs.append(p_yes)
            labels.append(int(row["label"]))
        done += len(clip_rows)
        if i % 10 == 0:
            rate = (time.time() - started) / done
            print(
                f"[{done}/{len(rows)} pairs, {i}/{len(by_clip)} clips] {rate:.2f} s/pair",
                flush=True,
            )
    print(json.dumps(binary_metrics(probs, labels)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Qwen3-VL on clips: timelines or yes/no.")
    ap.add_argument("task", choices=["timeline", "verify"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--quant", default=None, choices=[None, "nf4"])
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--pairs", type=Path, default=OUTPUTS / "sft" / "verify.holdout.jsonl")
    ap.add_argument("--single-turn", action="store_true", help="one forward per query")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    vlm = VLM(args.model, adapter=args.adapter, quant=args.quant)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with args.out.open("w", encoding="utf-8") as out:
        run = _run_timelines if args.task == "timeline" else _run_pairs
        run(vlm, args, out)
    print(f"done in {(time.time() - started) / 60:.1f} min -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
