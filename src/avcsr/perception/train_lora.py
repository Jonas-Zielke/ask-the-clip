from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

from avcsr.data.video_io import load_frames
from avcsr.eval.classification import binary_metrics
from avcsr.jsonl import read_jsonl
from avcsr.paths import OUTPUTS, VIDEOS
from avcsr.perception.losses import blockdiag_loss, sliced_loss
from avcsr.perception.sft_dataset import SftDataset, verify_samples
from avcsr.perception.vlm_io import answer_token_ids, build_inputs, verify_messages

DEFAULT_MODEL = os.environ.get("AVCSR_VLM", "Qwen/Qwen3-VL-4B-Instruct")
SEED = 20261006
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_model(model_id: str, *, quant: str | None, attn: str):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    options = {"dtype": torch.bfloat16, "device_map": {"": 0}, "attn_implementation": attn}
    if quant == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **options)
    return model, AutoProcessor.from_pretrained(model_id)


def add_lora(model, *, rank: int, alpha: int, dropout: float, resume: Path | None):
    from peft import LoraConfig, PeftModel, get_peft_model

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if resume is not None:
        return PeftModel.from_pretrained(model, str(resume), is_trainable=True)
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )
    return get_peft_model(model, config)


def quick_holdout_eval(
    model,
    processor,
    rows: list[dict],
    *,
    fps: float,
    size: tuple[int, int],
    video_dir: Path,
    device,
) -> dict:
    import torch

    yes_ids, no_ids = answer_token_ids(processor.tokenizer)
    model.eval()
    probs, labels = [], []
    cache: dict[str, tuple] = {}
    with torch.no_grad():
        for row in rows:
            if row["clip_id"] not in cache:
                cache.clear()
                video = video_dir / f"{row['clip_id']}.mp4"
                cache[row["clip_id"]] = load_frames(video, fps, size)[:2]
            frames, times = cache[row["clip_id"]]
            messages = verify_messages([row["query"]])
            encoded = build_inputs(processor, frames, times, messages, add_generation_prompt=True)
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            margin = torch.logsumexp(logits[yes_ids], 0) - torch.logsumexp(logits[no_ids], 0)
            probs.append(float(torch.sigmoid(margin)))
            labels.append(int(row["label"]))
    model.train()
    return binary_metrics(probs, labels)


def build_samples(args: argparse.Namespace, rng: random.Random) -> list[dict]:
    tasks = set(args.tasks.split(","))
    samples: list[dict] = []
    if "verify" in tasks:
        verify = verify_samples(
            read_jsonl(args.verify), turns=args.turns, pos_frac=args.pos_frac, rng=rng
        )
        samples += verify
        print(f"verify samples: {len(verify)} (turns<= {args.turns})")
    if "timeline" in tasks:
        timeline = [{"task": "timeline", **row} for row in read_jsonl(args.timeline)]
        if "verify" in tasks:
            share = args.timeline_frac / max(1e-6, 1 - args.timeline_frac)
            wanted = int(len(samples) * share)
            timeline = [timeline[i % len(timeline)] for i in range(wanted)]
        samples += timeline
        print(f"timeline samples: {len(timeline)}")
    rng.shuffle(samples)
    return samples[: args.limit] if args.limit else samples


def load_holdout_rows(args: argparse.Namespace) -> list[dict]:
    rows = read_jsonl(args.holdout) if args.holdout.exists() else []
    if not rows:
        return rows
    random.Random(args.seed + 1).shuffle(rows)
    return sorted(rows[: args.holdout_n], key=lambda r: r["clip_id"])


def cosine_lr(step: int, *, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@dataclass
class Progress:
    step: int = 0
    epoch: int = 0
    offset: int = 0
    skipped: int = 0


class Window:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.loss = 0.0
        self.correct = 0.0
        self.answers = 0
        self.tokens = 0
        self.samples = 0
        self.steps = 0
        self.started = time.time()

    def add(self, loss: float, stats: dict) -> None:
        self.loss += loss
        self.tokens += stats["tokens"]
        self.samples += 1
        if "acc" in stats:
            self.correct += stats["acc"] * stats["n_yn"]
            self.answers += stats["n_yn"]

    def record(self, progress: Progress, lr: float, gpu_gib: float) -> dict:
        return {
            "step": progress.step,
            "epoch": progress.epoch,
            "loss": round(self.loss / max(1, self.samples), 4),
            "train_acc": round(self.correct / max(1, self.answers), 3),
            "tok_per_sample": self.tokens // max(1, self.samples),
            "lr": lr,
            "s_per_step": round((time.time() - self.started) / max(1, self.steps), 1),
            "gpu_gib": round(gpu_gib, 2),
            "skipped": progress.skipped,
        }


class Trainer:
    def __init__(self, model, processor, dataset: SftDataset, args: argparse.Namespace):
        import torch

        self.model = model
        self.processor = processor
        self.dataset = dataset
        self.args = args
        self.device = torch.device("cuda")
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999)
        )
        self.answer_ids = answer_token_ids(processor.tokenizer)
        self.holdout = load_holdout_rows(args)
        self.progress = Progress()
        self.micro_steps = 0
        self.log_file = (args.out / "train_log.jsonl").open("a", encoding="utf-8")

    @property
    def finished(self) -> bool:
        stop_after = self.args.stop_after
        return self.progress.step >= self.args.steps or (
            stop_after is not None and self.progress.step >= stop_after
        )

    def restore(self, state: dict) -> None:
        import torch

        self.optimizer.load_state_dict(state["opt"])
        self.progress = Progress(state["step"], state["epoch"], state["offset"], state["skipped"])
        self.micro_steps = self.progress.step * self.args.grad_accum
        random.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(
            f"exact resume: step {self.progress.step}, epoch {self.progress.epoch}, "
            f"item {self.progress.offset}/{len(self.dataset)}",
            flush=True,
        )

    def save_adapter(self) -> None:
        self.model.save_pretrained(str(self.args.out / "adapter"))

    def save_state(self, position: int) -> None:
        import torch

        self.save_adapter()
        step_file = self.args.out / "adapter" / "step.txt"
        step_file.write_text(str(self.progress.step), encoding="utf-8")
        state = {
            "opt": self.optimizer.state_dict(),
            "step": self.progress.step,
            "epoch": self.progress.epoch,
            "offset": position,
            "skipped": self.progress.skipped,
            "py_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        }
        tmp = self.args.out / "trainer_state.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.args.out / "trainer_state.pt")

    def log(self, record: dict) -> None:
        line = json.dumps(record)
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def _loader(self, offset: int):
        from torch.utils.data import DataLoader, Subset

        data = self.dataset
        if offset:
            data = Subset(self.dataset, range(offset, len(self.dataset)))
        workers = self.args.workers
        return DataLoader(
            data,
            batch_size=1,
            shuffle=False,
            num_workers=workers,
            collate_fn=_first,
            persistent_workers=workers > 0,
            prefetch_factor=2 if workers > 0 else None,
        )

    def _backward(self, item: dict, window: Window) -> None:
        loss_fn = blockdiag_loss if "blockdiag" in item else sliced_loss
        loss, stats = loss_fn(self.model, item, self.device, self.answer_ids)
        (loss / self.args.grad_accum).backward()
        window.add(float(loss), stats)
        self.micro_steps += 1

    def _learning_rate(self) -> float:
        args = self.args
        return cosine_lr(self.progress.step, base=args.lr, warmup=args.warmup, total=args.steps)

    def _optimizer_step(self, window: Window) -> None:
        import torch

        for group in self.optimizer.param_groups:
            group["lr"] = self._learning_rate()
        torch.nn.utils.clip_grad_norm_(self.parameters, 1.0)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.progress.step += 1
        window.steps += 1

    def _report(self, window: Window) -> None:
        import torch

        step = self.progress.step
        if step % 5 == 0 or step == 1:
            gpu_gib = torch.cuda.max_memory_allocated() / 2**30
            self.log(window.record(self.progress, self._learning_rate(), gpu_gib))
            window.reset()
        if self.holdout and step % self.args.eval_every == 0:
            metrics = quick_holdout_eval(
                self.model,
                self.processor,
                self.holdout,
                fps=self.args.fps,
                size=(self.args.width, self.args.height),
                video_dir=self.args.video_dir,
                device=self.device,
            )
            self.log({"step": step, "holdout": metrics})

    def _train_epoch(self, window: Window) -> None:
        position = self.progress.offset
        for item in self._loader(position):
            position += 1
            if item["inputs"]["input_ids"].shape[1] > self.args.max_tokens:
                self.progress.skipped += 1
                continue
            self._backward(item, window)
            if self.micro_steps % self.args.grad_accum != 0:
                continue
            self._optimizer_step(window)
            self._report(window)
            if self.progress.step % self.args.save_every == 0 or self.finished:
                self.save_state(position)
            if self.finished:
                break

    def fit(self) -> None:
        self.model.train()
        window = Window()
        while not self.finished:
            self._train_epoch(window)
            if not self.finished:
                self.progress.epoch += 1
                self.progress.offset = 0
        self.save_adapter()


def _first(batch: list):
    return batch[0]


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LoRA fine-tuning of Qwen3-VL on a single GPU.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quant", default=None, choices=[None, "nf4"])
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--tasks", default="verify", help="comma list of verify,timeline")
    ap.add_argument("--verify", type=Path, default=OUTPUTS / "sft" / "verify.train.jsonl")
    ap.add_argument("--timeline", type=Path, default=OUTPUTS / "sft" / "timeline.train.jsonl")
    ap.add_argument("--holdout", type=Path, default=OUTPUTS / "sft" / "verify.holdout.jsonl")
    ap.add_argument("--holdout-n", type=int, default=160, help="pairs for the periodic check")
    ap.add_argument("--timeline-frac", type=float, default=0.25)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument(
        "--blockdiag", action="store_true", help="one video prefix, independent question blocks"
    )
    ap.add_argument("--pos-frac", type=float, default=0.4)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--video-dir", type=Path, default=VIDEOS)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1000, help="length of the LR schedule")
    ap.add_argument("--stop-after", type=int, default=None, help="save and exit at this step")
    ap.add_argument("--max-tokens", type=int, default=6500, help="skip longer samples")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples")
    ap.add_argument("--resume", type=Path, default=None, help="start from this adapter")
    ap.add_argument(
        "--resume-state",
        type=Path,
        default=None,
        help="exact resume of an interrupted run: its --out dir, with identical arguments",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    import torch

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    state = None
    if args.resume_state is not None:
        state_path = args.resume_state / "trainer_state.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        args.resume = args.resume_state / "adapter"
    args.out.mkdir(parents=True, exist_ok=True)
    arguments = {k: str(v) for k, v in vars(args).items()}
    (args.out / "args.json").write_text(json.dumps(arguments, indent=1), encoding="utf-8")

    started = time.time()
    model, processor = load_model(args.model, quant=args.quant, attn=args.attn)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = add_lora(
        model, rank=args.rank, alpha=args.alpha, dropout=args.dropout, resume=args.resume
    )
    model.print_trainable_parameters()
    print(
        f"model ready in {time.time() - started:.0f}s, "
        f"GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
        flush=True,
    )

    dataset = SftDataset(
        build_samples(args, rng),
        processor,
        fps=args.fps,
        size=(args.width, args.height),
        video_dir=args.video_dir,
        blockdiag=args.blockdiag,
    )
    trainer = Trainer(model, processor, dataset, args)
    if state is not None:
        trainer.restore(state)
    trainer.fit()
    print(
        f"done: {trainer.progress.step} steps in {(time.time() - started) / 60:.1f} min, "
        f"skipped {trainer.progress.skipped} long samples -> {args.out / 'adapter'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
