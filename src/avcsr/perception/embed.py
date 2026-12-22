from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from avcsr.data.video_io import load_frames

MODEL_ID = os.environ.get("AVCSR_EMBED_MODEL", "Qwen/Qwen3-VL-Embedding-2B")
QUERY_INSTRUCTION = (
    "Retrieve dashcam driving video clips that match the described traffic scenario, "
    "including the actions of the ego vehicle, other road users, traffic lights and signs, "
    "and their temporal and causal relations."
)
VIDEO_INSTRUCTION = (
    "Represent this front-camera dashcam driving video: the ego vehicle's manoeuvres, other road "
    "users and their actions, traffic lights, signs, cones and barriers, "
    "and what happens over time."
)
DEFAULT_FPS = 2.0
DEFAULT_SIZE = (448, 256)


class Embedder:
    def __init__(self, model_id: str = MODEL_ID, *, dtype: str = "bfloat16", max_frames: int = 64):
        import torch

        from avcsr.perception.qwen3_vl_embedding import Qwen3VLEmbedder

        torch_dtype = getattr(torch, dtype)
        self.model = Qwen3VLEmbedder(
            model_name_or_path=model_id,
            dtype=torch_dtype,
            num_frames=max_frames,
            max_frames=max_frames,
        )

    def embed_texts(
        self, texts: list[str], *, instruction: str = QUERY_INSTRUCTION, batch_size: int = 32
    ) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [{"text": t, "instruction": instruction} for t in texts[i : i + batch_size]]
            out.append(self.model.process(batch).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 1))

    def embed_video_frames(
        self, frames: list, *, instruction: str = VIDEO_INSTRUCTION
    ) -> np.ndarray:
        emb = self.model.process([{"video": frames, "instruction": instruction}])
        return emb.float().cpu().numpy()[0]


def embed_videos(
    video_dir: Path,
    out: Path,
    *,
    fps: float = DEFAULT_FPS,
    size=DEFAULT_SIZE,
    limit: int | None = None,
    ids: list[str] | None = None,
) -> None:
    paths = sorted(video_dir.glob("*.mp4"))
    if ids is not None:
        want = set(ids)
        paths = [p for p in paths if p.stem in want]
    if limit:
        paths = paths[:limit]
    emb = Embedder()
    vecs, vids, t0 = [], [], time.time()
    for i, p in enumerate(paths, 1):
        frames, _, _ = load_frames(p, fps, size)
        vecs.append(emb.embed_video_frames(frames))
        vids.append(p.stem)
        if i % 25 == 0 or i == len(paths):
            el = time.time() - t0
            print(f"[{i}/{len(paths)}] {el / i:.2f} s/video, elapsed {el / 60:.1f} min", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(vids), emb=np.stack(vecs).astype(np.float32))
    print("wrote", out)


def embed_queries(texts: list[str], qids: list[str], out: Path) -> None:
    emb = Embedder()
    vecs = emb.embed_texts(texts)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(qids), emb=vecs.astype(np.float32))
    print("wrote", out, vecs.shape)


def rank(
    query_emb: np.ndarray, video_emb: np.ndarray, video_ids: list[str], *, top_k: int = 100
) -> list[list[str]]:
    sims = query_emb @ video_emb.T
    order = np.argsort(-sims, axis=1)[:, :top_k]
    return [[video_ids[j] for j in row] for row in order]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dense retrieval baseline with Qwen3-VL-Embedding.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    videos = sub.add_parser("videos")
    videos.add_argument("--video-dir", type=Path, required=True)
    videos.add_argument("--out", type=Path, required=True)
    videos.add_argument("--fps", type=float, default=DEFAULT_FPS)
    videos.add_argument("--width", type=int, default=DEFAULT_SIZE[0])
    videos.add_argument("--height", type=int, default=DEFAULT_SIZE[1])
    videos.add_argument("--limit", type=int, default=None)
    videos.add_argument(
        "--fold", type=int, default=None, help="only clips of this frozen holdout fold"
    )
    queries = sub.add_parser("queries")
    queries.add_argument("--split", default="val")
    queries.add_argument("--out", type=Path, required=True)
    evaluation = sub.add_parser("eval")
    evaluation.add_argument("--videos", type=Path, required=True)
    evaluation.add_argument("--queries", type=Path, required=True)
    evaluation.add_argument("--split", default="val")
    evaluation.add_argument("--fold", type=int, default=0)
    evaluation.add_argument(
        "--write",
        type=Path,
        default=None,
        help="write predictions.jsonl (restricted to the embedded corpus)",
    )
    return ap.parse_args(argv)


def _videos_command(args: argparse.Namespace) -> None:
    ids = None
    if args.fold is not None:
        from avcsr.data.splits import holdout

        ids = sorted(holdout(args.fold))
    embed_videos(
        args.video_dir,
        args.out,
        fps=args.fps,
        size=(args.width, args.height),
        limit=args.limit,
        ids=ids,
    )


def _queries_command(args: argparse.Namespace) -> None:
    from avcsr.data.queries import load_queries

    items = load_queries(args.split)
    embed_queries([it.text for it in items], [it.query_id for it in items], args.out)


def _eval_command(args: argparse.Namespace) -> None:
    from avcsr.data.queries import load_queries, qrels_of
    from avcsr.eval.metrics import evaluate_run
    from avcsr.rank.predictions import write_predictions

    videos, queries = np.load(args.videos), np.load(args.queries)
    video_ids = [str(x) for x in videos["ids"]]
    query_ids = [str(x) for x in queries["ids"]]
    run = dict(zip(query_ids, rank(queries["emb"], videos["emb"], video_ids)))
    corpus = set(video_ids)
    qrels = {q: r for q, r in qrels_of(load_queries(args.split), corpus).items() if r}
    result = evaluate_run(run, qrels)
    keys = ("average_r_precision", "map", "num_scored_queries", "num_queries")
    print(json.dumps({k: result[k] for k in keys}))
    print(
        "R@10",
        result["recall_at_k"]["10"],
        "P@10",
        result["precision_at_k"]["10"],
        "Hit@1",
        result["hit_at_k"]["1"],
    )
    if args.write:
        write_predictions(run, args.write, query_ids=query_ids, known_video_ids=corpus)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    commands = {"videos": _videos_command, "queries": _queries_command, "eval": _eval_command}
    commands[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
