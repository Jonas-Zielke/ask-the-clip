from __future__ import annotations

import time

import numpy as np

from avcsr.perception.embed import Embedder
from avcsr.runtime.context import Context
from avcsr.runtime.videos import prefetch


def _embed_videos(context: Context, embedder: Embedder, videos: list[dict], width: int):
    settings = context.settings
    embeddings = np.zeros((len(videos), width), dtype=np.float32)
    done = np.zeros(len(videos), dtype=bool)
    stream = prefetch(settings.input_dir, videos, settings.embed_fps, settings.embed_size)
    for i, video, frames, _, info in stream:
        if frames is None:
            context.log(f"dense: video {video['video_id']} failed: {info}")
            continue
        if context.elapsed() > settings.budget_s:
            context.log(f"dense: budget exhausted after {i} videos")
            break
        embeddings[i] = embedder.embed_video_frames(frames)
        done[i] = True
        if i < 2 or (i + 1) % 100 == 0:
            context.log(
                f"dense: video {i + 1}/{len(videos)} {info.width}x{info.height}@{info.fps:.0f} "
                f"{info.duration_s:.1f}s frames={len(frames)}"
            )
    return embeddings, done


def stage_dense(
    context: Context,
    queries: list[dict],
    videos: list[dict],
    query_ids: list[str],
    video_ids: list[str],
) -> np.ndarray:
    import torch

    started = time.time()
    embedder = Embedder()
    query_embeddings = embedder.embed_texts([str(q["text"]) for q in queries])
    video_embeddings, done = _embed_videos(context, embedder, videos, query_embeddings.shape[1])
    scores = query_embeddings @ video_embeddings.T
    scores[:, ~done] = -1e9
    context.write_scores(scores, query_ids, video_ids, "v1 dense")
    del embedder
    torch.cuda.empty_cache()
    context.timings["dense"] = time.time() - started
    return scores
