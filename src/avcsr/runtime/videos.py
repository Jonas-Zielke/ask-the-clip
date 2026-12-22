from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from avcsr.data.video_io import load_frames


def prefetch(root: Path, videos: list[dict], fps: float, size: tuple[int, int], workers: int = 4):
    def submit(pool: ThreadPoolExecutor, video: dict):
        return pool.submit(load_frames, root / video["path"], fps, size)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [submit(pool, v) for v in videos[: workers * 2]]
        upcoming = len(pending)
        for i, video in enumerate(videos):
            try:
                frames, times, info = pending[i].result()
                yield i, video, frames, times, info
            except Exception as exc:
                yield i, video, None, None, exc
            pending[i] = None
            if upcoming < len(videos):
                pending.append(submit(pool, videos[upcoming]))
                upcoming += 1
