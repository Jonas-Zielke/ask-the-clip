from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_FPS = 2.0
DEFAULT_SIZE = (896, 512)


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    duration_s: float
    n_frames: int
    codec: str


def probe(path: Path) -> VideoInfo:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 30.0)
        if container.duration:
            duration = container.duration / 1_000_000
        elif stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        else:
            duration = (stream.frames or 0) / fps
        n_frames = int(stream.frames or round(duration * fps))
        codec = stream.codec_context
        return VideoInfo(path, codec.width, codec.height, fps, duration, n_frames, codec.name)


def sample_times(
    duration_s: float, fps: float = DEFAULT_FPS, *, offset: float | None = None
) -> list[float]:
    step = 1.0 / fps
    t = step / 2 if offset is None else offset
    times = []
    while t < duration_s - 1e-6:
        times.append(round(t, 3))
        t += step
    return times


def decode_at_times(
    path: Path, times_s: Iterable[float], *, size: tuple[int, int] | None = DEFAULT_SIZE
) -> list:
    import av

    targets = list(times_s)
    out: list = [None] * len(targets)
    if not targets:
        return out
    order = sorted(range(len(targets)), key=lambda i: targets[i])
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base else None
        fps = float(stream.average_rate or 30.0)
        next_target = 0
        previous = None
        for index, frame in enumerate(container.decode(stream)):
            has_pts = frame.pts is not None and time_base
            t = float(frame.pts * time_base) if has_pts else index / fps
            while next_target < len(order) and targets[order[next_target]] <= t:
                target = targets[order[next_target]]
                closest = frame
                if previous is not None and abs(previous[0] - target) < abs(t - target):
                    closest = previous[1]
                out[order[next_target]] = _to_image(closest, size)
                next_target += 1
            if next_target >= len(order):
                break
            previous = (t, frame)
        if next_target < len(order) and previous is not None:
            last = _to_image(previous[1], size)
            for position in order[next_target:]:
                out[position] = last
    return out


def _to_image(frame, size: tuple[int, int] | None):
    if size is None:
        return frame.to_image()
    width, height = size
    return frame.reformat(
        width=width, height=height, format="rgb24", interpolation="AREA"
    ).to_image()


def load_frames(
    path: Path, fps: float, size: tuple[int, int] | None
) -> tuple[list, list[float], VideoInfo]:
    info = probe(path)
    times = sample_times(info.duration_s, fps)
    return decode_at_times(path, times, size=size), times, info
