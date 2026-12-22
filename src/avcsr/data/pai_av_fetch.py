from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from avcsr.paths import ANNOTATIONS, OUTPUTS, PAIAV, VIDEO_META, VIDEOS

REPO_ID = "nvidia/PhysicalAI-Autonomous-Vehicles"
DEFAULT_CAMERA = "camera_front_wide_120fov"
MIN_MP4_BYTES = 1_000_000
_local = threading.local()


def zip_path_for(camera: str, chunk: int) -> str:
    return f"datasets/{REPO_ID}/camera/{camera}/{camera}.chunk_{int(chunk):04d}.zip"


def cascade_clip_ids(annotations_dir: Path = ANNOTATIONS) -> list[str]:
    ids = sorted({p.stem.split("__", 1)[1] for p in annotations_dir.glob("batch_*/*.json")})
    if not ids:
        raise FileNotFoundError(f"No annotation files under {annotations_dir}")
    return ids


def clip_chunks(
    clip_ids: Iterable[str], index_path: Path = PAIAV / "clip_index.parquet"
) -> dict[str, int]:
    import pyarrow.parquet as pq

    schema_names = pq.read_schema(index_path).names
    id_col = (
        "clip_id"
        if "clip_id" in schema_names
        else next(n for n in schema_names if n.startswith("__index"))
    )
    table = pq.read_table(index_path, columns=[id_col, "chunk"])
    wanted = set(clip_ids)
    out: dict[str, int] = {}
    for cid, chunk in zip(table.column(id_col).to_pylist(), table.column("chunk").to_pylist()):
        if cid in wanted:
            out[cid] = int(chunk)
    missing = wanted - out.keys()
    if missing:
        raise KeyError(
            f"{len(missing)} clips not in clip_index.parquet, e.g. {sorted(missing)[:3]}"
        )
    return out


def _fs():
    if not hasattr(_local, "fs"):
        from huggingface_hub import HfFileSystem

        _local.fs = HfFileSystem()
    return _local.fs


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _failure(clip_id: str, chunk: int, error: str) -> dict:
    return {"clip_id": clip_id, "chunk": chunk, "ok": False, "error": error}


def _extract_clip(
    archive: zipfile.ZipFile,
    names: set[str],
    clip_id: str,
    chunk: int,
    camera: str,
    out_dir: Path,
    meta_dir: Path,
) -> dict:
    started = time.time()
    video_name = f"{clip_id}.{camera}.mp4"
    if video_name not in names:
        return _failure(clip_id, chunk, "member missing")
    data = archive.read(video_name)
    _atomic_write(out_dir / f"{clip_id}.mp4", data)
    timestamps_name = f"{clip_id}.{camera}.timestamps.parquet"
    if timestamps_name in names:
        target = meta_dir / f"{clip_id}.timestamps.parquet"
        _atomic_write(target, archive.read(timestamps_name))
    return {
        "clip_id": clip_id,
        "chunk": chunk,
        "ok": True,
        "bytes": len(data),
        "seconds": round(time.time() - started, 2),
    }


def fetch_chunk_members(
    chunk: int,
    clip_ids: list[str],
    *,
    camera: str = DEFAULT_CAMERA,
    out_dir: Path = VIDEOS,
    meta_dir: Path = VIDEO_META,
    retries: int = 4,
    block_size: int = 16 * 1024 * 1024,
) -> list[dict]:
    attempt = 0
    while True:
        try:
            path = zip_path_for(camera, chunk)
            with (
                _fs().open(path, "rb", block_size=block_size) as handle,
                zipfile.ZipFile(handle) as archive,
            ):
                names = set(archive.namelist())
                return [
                    _extract_clip(archive, names, c, chunk, camera, out_dir, meta_dir)
                    for c in clip_ids
                ]
        except Exception as exc:
            attempt += 1
            if attempt > retries:
                error = f"{type(exc).__name__}: {exc}"
                return [_failure(c, chunk, error) for c in clip_ids]
            time.sleep(min(60, 2**attempt) + random.random())


def plan(clip_ids: list[str], *, out_dir: Path = VIDEOS) -> dict[int, list[str]]:
    def done(cid: str) -> bool:
        p = out_dir / f"{cid}.mp4"
        return p.is_file() and p.stat().st_size >= MIN_MP4_BYTES

    todo = [c for c in clip_ids if not done(c)]
    chunks = clip_chunks(todo) if todo else {}
    by_chunk: dict[int, list[str]] = {}
    for cid, ch in chunks.items():
        by_chunk.setdefault(ch, []).append(cid)
    return by_chunk


def _fetch_all(by_chunk: dict[int, list[str]], args: argparse.Namespace) -> int:
    args.log.parent.mkdir(parents=True, exist_ok=True)
    ok = failed = total_bytes = 0
    started = time.time()
    with (
        args.log.open("a", encoding="utf-8") as log,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = [
            pool.submit(
                fetch_chunk_members,
                chunk,
                clip_ids,
                camera=args.camera,
                out_dir=args.out,
                meta_dir=args.meta,
            )
            for chunk, clip_ids in sorted(by_chunk.items())
        ]
        for done, future in enumerate(as_completed(futures), 1):
            for result in future.result():
                log.write(json.dumps(result) + "\n")
                if result["ok"]:
                    ok += 1
                    total_bytes += result["bytes"]
                else:
                    failed += 1
            if done % 25 == 0 or done == len(futures):
                elapsed = time.time() - started
                print(
                    f"[{done}/{len(futures)} chunks] ok={ok} fail={failed} "
                    f"{total_bytes / 1e9:.1f} GB {total_bytes / 1e6 / max(elapsed, 1):.1f} MB/s "
                    f"elapsed {elapsed / 60:.1f} min",
                    flush=True,
                )
    minutes = (time.time() - started) / 60
    print(f"done: ok={ok} fail={failed} in {minutes:.1f} min -> {args.out}", flush=True)
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stream front-camera clips out of the PAI-AV zips.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips")
    ap.add_argument("--camera", default=DEFAULT_CAMERA)
    ap.add_argument("--out", type=Path, default=VIDEOS)
    ap.add_argument("--meta", type=Path, default=VIDEO_META)
    ap.add_argument("--log", type=Path, default=OUTPUTS / "fetch_videos.log.jsonl")
    args = ap.parse_args(argv)

    clip_ids = cascade_clip_ids()
    if args.limit:
        clip_ids = clip_ids[: args.limit]
    by_chunk = plan(clip_ids, out_dir=args.out)
    todo = sum(len(v) for v in by_chunk.values())
    print(
        f"{len(clip_ids)} clips total, {todo} to fetch across {len(by_chunk)} chunks, "
        f"{args.workers} workers",
        flush=True,
    )
    return _fetch_all(by_chunk, args) if todo else 0


if __name__ == "__main__":
    raise SystemExit(main())
