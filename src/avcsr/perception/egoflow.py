from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from avcsr.data.video_io import load_frames
from avcsr.eval.classification import binary_metrics

FPS = 10.0
SIZE = (480, 272)
WIN = 0.5
CONTEXT = 4

FAMILIES: dict[str, tuple[str, ...]] = {
    "stop": ("oxd:Stop",),
    "decelerate": ("oxd:Decelerate",),
    "left_turn": ("oxd:MakeALeftTurn",),
    "right_turn": ("oxd:MakeARightTurn",),
    "u_turn": ("fst:MakeAUTurn",),
    "lane_change_left": ("oxd:ChangeLane (left)",),
    "lane_change_right": ("oxd:ChangeLane (right)",),
    "nudge": ("fst:Nudge",),
    "reverse": ("fst:Reverse",),
    "yield": ("fst:Yield",),
    "follow": ("oxd:FollowRoadUser",),
}


def family_of(action_type: str) -> str | None:
    for fam, prefixes in FAMILIES.items():
        if any(action_type.startswith(p) for p in prefixes):
            return fam
    return None


def _frame_stats(flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    fx, fy = flow[..., 0], flow[..., 1]
    top, bot = slice(0, h // 3), slice(2 * h // 3, h)
    left, right = slice(0, w // 3), slice(2 * w // 3, w)
    ys, xs = np.mgrid[0:h, 0:w]
    rx, ry = (xs - w / 2) / (w / 2), (ys - h / 2) / (h / 2)
    norm = np.sqrt(rx**2 + ry**2) + 1e-3
    radial = (fx * rx + fy * ry) / norm
    mag = np.sqrt(fx**2 + fy**2)
    return np.array(
        [
            np.median(fx[top]),
            np.median(fx[bot]),
            np.median(fx[bot, left]) - np.median(fx[bot, right]),
            np.median(radial),
            np.median(radial[bot]),
            np.median(fy),
            np.median(mag),
            np.percentile(mag, 90),
            np.mean(mag < 0.2),
            np.median(fx[:, left]),
            np.median(fx[:, right]),
            np.std(fx[top]),
        ],
        dtype=np.float32,
    )


def _lead_stats(flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    cy, cx = slice(int(h * 0.40), int(h * 0.75)), slice(int(w * 0.38), int(w * 0.62))
    fx, fy = flow[..., 0], flow[..., 1]
    box_fx, box_fy = fx[cy, cx], fy[cy, cx]
    bw = box_fx.shape[1]
    div = (
        np.median(box_fx[:, bw // 2 :])
        - np.median(box_fx[:, : bw // 2])
        + np.median(box_fy[box_fy.shape[0] // 2 :])
        - np.median(box_fy[: box_fy.shape[0] // 2])
    )
    mag_box = np.median(np.sqrt(box_fx**2 + box_fy**2))
    mag_all = np.median(np.sqrt(fx**2 + fy**2))
    return np.array([div, mag_box, mag_box - mag_all], dtype=np.float32)


def _lane_stats(grey: np.ndarray) -> np.ndarray:
    import cv2

    h, w = grey.shape
    th = cv2.morphologyEx(
        grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    )
    out = []
    xs = (np.arange(w) - w / 2) / (w / 2)
    for r0, r1 in ((0.62, 0.78), (0.78, 0.95)):
        band = th[int(h * r0) : int(h * r1)].astype(np.float32)
        prof = (band > 20).mean(0)
        c = np.abs(xs) < 0.15
        mid = (np.abs(xs) >= 0.15) & (np.abs(xs) < 0.5)
        mc = prof[c].sum()
        out += [
            mc / c.sum(),
            prof[mid & (xs < 0)].mean(),
            prof[mid & (xs > 0)].mean(),
            float((prof[c] * xs[c]).sum() / (mc + 1e-3)),
        ]
    return np.array(out, dtype=np.float32)


def road_bottom(grey: list[np.ndarray]) -> int:
    G = np.stack(grey[:: max(1, len(grey) // 40)]).astype(np.float32)
    h = G.shape[1]
    row_std = np.median(G.std(0), axis=1)
    y = h - 1
    while y > int(h * 0.6) and row_std[y] < 4.0:
        y -= 1
    return max(int(h * 0.6), y - 2)


def _lane_track(grey: np.ndarray, y_ref: int) -> np.ndarray:
    import cv2

    h, w = grey.shape
    y0 = int(h * 0.5)
    th = cv2.morphologyEx(
        grey[y0:y_ref], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    )
    seg = cv2.HoughLinesP(
        (th > 20).astype(np.uint8) * 255, 1, np.pi / 180, 18, minLineLength=14, maxLineGap=8
    )
    nan = np.float32("nan")
    nothing = np.array([nan, nan, nan, nan, 0.0, nan, nan], dtype=np.float32)
    if seg is None or np.asarray(seg).size == 0:
        return nothing
    s = np.asarray(seg).reshape(-1, 4).astype(np.float32)
    x1, y1, x2, y2 = s[:, 0], s[:, 1] + y0, s[:, 2], s[:, 3] + y0
    dy = y2 - y1
    keep = np.abs(dy) > 0.3 * np.abs(x2 - x1) + 1e-3
    if not keep.any():
        return nothing
    x1, y1, x2, y2, dy = x1[keep], y1[keep], x2[keep], y2[keep], dy[keep]
    k = (x2 - x1) / dy
    xr = x1 + k * (y_ref - y1)
    cx = w / 2
    left = (k < -0.15) & (xr < cx + 0.1 * w)
    right = (k > 0.15) & (xr > cx - 0.1 * w)
    xl = float(xr[left].max()) if left.any() else nan
    xrr = float(xr[right].min()) if right.any() else nan
    width = xrr - xl if left.any() and right.any() else nan
    off = ((xl + xrr) / 2 - cx) / width if width == width and width > 0.1 * w else nan
    under = np.abs(xr - cx) < 0.12 * w
    vp = nan
    if left.any() and right.any():
        il, ir = np.argmax(np.where(left, xr, -1e9)), np.argmin(np.where(right, xr, 1e9))
        if k[il] != k[ir]:
            yv = y_ref - (xr[ir] - xr[il]) / (k[ir] - k[il])
            vp = float((xr[il] + k[il] * (yv - y_ref) - cx) / w)
    return np.array(
        [
            (xl - cx) / w,
            (xrr - cx) / w,
            off,
            width / w,
            float(under.sum()),
            float(k[under].mean()) if under.any() else nan,
            vp,
        ],
        dtype=np.float32,
    )


def _ground_speed(flow: np.ndarray, y_ref: int) -> np.ndarray:
    h, w = flow.shape[:2]
    band = flow[max(0, y_ref - int(0.12 * h)) : y_ref, int(0.35 * w) : int(0.65 * w)]
    mag = np.sqrt(band[..., 0] ** 2 + band[..., 1] ** 2)
    return np.array(
        [np.median(mag), np.percentile(mag, 75), np.median(band[..., 0])], dtype=np.float32
    )


def _aggregate(stats: np.ndarray) -> np.ndarray:
    import warnings

    per_win = max(1, int(round(WIN * FPS)))
    n_win = int(np.ceil(len(stats) / per_win))
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for k in range(n_win):
            s = stats[k * per_win : (k + 1) * per_win]
            out.append(
                np.concatenate(
                    [np.nanmean(s, 0), np.nanstd(s, 0), np.nanmin(s, 0), np.nanmax(s, 0)]
                )
            )
    return np.stack(out).astype(np.float32)


def clip_features(path: Path, version: int = 2) -> tuple[np.ndarray, float]:
    import cv2

    frames, _, info = load_frames(path, FPS, SIZE)
    grey = [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    y_ref = road_bottom(grey) if abs(version) >= 3 else 0
    stats = []
    for a, b in zip(grey[:-1], grey[1:]):
        fl = dis.calc(a, b, None)
        parts = [] if version < 0 else [_frame_stats(fl), _lead_stats(fl), _lane_stats(b)]
        if abs(version) >= 3:
            parts += [_lane_track(b, y_ref), _ground_speed(fl, y_ref)]
        stats.append(np.concatenate(parts))
    n = N_FRAME_STATS[version]
    stats = np.stack(stats) if stats else np.zeros((1, n), np.float32)
    return _aggregate(stats), info.duration_s


N_FRAME_STATS = {2: 12 + 3 + 8, 3: 12 + 3 + 8 + 7 + 3, -3: 7 + 3}


def merge_v3(F2: np.ndarray, Fx: np.ndarray) -> np.ndarray:
    a, b = F2.shape[1] // 4, Fx.shape[1] // 4
    n = min(len(F2), len(Fx))
    return np.concatenate(
        [
            np.concatenate([F2[:n, i * a : (i + 1) * a], Fx[:n, i * b : (i + 1) * b]], 1)
            for i in range(4)
        ],
        1,
    )


def with_context(F: np.ndarray, k: int = CONTEXT) -> np.ndarray:
    pad = np.pad(F, ((k, k), (0, 0)), mode="edge")
    m = F.shape[1] // 4
    slope = [
        pad[k + d : k + d + len(F), :m] - pad[k - d : k - d + len(F), :m]
        for d in (1, 2, 4)
        if d <= k
    ]
    return np.concatenate([pad[i : i + len(F)] for i in range(2 * k + 1)] + slope, axis=1)


def window_labels(clip, n_win: int) -> dict[str, np.ndarray]:
    lab = {fam: np.zeros(n_win, dtype=np.int8) for fam in FAMILIES}
    for a in clip.ego_actions:
        fam = family_of(a.type)
        if fam is None:
            continue
        s, e = a.iv
        i0, i1 = int(np.floor(s / WIN)), int(np.ceil(e / WIN))
        lab[fam][max(0, i0) : min(n_win, max(i1, i0 + 1))] = 1
    return lab


def _feature_job(args: tuple[Path, Path, int]) -> str:
    import cv2

    cv2.setNumThreads(1)
    p, dst, version = args
    F, dur = clip_features(p, version)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, F=F, duration=dur)
    tmp.replace(dst)
    return p.stem


def cmd_features(out: Path, limit: int | None, workers: int = 1, version: int = 2) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from avcsr.paths import VIDEOS

    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(VIDEOS.glob("*.mp4"))[:limit]
    todo = [
        (p, out / f"{p.stem}.npz", version) for p in paths if not (out / f"{p.stem}.npz").exists()
    ]
    print(f"{len(todo)} of {len(paths)} clips to do, {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(_feature_job, todo, chunksize=1), 1):
            if i % 50 == 0 or i == len(todo):
                per_clip = (time.time() - t0) / i
                eta = per_clip * (len(todo) - i) / 60
                print(
                    f"[{i}/{len(todo)}] {per_clip:.2f} s/clip wall, eta {eta:.0f} min",
                    flush=True,
                )


def _dataset(feats: Path, clip_ids: set[str], clips: dict):
    X, Y = [], {f: [] for f in FAMILIES}
    for cid in sorted(clip_ids):
        f = feats / f"{cid}.npz"
        if not f.exists() or cid not in clips:
            continue
        F = np.load(f)["F"]
        Xc = with_context(F)
        lab = window_labels(clips[cid], len(F))
        X.append(Xc)
        for fam in FAMILIES:
            Y[fam].append(lab[fam])
    return np.concatenate(X), {k: np.concatenate(v) for k, v in Y.items()}


def cmd_train(
    feats: Path,
    out: Path,
    all_clips: bool = False,
    fuse_families: str | None = None,
    version: int = 2,
) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier

    from avcsr.data.splits import train_clips
    from avcsr.engine.model import load_corpus_clips
    from avcsr.paths import ANNOTATIONS

    clips = load_corpus_clips(ANNOTATIONS)
    X, Y = _dataset(feats, set(clips) if all_clips else train_clips(0), clips)
    models = {}
    keep = set(fuse_families.split(",")) if fuse_families else set(FAMILIES)
    for fam, y in Y.items():
        if y.sum() < 20 or fam not in keep:
            continue
        m = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced"
        )
        models[fam] = m.fit(X, y)
        print(f"{fam}: {int(y.sum())} positive windows of {len(y)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "models": models,
        "win": WIN,
        "context": CONTEXT,
        "fps": FPS,
        "size": SIZE,
        "all_clips": all_clips,
        "feat_version": version,
    }
    if fuse_families:
        meta["fuse_families"] = fuse_families.split(",")
    out.write_bytes(pickle.dumps(meta))


def clip_scores(model: dict, F: np.ndarray) -> dict[str, np.ndarray]:
    Xc = with_context(F, model["context"])
    return {fam: m.predict_proba(Xc)[:, 1] for fam, m in model["models"].items()}


def cmd_eval(feats: Path, model_path: Path) -> None:
    from avcsr.data.splits import holdout
    from avcsr.engine.model import load_corpus_clips
    from avcsr.paths import ANNOTATIONS

    clips = load_corpus_clips(ANNOTATIONS)
    model = pickle.loads(model_path.read_bytes())
    per = {fam: ([], []) for fam in model["models"]}
    for cid in sorted(holdout(0)):
        f = feats / f"{cid}.npz"
        if not f.exists():
            continue
        F = np.load(f)["F"]
        sc = clip_scores(model, F)
        present = {family_of(a.type) for a in clips[cid].ego_actions}
        for fam, curve in sc.items():
            per[fam][0].append(float(curve.max()))
            per[fam][1].append(int(fam in present))
    res = {fam: binary_metrics(p, y) for fam, (p, y) in per.items()}
    print(json.dumps(res, indent=1))


def cmd_merge(feats: Path, extra: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    merged = 0
    for path in sorted(feats.glob("*.npz")):
        additions = extra / path.name
        if additions.exists():
            base = np.load(path)
            features = merge_v3(base["F"], np.load(additions)["F"])
            np.savez_compressed(out / path.name, F=features, duration=base["duration"])
            merged += 1
    print(f"merged {merged} clips -> {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Optical-flow ego-motion head.")
    ap.add_argument("cmd", choices=["features", "train", "eval", "merge"])
    ap.add_argument("--feats", type=Path, default=Path("outputs/egoflow/feats"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=Path("outputs/egoflow/model.pkl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--version", type=int, default=2, help="2, 3, or -3 = only the v3 additions")
    ap.add_argument("--extra", type=Path, default=None, help="merge: version -3 feature dir")
    ap.add_argument("--all-clips", action="store_true", help="train on every annotated clip")
    ap.add_argument("--fuse-families", default=None, help="families the container fuses")
    args = ap.parse_args(argv)
    if args.cmd == "features":
        cmd_features(args.out or args.feats, args.limit, args.workers, args.version)
    elif args.cmd == "train":
        cmd_train(
            args.feats,
            args.out or args.model,
            args.all_clips,
            args.fuse_families,
            args.version,
        )
    elif args.cmd == "merge":
        cmd_merge(args.feats, args.extra, args.out)
    else:
        cmd_eval(args.feats, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
