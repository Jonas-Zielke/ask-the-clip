from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from avcsr.rank.predictions import write_predictions
from avcsr.rank.scores import rank_matrix


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_size(prefix: str, width: int, height: int) -> tuple[int, int]:
    return _env_int(f"{prefix}_W", width), _env_int(f"{prefix}_H", height)


@dataclass(frozen=True)
class Settings:
    input_dir: Path
    output_dir: Path
    top_k: int
    budget_s: float
    hard_s: float
    abs_s: float
    embed_fps: float
    embed_size: tuple[int, int]
    embed_model: str
    vlm_fps: float
    vlm_size: tuple[int, int]
    vlm_model: str
    adapters: tuple[str, ...]
    weights: str
    reps: int
    chunk: int
    pilot: int
    stages: frozenset[str]
    ego_model: str
    ego_workers: int

    @classmethod
    def from_env(cls) -> Settings:
        adapter = os.environ.get("AVCSR_ADAPTER", "/opt/app/adapters/verifier")
        adapters = os.environ.get("AVCSR_ADAPTERS", adapter).split(",")
        return cls(
            input_dir=Path(os.environ.get("INPUT_DIR", "/input")),
            output_dir=Path(os.environ.get("OUTPUT_DIR", "/output")),
            top_k=_env_int("TOP_K", 100),
            budget_s=_env_float("AVCSR_BUDGET_S", 3.25 * 3600),
            hard_s=_env_float("AVCSR_HARD_S", 4.25 * 3600),
            abs_s=_env_float("AVCSR_ABS_S", 5.0 * 3600),
            embed_fps=_env_float("AVCSR_EMBED_FPS", 2),
            embed_size=_env_size("AVCSR_EMBED", 448, 256),
            embed_model=os.environ.get("AVCSR_EMBED_MODEL", ""),
            vlm_fps=_env_float("AVCSR_VLM_FPS", 2),
            vlm_size=_env_size("AVCSR_VLM", 640, 352),
            vlm_model=os.environ.get("AVCSR_VLM", "Qwen/Qwen3-VL-4B-Instruct"),
            adapters=tuple(a for a in adapters if a),
            weights=os.environ.get("AVCSR_WEIGHTS", "/opt/app/fusion_weights.json"),
            reps=_env_int("AVCSR_REPS", 2),
            chunk=_env_int("AVCSR_CHUNK", 64),
            pilot=_env_int("AVCSR_PILOT", 10),
            stages=frozenset(os.environ.get("AVCSR_STAGES", "dense,verifier,ego").split(",")),
            ego_model=os.environ.get("AVCSR_EGO_MODEL", "/opt/app/ego/model.pkl"),
            ego_workers=_env_int("AVCSR_EGO_WORKERS", 0),
        )


def _process_start_epoch() -> float:
    try:
        if os.environ.get("AVCSR_T0"):
            return float(os.environ["AVCSR_T0"])
        stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1]
        ticks = int(stat.split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return time.time() - (uptime - ticks / os.sysconf("SC_CLK_TCK"))
    except Exception:
        return time.time()


def container_start() -> float:
    started = min(time.time(), _process_start_epoch())
    os.environ["AVCSR_T0"] = repr(started)
    return started


@dataclass
class Context:
    settings: Settings = field(default_factory=Settings.from_env)
    started: float = field(default_factory=container_start)
    timings: dict[str, float] = field(default_factory=dict)

    def elapsed(self) -> float:
        return time.time() - self.started

    def log(self, message: str) -> None:
        line = f"[{self.elapsed():8.1f}s] {message}"
        print(line, flush=True)
        try:
            self.settings.output_dir.mkdir(parents=True, exist_ok=True)
            with (self.settings.output_dir / "run_log.txt").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def write(
        self, run: dict[str, list[str]], query_ids: list[str], known: set[str], tag: str = ""
    ) -> None:
        write_predictions(
            run,
            self.settings.output_dir / "predictions.jsonl",
            query_ids=query_ids,
            known_video_ids=known,
            top_k=self.settings.top_k,
        )
        if tag:
            self.log(f"predictions written ({tag})")

    def write_scores(self, scores, query_ids: list[str], video_ids: list[str], tag: str) -> None:
        run = rank_matrix(scores, query_ids, video_ids, top_k=self.settings.top_k)
        self.write(run, query_ids, set(video_ids), tag)
