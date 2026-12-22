from __future__ import annotations

import importlib
import sys
from types import ModuleType

from avcsr.paths import SELF_EVAL_KIT


def _import_from_self_eval_kit(name: str) -> ModuleType:
    folder = str(SELF_EVAL_KIT)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(name)


def self_eval_metrics() -> ModuleType:
    return _import_from_self_eval_kit("metrics")


def self_eval_task() -> ModuleType:
    return _import_from_self_eval_kit("cascade_task")
