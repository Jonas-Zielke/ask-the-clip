from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from avcsr.devkit import self_eval_task
from avcsr.paths import CASCADE_ROOT

SPLIT_NAME = "cascade-v1.0"


@dataclass(frozen=True)
class QueryItem:
    query_id: str
    text: str
    matches: frozenset[str]

    @property
    def family(self) -> frozenset[str]:
        return self.matches


def load_queries(
    split: str, *, split_name: str = SPLIT_NAME, dataset_root: Path = CASCADE_ROOT
) -> list[QueryItem]:
    task = self_eval_task()
    entry = task.get_split_entry(dataset_root, split_name)
    files = entry.get(split)
    if not files:
        raise ValueError(f"split {split!r} not in {split_name!r}")
    rows, qrels = task.load_queries_and_qrels(dataset_root, split_name, split, files)
    return [QueryItem(r.query_id, r.text, frozenset(qrels[r.query_id])) for r in rows]


def group_families(items: list[QueryItem]) -> dict[frozenset[str], list[QueryItem]]:
    fams: dict[frozenset[str], list[QueryItem]] = {}
    for it in items:
        fams.setdefault(it.family, []).append(it)
    return fams


def qrels_of(items: list[QueryItem], corpus: set[str] | None = None) -> dict[str, set[str]]:
    if corpus is None:
        return {it.query_id: set(it.matches) for it in items}
    return {it.query_id: set(it.matches) & corpus for it in items}
