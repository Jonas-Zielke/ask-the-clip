from __future__ import annotations

import argparse
import collections
import json
import random
import re
import time
from collections.abc import Callable
from pathlib import Path

from avcsr.data.queries import group_families, load_queries
from avcsr.data.splits import holdout, train_clips
from avcsr.engine.evaluate import DEFAULT, matching_clips
from avcsr.engine.model import load_corpus_clips
from avcsr.jsonl import read_jsonl, write_jsonl
from avcsr.parser.ir import Expr
from avcsr.parser.lexicon import infinitive_to_present
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS, OUTPUTS

SEED = 20261010

_SWAPS: list[tuple[str, str, str]] = [
    ("dir", "left", "right"),
    ("light", "red", "green"),
    ("light", "yellow", "red"),
    ("light", "green", "yellow"),
    ("agent", "pedestrian", "cyclist"),
    ("agent", "car", "truck"),
    ("agent", "car", "pedestrian"),
    ("agent", "bus", "motorcycle"),
    ("agent", "person", "vehicle"),
    ("action", "stops", "yields"),
    ("action", "walks", "runs"),
    ("action", "stands", "walks"),
    ("action", "parks", "reverses"),
    ("action", "turns left", "changes to the left lane"),
    ("action", "turns right", "changes to the right lane"),
    ("action", "follows another road user", "overtakes another road user"),
    ("action", "slows down", "stops"),
]

_CONNECTIVES: list[tuple[str, str, str]] = [
    (r"\bwhile\b", "after", "op"),
    (r"\bwhile\b", "before", "op"),
    (r"\bat the same time as\b", "after", "op"),
    (r"\bbecause\b", "while", "op"),
    (r"\bbecause\b", "before", "op"),
    (r"\bafter\b", "before", "order"),
    (r"\bbefore\b", "after", "order"),
    (r",? (?:and )?then,? ", ", while ", "op"),
    (r",? so ", ", while ", "op"),
]


def _match_case(src: str, repl: str) -> str:
    return repl[:1].upper() + repl[1:] if src[:1].isupper() else repl


def swap_tokens(text: str, a: str, b: str) -> str:
    rx = re.compile(rf"\b({re.escape(a)}|{re.escape(b)})\b", re.IGNORECASE)
    return rx.sub(lambda m: _match_case(m.group(0), b if m.group(0).lower() == a else a), text)


def _drop_negation(text: str) -> str:
    rx = re.compile(r"\b(?:does not|doesn't|never) ([a-z]+)", re.IGNORECASE)
    return rx.sub(lambda m: infinitive_to_present(m.group(1).lower()), text, count=1)


def _shrink_gap(text: str) -> str:
    def f(m: re.Match) -> str:
        k = int(m.group(2))
        return f"{m.group(1)} {max(1, k // 3)} seconds" if k > 1 else m.group(0)

    return re.sub(
        r"\b(within|no more than|at most) (\d+) seconds?\b", f, text, count=1, flags=re.IGNORECASE
    )


def _replace_connective(text: str, pattern: str, replacement: str) -> str:
    def substitute(m: re.Match) -> str:
        if replacement.startswith(","):
            return replacement
        return _match_case(m.group(0).lstrip(" ,"), replacement)

    return re.sub(pattern, substitute, text, count=1, flags=re.IGNORECASE)


def edits(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for kind, a, b in _SWAPS:
        t = swap_tokens(text, a, b)
        if t != text:
            out.append((kind, t))
    for pattern, replacement, kind in _CONNECTIVES:
        t = _replace_connective(text, pattern, replacement)
        if t != text:
            out.append((kind, t))
    for kind, fn in (("neg", _drop_negation), ("gap", _shrink_gap)):
        t = fn(text)
        if t != text:
            out.append((kind, t))
    return out


def _label(text: str) -> tuple[str, Expr] | None:
    expr = parse_query(text).expr
    return (expr.label(), expr) if expr is not None else None


def _fragment_query(fragment: str) -> str:
    fragment = fragment.strip(" ,.")
    return fragment[:1].upper() + fragment[1:] + "."


def _reviewed_by_label(families: dict, pool: set[str]) -> dict[str, set[str]]:
    reviewed: dict[str, set[str]] = {}
    for matches, queries in families.items():
        for query in queries:
            if label := _label(query.text):
                reviewed.setdefault(label[0], set(matches) & pool)
    return reviewed


def _variants(queries: list, original: str, stats: collections.Counter) -> dict:
    variants: dict[str, tuple[str, list[str], Expr]] = {}
    for query in queries:
        for kind, text in edits(query.text):
            label = _label(text)
            if label is None:
                stats["edit_unparsed"] += 1
            elif label[0] == original:
                stats["edit_same_ir"] += 1
            else:
                variants.setdefault(label[0], (kind, [], label[1]))[1].append(text)
    return variants


def _round_robin(candidates: list[tuple], limit: int, rng: random.Random) -> list[tuple]:
    by_kind: dict[str, list] = collections.defaultdict(list)
    for candidate in candidates:
        by_kind[candidate[2]].append(candidate)
    for group in by_kind.values():
        rng.shuffle(group)
    picked: list[tuple] = []
    while len(picked) < limit and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < limit:
                picked.append(by_kind[kind].pop())
    return picked


def _atom_queries(expr: Expr) -> list[tuple[str, tuple[str, Expr]]]:
    found = []
    for atom in expr.atoms():
        if not atom.text:
            continue
        text = _fragment_query(atom.text)
        label = _label(text)
        if label and label[0] == Expr.atom(atom).label():
            found.append((text, label))
    return found[:2]


def _atom_rows(
    expr: Expr,
    family: int,
    pool: set[str],
    engine: Callable[[str, Expr], set[str]],
    per_atom: int,
    rng: random.Random,
) -> list[dict]:
    rows = []
    for text, (label, atom_expr) in _atom_queries(expr):
        satisfied = engine(label, atom_expr)
        half = per_atom // 2
        for target, clips in ((1, sorted(satisfied)), (0, sorted(pool - satisfied))):
            for clip_id in rng.sample(clips, min(half, len(clips))):
                rows.append(
                    {
                        "clip_id": clip_id,
                        "query": text,
                        "label": target,
                        "family": family,
                        "hard": False,
                        "source": "atom-engine",
                    }
                )
    return rows


def build(
    split: str,
    pool: set[str],
    clips: dict,
    *,
    per_family: int,
    atom_per_family: int,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    families = group_families(load_queries(split))
    pool_clips = [clips[c] for c in sorted(pool)]
    match_cache: dict[str, set[str]] = {}

    def engine(label: str, expr: Expr) -> set[str]:
        if label not in match_cache:
            match_cache[label] = matching_clips(expr, pool_clips, DEFAULT)
        return match_cache[label]

    reviewed = _reviewed_by_label(families, pool)
    rows: list[dict] = []
    stats: collections.Counter = collections.Counter()
    ordered = sorted(families.items(), key=lambda kv: sorted(kv[0])[0])
    for family, (matches, queries) in enumerate(ordered):
        positives = set(matches) & pool
        if not positives:
            continue
        original = _label(queries[0].text)
        if original is None:
            stats["unparsed_family"] += 1
            continue
        original_label, original_expr = original
        agreed = positives & engine(original_label, original_expr)

        candidates = []
        for label, (kind, texts, expr) in _variants(queries, original_label, stats).items():
            if label in reviewed:
                negatives, source = agreed - reviewed[label], "contrast-reviewed"
            else:
                negatives, source = agreed - engine(label, expr), "contrast-engine"
            candidates += [(c, rng.choice(texts), kind, source) for c in sorted(negatives)]

        for clip_id, text, kind, source in _round_robin(candidates, per_family, rng):
            rows.append(
                {
                    "clip_id": clip_id,
                    "query": text,
                    "label": 0,
                    "family": family,
                    "hard": True,
                    "source": source,
                    "edit": kind,
                }
            )
            stats[f"neg_{kind}"] += 1
            stats[source] += 1

        if atom_per_family > 0 and original_expr.op != "atom":
            atom_rows = _atom_rows(original_expr, family, pool, engine, atom_per_family, rng)
            for row in atom_rows:
                stats["atom_pos" if row["label"] else "atom_neg"] += 1
            rows += atom_rows
    rng.shuffle(rows)
    stats["families"] = len(families)
    stats["distinct_ir_evaluated"] = len(match_cache)
    return rows, dict(stats)


def _is_atom_row(row: dict) -> bool:
    return row.get("source", "").startswith("atom")


def merge(
    base: list[dict], extra: list[dict], *, atom_cap: float, rng: random.Random
) -> list[dict]:
    contrast = [r for r in extra if not _is_atom_row(r)]
    atoms = [r for r in extra if _is_atom_row(r)]
    max_atoms = int(atom_cap * (len(base) + len(contrast)) / (1 - atom_cap))
    rng.shuffle(atoms)
    merged = base + contrast + atoms[:max_atoms]
    rng.shuffle(merged)
    return merged


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build contrast negatives and one-atom questions.")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--per-family", type=int, default=40, help="contrast negatives per family")
    ap.add_argument("--atom-per-family", type=int, default=8, help="one-atom rows per atom")
    ap.add_argument("--atom-cap", type=float, default=0.15)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--merge-with", type=Path, default=None)
    ap.add_argument("--merged-out", type=Path, default=None)
    args = ap.parse_args(argv)
    rng = random.Random(SEED)
    started = time.time()
    clips = load_corpus_clips(ANNOTATIONS)
    pool = train_clips(args.fold) if args.split == "train" else holdout(args.fold)
    rows, stats = build(
        args.split,
        pool,
        clips,
        per_family=args.per_family,
        atom_per_family=args.atom_per_family,
        rng=rng,
    )
    name = "train" if args.split == "train" else "holdout"
    out = args.out or OUTPUTS / "sft" / f"verify.contrast.{name}.jsonl"
    write_jsonl(out, rows)
    print(json.dumps(stats))
    print(f"{out}: {len(rows)} rows in {time.time() - started:.0f}s")
    if args.merge_with:
        base = read_jsonl(args.merge_with)
        merged = merge(base, rows, atom_cap=args.atom_cap, rng=rng)
        merged_path = args.merged_out or args.merge_with.with_name(
            args.merge_with.stem + ".v2.jsonl"
        )
        write_jsonl(merged_path, merged)
        n_atom = sum(map(_is_atom_row, merged))
        print(
            f"{merged_path}: {len(merged)} rows ({len(base)} base, "
            f"{n_atom} atom = {n_atom / len(merged):.1%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
