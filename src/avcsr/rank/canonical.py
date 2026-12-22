from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from avcsr.data.queries import load_queries
from avcsr.jsonl import read_jsonl, write_jsonl
from avcsr.parser.lexicon import normalize
from avcsr.parser.rules import parse_query
from avcsr.rank.scores import logit


@dataclass
class Group:
    key: str
    qids: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    parsed: bool = True

    def reps(self, n: int) -> list[str]:
        unique = sorted(set(self.texts), key=lambda t: (len(t), t))
        if n <= 1 or len(unique) == 1:
            return unique[:1]
        shortest_longest_rest = [unique[0], unique[-1], *unique[1:-1]]
        return shortest_longest_rest[:n]


def group_queries(queries: list[tuple[str, str]]) -> list[Group]:
    groups: dict[str, Group] = {}
    for query_id, text in queries:
        expr = parse_query(text).expr
        key = expr.label() if expr is not None else "text:" + normalize(text)
        group = groups.setdefault(key, Group(key, parsed=expr is not None))
        group.qids.append(query_id)
        group.texts.append(text)
    return list(groups.values())


def pool_rows(groups: list[Group], rows: list[dict], *, reps: int) -> list[dict]:
    by_text: dict[str, dict[str, float]] = {}
    for row in rows:
        by_text.setdefault(row["query"], {})[row["clip_id"]] = float(row["p_yes"])
    pooled: list[dict] = []
    for group in groups:
        scored = [by_text[t] for t in group.reps(reps) if t in by_text]
        if not scored:
            continue
        for clip_id in sorted(set().union(*scored)):
            logits = [float(logit(s[clip_id])) for s in scored if clip_id in s]
            p_yes = round(1 / (1 + math.exp(-sum(logits) / len(logits))), 5)
            pooled += [{"query_id": q, "clip_id": clip_id, "p_yes": p_yes} for q in group.qids]
    return pooled


def _stats(split: str, groups: list[Group], reps: int) -> dict:
    family_of = {it.query_id: it.family for it in load_queries(split)}
    return {
        "queries": len(family_of),
        "groups": len(groups),
        "unparsed_groups": sum(not g.parsed for g in groups),
        "groups_mixing_families": sum(len({family_of[q] for q in g.qids}) > 1 for g in groups),
        "families": len(set(family_of.values())),
        f"texts_at_reps_{reps}": sum(len(g.reps(reps)) for g in groups),
    }


def _representatives(groups: list[Group], reps: int):
    for group in groups:
        for text in group.reps(reps):
            query_id = group.qids[group.texts.index(text)]
            yield {"query_id": query_id, "text": text, "group": group.key}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Group paraphrased queries by their parsed form.")
    ap.add_argument("cmd", choices=["texts", "pool", "stats"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--matrix", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    groups = group_queries([(it.query_id, it.text) for it in load_queries(args.split)])

    if args.cmd == "stats" or args.out is None:
        print(json.dumps(_stats(args.split, groups, args.reps)))
    elif args.cmd == "texts":
        rows = list(_representatives(groups, args.reps))
        write_jsonl(args.out, rows)
        print(f"{args.out}: {len(rows)} texts for {len(groups)} groups")
    else:
        pooled = pool_rows(groups, read_jsonl(args.matrix), reps=args.reps)
        write_jsonl(args.out, pooled)
        n_queries = len({r["query_id"] for r in pooled})
        print(f"{args.out}: {len(pooled)} rows for {n_queries} query_ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
