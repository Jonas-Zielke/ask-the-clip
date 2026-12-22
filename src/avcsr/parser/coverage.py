from __future__ import annotations

import argparse
import collections
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from avcsr.data.queries import group_families, load_queries
from avcsr.engine.evaluate import DEFAULT, Semantics, matching_clips
from avcsr.engine.model import Clip, load_corpus_clips
from avcsr.parser.ir import Expr
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS, OUTPUTS


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


@dataclass
class Tally:
    parsed: int = 0
    exact: int = 0
    jaccard90: int = 0
    jaccard: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    rprec: float = 0.0
    depth_total: collections.Counter = field(default_factory=collections.Counter)
    depth_exact: collections.Counter = field(default_factory=collections.Counter)

    def add(self, expr: Expr, predicted: set[str], truth: set[str]) -> float:
        score = jaccard(predicted, truth)
        hits = len(predicted & truth)
        relevant = len(truth)
        self.parsed += 1
        self.jaccard += score
        self.jaccard90 += score >= 0.9
        self.precision += hits / len(predicted) if predicted else 0.0
        self.recall += hits / relevant
        if predicted:
            self.rprec += hits * min(1.0, relevant / len(predicted)) / relevant
        self.depth_total[expr.depth()] += 1
        if predicted == truth:
            self.exact += 1
            self.depth_exact[expr.depth()] += 1
        return score

    def summary(self, n_queries: int) -> dict:
        parsed = max(1, self.parsed)
        return {
            "parsed": self.parsed,
            "parsed_frac": round(self.parsed / n_queries, 4),
            "exact": self.exact,
            "exact_frac_all": round(self.exact / n_queries, 4),
            "exact_frac_parsed": round(self.exact / parsed, 4),
            "jaccard90_frac_all": round(self.jaccard90 / n_queries, 4),
            "mean_jaccard_parsed": round(self.jaccard / parsed, 4),
            "mean_precision_parsed": round(self.precision / parsed, 4),
            "mean_recall_parsed": round(self.recall / parsed, 4),
            "symbolic_rprec_all": round(self.rprec / n_queries, 4),
            "symbolic_rprec_parsed": round(self.rprec / parsed, 4),
            "exact_by_depth": {
                str(depth): f"{self.depth_exact[depth]}/{total}"
                for depth, total in sorted(self.depth_total.items())
            },
        }


def verify_split(
    split: str, clips: dict[str, Clip], sem: Semantics, *, quiet: bool = False
) -> tuple[dict, list[dict]]:
    items = load_queries(split)
    families = group_families(items)
    started = time.time()
    cache: dict[str, set[str]] = {}
    clip_list = list(clips.values())
    tally = Tally()
    failures: list[dict] = []
    unparsed: collections.Counter[str] = collections.Counter()
    families_all_exact = families_any_exact = 0

    for matches, queries in families.items():
        truth = set(matches)
        exact_in_family = 0
        for query in queries:
            parsed = parse_query(query.text)
            base = {"split": split, "query": query.text}
            if parsed.expr is None:
                unparsed[parsed.reason or "?"] += 1
                failures.append(
                    base
                    | {
                        "status": "unparsed",
                        "reason": parsed.reason,
                        "clauses": list(parsed.clauses),
                        "n_gt": len(truth),
                    }
                )
                continue
            label = parsed.expr.label()
            if label not in cache:
                cache[label] = matching_clips(parsed.expr, clip_list, sem)
            predicted = cache[label]
            score = tally.add(parsed.expr, predicted, truth)
            if predicted == truth:
                exact_in_family += 1
                continue
            failures.append(
                base
                | {
                    "status": "mismatch",
                    "ir": label,
                    "n_gt": len(truth),
                    "n_pred": len(predicted),
                    "jaccard": round(score, 3),
                    "missing": len(truth - predicted),
                    "extra": len(predicted - truth),
                }
            )
        families_all_exact += exact_in_family == len(queries)
        families_any_exact += exact_in_family > 0

    result = {
        "split": split,
        "queries": len(items),
        "families": len(families),
        **tally.summary(len(items)),
        "families_all_exact": families_all_exact,
        "families_any_exact": families_any_exact,
        "unparsed_reasons": dict(unparsed.most_common()),
        "seconds": round(time.time() - started, 1),
        "distinct_exprs": len(cache),
    }
    if not quiet:
        print(json.dumps({k: v for k, v in result.items() if k != "unparsed_reasons"}))
        print("unparsed reasons:", result["unparsed_reasons"])
    return result, failures


def _override(sem: Semantics, assignment: str) -> Semantics:
    key, text = assignment.split("=", 1)
    current = getattr(sem, key)
    value: object = text
    if isinstance(current, bool) or text in ("true", "false"):
        value = text == "true"
    elif text == "none":
        value = None
    elif isinstance(current, float) or (current is None and key.endswith("_k")):
        value = float(text)
    return replace(sem, **{key: value})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the rule parser against the match sets.")
    ap.add_argument("--split", default="train", choices=["train", "val", "both"])
    ap.add_argument("--sem", nargs="*", default=[], help="semantics overrides key=value")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "parser_coverage")
    args = ap.parse_args(argv)
    sem = DEFAULT
    for assignment in args.sem:
        sem = _override(sem, assignment)
    print("semantics:", sem)
    clips = load_corpus_clips(ANNOTATIONS)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"] if args.split == "both" else [args.split]:
        result, failures = verify_split(split, clips, sem)
        failure_path = args.out / f"fails.{split}.jsonl"
        failure_path.write_text("\n".join(json.dumps(f) for f in failures), encoding="utf-8")
        (args.out / f"report.{split}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        print(f"-> {len(failures)} failures written to {failure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
