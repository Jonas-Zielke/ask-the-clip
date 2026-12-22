from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from avcsr.data.queries import group_families, load_queries
from avcsr.engine.evaluate import DEFAULT, evaluate
from avcsr.engine.model import Clip, load_corpus_clips
from avcsr.jsonl import read_jsonl
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS
from avcsr.perception.timeline_format import parse_timeline


def _base_type(t: str) -> str:
    return t.split(" (")[0]


def entity_sets(c: Clip) -> dict[str, set]:
    return {
        "ego_action": {_base_type(a.type) for a in c.ego_actions},
        "ego_prop": {p.type for p in c.ego_props},
        "agent_type": {a.type for a in c.agents},
        "agent_action": {(a.type, _base_type(x.type)) for a in c.agents for x in a.actions},
        "agent_prop": {(a.type, p.type) for a in c.agents for p in a.props},
        "light": {(s.color, s.modulation) for s in c.lights},
        "object": {o.type for o in c.objects},
        "cond": {t for cd in c.conds for t in cd.types},
        "because": {(_base_type(a.type)) for a in c.ego_actions if a.because_of},
    }


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "p": round(p, 3), "r": round(r, 3), "f1": round(f, 3)}


def family_exprs(split: str = "val") -> list[tuple[str, object]]:
    out = []
    for qs in group_families(load_queries(split)).values():
        for q in qs:
            pr = parse_query(q.text)
            if pr.expr is not None:
                out.append((q.text, pr.expr))
                break
    return out


def _count_entities(truth: Clip, predicted: Clip, counts: Counter) -> None:
    expected, found = entity_sets(truth), entity_sets(predicted)
    for kind in expected:
        counts[(kind, "tp")] += len(expected[kind] & found[kind])
        counts[(kind, "fp")] += len(found[kind] - expected[kind])
        counts[(kind, "fn")] += len(expected[kind] - found[kind])


def _compare_families(truth: Clip, predicted: Clip, exprs: list[tuple[str, object]]) -> Counter:
    outcomes = Counter()
    for _, expr in exprs:
        expected = bool(evaluate(expr, truth, DEFAULT))
        found = bool(evaluate(expr, predicted, DEFAULT))
        outcomes["tp" if expected and found else "fp" if found else "fn" if expected else "tn"] += 1
    return outcomes


def evaluate_predictions(preds: dict[str, str], gt: dict[str, Clip], *, split: str = "val") -> dict:
    entities = Counter()
    families = Counter()
    per_clip = {}
    exprs = family_exprs(split)
    for clip_id, text in preds.items():
        truth = gt[clip_id]
        predicted = parse_timeline(text, clip_id=clip_id, duration=truth.duration)
        _count_entities(truth, predicted, entities)
        outcomes = _compare_families(truth, predicted, exprs)
        families.update(outcomes)
        per_clip[clip_id] = {
            "families": dict(outcomes),
            "n_agents_gt": len(truth.agents),
            "n_agents_pred": len(predicted.agents),
            "n_lights_gt": len(truth.lights),
            "n_lights_pred": len(predicted.lights),
        }
    kinds = sorted({kind for kind, _ in entities})
    return {
        "n_clips": len(preds),
        "entities": {
            k: prf(entities[(k, "tp")], entities[(k, "fp")], entities[(k, "fn")]) for k in kinds
        },
        "families": {
            **prf(families["tp"], families["fp"], families["fn"]),
            "tn": families["tn"],
            "n_families": len(exprs),
        },
        "per_clip": per_clip,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True, help="jsonl with clip_id,text")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    preds = {r["clip_id"]: r["text"] for r in read_jsonl(args.pred)}
    gt = load_corpus_clips(ANNOTATIONS)
    res = evaluate_predictions(preds, gt, split=args.split)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
