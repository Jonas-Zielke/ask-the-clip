from __future__ import annotations

import json
import random

import numpy as np
import pytest
from conftest import requires_data

from avcsr.data.queries import QueryItem
from avcsr.engine.model import load_corpus_clips
from avcsr.eval.classification import binary_metrics
from avcsr.paths import ANNOTATIONS
from avcsr.perception.sft_dataset import blockdiag_layout, verify_samples
from avcsr.perception.timeline_format import format_timeline, parse_timeline
from avcsr.perception.vlm_io import SpecialIds, assistant_label_mask, verify_messages
from avcsr.rank.canonical import group_queries, pool_rows
from avcsr.rank.fusion import fuse, rprec, tune, verifier_scores
from avcsr.rank.scores import rank_matrix, zscore_rows


def test_verify_samples_mix_and_coverage():
    rows = [
        {"clip_id": f"c{c}", "query": f"q{i}", "label": int(i < 6)}
        for c in range(3)
        for i in range(30)
    ]
    samples = verify_samples(rows, turns=12, pos_frac=0.4, rng=random.Random(0))
    assert all(1 <= len(s["queries"]) <= 12 for s in samples)
    pairs = [(s["clip_id"], q, y) for s in samples for q, y in zip(s["queries"], s["labels"])]
    negatives = [(clip_id, q) for clip_id, q, y in pairs if y == 0]
    assert len(negatives) == len(set(negatives)) == 3 * 24
    assert all(any(s["labels"]) for s in samples)
    assert 0.3 < sum(y for *_, y in pairs) / len(pairs) < 0.5


def test_assistant_label_mask_marks_answers_only():
    special = SpecialIds(im_start=1, im_end=2, assistant=3, newline=4)
    ids = [1, 9, 9, 2, 4, 1, 8, 9, 9, 2, 4, 1, 3, 4, 77, 2, 4, 1, 8, 9, 2, 4, 1, 3, 4, 78, 2]
    mask = assistant_label_mask(ids, special)
    assert [ids[i] for i in range(len(ids)) if mask[i]] == [77, 2, 78, 2]


def test_first_turn_is_the_single_turn_prompt():
    conversation = verify_messages(["q1", "q2"], ["yes", "no"])
    assert conversation[:2] == verify_messages(["q1"])
    assert conversation[2]["role"] == "assistant"


def test_fusion_tuning_drops_the_noise_signal():
    rng = np.random.default_rng(0)
    qids = [f"q{i}" for i in range(20)]
    cids = [f"c{j}" for j in range(50)]
    qrels = {q: set(rng.choice(cids, size=5, replace=False).tolist()) for q in qids}
    truth = np.array([[float(c in qrels[q]) for c in cids] for q in qids])
    good = truth + 0.3 * rng.standard_normal(truth.shape)
    signals = {"good": zscore_rows(good), "noise": zscore_rows(rng.standard_normal(truth.shape))}
    equal = {"good": 1.0, "noise": 1.0}
    alone = rprec(good, qids, cids, qrels)
    assert alone > 0.8
    assert rprec(fuse(signals, equal), qids, cids, qrels) < alone
    weights, best = tune(signals, qids, cids, qrels, init=equal)
    assert weights["noise"] < 1.0 and best >= alone - 1e-9
    run = rank_matrix(good, qids, cids, top_k=7)
    assert all(len(ranking) == 7 for ranking in run.values())


def test_binary_metrics():
    metrics = binary_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert metrics["acc"] == 1.0 and metrics["auc"] == 1.0 and metrics["pos_rate"] == 0.5


def test_timeline_text_round_trip(clip):
    text = format_timeline(clip)
    assert format_timeline(parse_timeline(text, duration=clip.duration)) == text


@requires_data
def test_timeline_round_trip_keeps_query_results():
    from avcsr.data.splits import holdout
    from avcsr.perception.timeline_eval import evaluate_predictions

    truth = load_corpus_clips(ANNOTATIONS)
    clip_ids = sorted(holdout(0))[:4]
    result = evaluate_predictions({c: format_timeline(truth[c]) for c in clip_ids}, truth)
    assert result["families"]["fp"] == 0 and result["families"]["fn"] == 0


def test_verifier_scores_cover_the_whole_family(tmp_path):
    family = frozenset({"c1", "c2"})
    items = [
        QueryItem("q1", "text A", family),
        QueryItem("q2", "paraphrase of A", family),
        QueryItem("q3", "text B", frozenset({"c3"})),
    ]
    rows = [
        {"query_id": "q1", "query": "text A", "clip_id": "c1", "p_yes": 0.9},
        {"query_id": "q3", "query": "text B", "clip_id": "c1", "p_yes": 0.2},
    ]
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    scores = verifier_scores(path, items, ["c1", "c2"], default=0.0)
    assert scores[0, 0] == scores[1, 0] == pytest.approx(0.9)
    assert scores[2, 0] == pytest.approx(0.2) and scores[0, 1] == 0.0


def test_blockdiag_layout_matches_inference_mask():
    torch = pytest.importorskip("torch")
    mask, offsets, last = blockdiag_layout(3, [2, 3])
    assert mask.shape == (8, 8)
    assert torch.equal(mask[:3, :3], torch.ones(3, 3, dtype=torch.bool).tril())
    assert not mask[:3, 3:].any()
    assert mask[3:, :3].all()
    assert mask[4, 3] and not mask[3, 4]
    assert not mask[5, 3] and not mask[5, 4]
    assert mask[7, 5] and mask[7, 6] and mask[7, 7]
    assert offsets.tolist() == [0, 1, 0, 1, 2]
    assert last.tolist() == [4, 7]


def test_queries_group_by_meaning():
    queries = [
        ("q1", "The ego vehicle yields while a bus stops."),
        ("q2", "While a bus stops, the ego vehicle yields."),
        ("q3", "The ego vehicle reverses."),
        ("q4", "Something the parser cannot read at all."),
    ]
    groups = group_queries(queries)
    assert [g.qids for g in groups] == [["q1", "q2"], ["q3"], ["q4"]]
    assert not groups[2].parsed
    probabilities = (0.9, 0.5, 0.2)
    rows = [
        {"query": text, "clip_id": "c", "p_yes": p} for (_, text), p in zip(queries, probabilities)
    ]
    pooled = {r["query_id"]: r["p_yes"] for r in pool_rows(groups, rows, reps=2)}
    assert pooled["q1"] == pooled["q2"] and 0.5 < pooled["q1"] < 0.9
    assert abs(pooled["q3"] - 0.2) < 1e-4 and "q4" not in pooled
