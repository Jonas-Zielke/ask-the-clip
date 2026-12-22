from __future__ import annotations

import json

from conftest import requires_data

from avcsr.data.cascade_corpus import load_corpus
from avcsr.data.queries import group_families, load_queries, qrels_of
from avcsr.data.splits import FOLDS_PATH, holdout, load_folds, make_folds, train_clips
from avcsr.eval.metrics import evaluate_run
from avcsr.rank.predictions import clean_ranking, write_predictions


@requires_data
def test_corpus_size():
    assert len(load_corpus()) == 2066


@requires_data
def test_query_families():
    train, val = load_queries("train"), load_queries("val")
    assert (len(train), len(group_families(train))) == (7454, 711)
    assert (len(val), len(group_families(val))) == (3108, 298)
    assert not ({q.text for q in train} & {q.text for q in val})
    assert min(len(q.matches) for q in train + val) >= 3


@requires_data
def test_folds_are_reproducible_and_disjoint():
    assert FOLDS_PATH.exists(), "run `avcsr make-splits` first"
    stored = load_folds()
    assert stored["folds"] == make_folds()["folds"]
    folds = [set(f) for f in stored["folds"]]
    assert [len(f) for f in folds] == [500, 500, 500]
    assert not (folds[0] & folds[1] or folds[0] & folds[2] or folds[1] & folds[2])
    assert len(train_clips(0)) == 2066 - 500


@requires_data
def test_perfect_oracle_is_one_on_holdout():
    items = load_queries("val")
    held_out = holdout(0)
    run = {it.query_id: sorted(it.matches & held_out) for it in items}
    qrels = {q: r for q, r in qrels_of(items, held_out).items() if r}
    result = evaluate_run(run, qrels)
    assert abs(result["average_r_precision"] - 1.0) < 1e-9
    assert abs(result["map"] - 1.0) < 1e-9


def test_predictions_writer_contract(tmp_path):
    known = {"a", "b", "c"}
    assert clean_ranking(["b", "b", "zzz", "a"], known, top_k=5) == ["b", "a"]
    path = tmp_path / "predictions.jsonl"
    written = write_predictions(
        {"q1": ["b", "a", "b"]}, path, query_ids=["q1", "q2"], known_video_ids=known
    )
    assert written == 2
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"query_id": "q1", "video_ids": ["b", "a"]},
        {"query_id": "q2", "video_ids": []},
    ]
