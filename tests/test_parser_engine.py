from __future__ import annotations

import pytest
from conftest import requires_data

from avcsr.engine.evaluate import DEFAULT, Semantics, evaluate
from avcsr.engine.model import load_corpus_clips
from avcsr.parser.coverage import verify_split
from avcsr.parser.rules import parse_query
from avcsr.paths import ANNOTATIONS

PEOPLE = (
    "Pedestrian|Pedestrian (Adult)|Pedestrian (Kid/Teen)|Pedestrian (Officer)|Pedestrian (Other)"
    "|Pedestrian (Personnel)|Pedestrian (Stroller)|Pedestrian (oxd:Wheelchair)"
)


@pytest.mark.parametrize(
    "query, expected",
    [
        (
            "While a flashing green traffic light is active, a bus changes lanes.",
            "while(agent[PublicBus] action act=oxd:ChangeLane, "
            "light[any] light light=color=Green,modulation=Flashing)",
        ),
        (
            "Because a person runs, the ego vehicle yields.",
            f"because(ego[any] action act=fst:Yield, agent[{PEOPLE}] action act=oxd:Run)",
        ),
        (
            "The ego vehicle parks, and later the ego vehicle reverses.",
            "then(ego[any] action act=fst:Park, ego[any] action act=fst:Reverse)",
        ),
        (
            "Here, a truck turns.",
            "exists(agent[Heavy-duty vehicle|oxd:Truck] action "
            "act=fst:MakeAUTurn|oxd:MakeALeftTurn|oxd:MakeARightTurn)",
        ),
        (
            "The ego vehicle slows down within 4 seconds of when a motorcycle overtakes.",
            "then<=4.0s(agent[oxd:Motorcycle] action act=oxd:Overtake, "
            "ego[any] action act=oxd:Decelerate)",
        ),
    ],
)
def test_parse_labels(query, expected):
    parsed = parse_query(query)
    assert parsed.expr is not None, parsed.reason
    assert parsed.expr.label() == expected


def test_word_order_keeps_the_operator():
    first = parse_query("The ego vehicle reverses while a truck is visible.").expr
    second = parse_query("While a truck is visible, the ego vehicle reverses.").expr
    assert first.label() == second.label()


def test_engine_on_synthetic_clip(clip):
    def holds(query):
        return bool(evaluate(parse_query(query).expr, clip))

    assert holds("The ego vehicle stops because a traffic light shows red.")
    assert holds("A flashing yellow right-arrow signal is active.")
    assert holds("A car stops or is stopped but is not parked while a traffic light shows red.")
    assert not holds("A person jaywalks.")


def test_engine_overlap_and_sequence_semantics(clip):
    stop_at_red = parse_query("The ego vehicle stops while a traffic light shows red.").expr
    assert not evaluate(stop_at_red, clip, Semantics(overlap="strict"))
    assert not evaluate(stop_at_red, clip, Semantics(overlap="closed"))
    drive_then_stop = parse_query(
        "The ego vehicle drives in its lane, and later the ego vehicle stops."
    ).expr
    assert evaluate(drive_then_stop, clip, Semantics(then_mode="gap"))
    assert evaluate(drive_then_stop, clip, Semantics(then_mode="devkit"))
    assert not evaluate(drive_then_stop, clip, Semantics(then_mode="gap_strict"))


@requires_data
def test_symbolic_quality_floor():
    result, _ = verify_split("val", load_corpus_clips(ANNOTATIONS), DEFAULT, quiet=True)
    assert result["parsed_frac"] >= 0.97
    assert result["mean_jaccard_parsed"] >= 0.78
    assert result["symbolic_rprec_parsed"] >= 0.80
