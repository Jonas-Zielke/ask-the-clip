from __future__ import annotations

import pytest

from avcsr.engine.model import Clip, from_annotation
from avcsr.paths import ANNOTATIONS

requires_data = pytest.mark.skipif(
    not ANNOTATIONS.exists(), reason="CASCADE annotations are not downloaded"
)


def _span(start: float, end: float) -> dict:
    return {"start_timestamp": start, "end_timestamp": end}


def _action(action_id: str, kind: str, start: float, end: float, *causes: str, key="type") -> dict:
    return {"id": action_id, key: kind, "because_of": list(causes), **_span(start, end)}


SYNTHETIC_ANNOTATION = {
    "video": {"clip_id": "synthetic-clip", "duration_s": 20.0},
    "annotation": {
        "ego_vehicle": {
            "actions": [
                _action("e1", "fst:DrivingInLane", 0.0, 5.6),
                _action("e2", "oxd:Stop", 5.6, 7.5, "red"),
                _action("e3", "oxd:MakeARightTurn (protected)", 9.0, 14.0, "arrow"),
            ],
            "properties": [{"id": "ep1", "property_type": "Stopped", **_span(5.6, 7.5)}],
        },
        "agents": [
            {
                "id": "car",
                "type": "oxd:Car",
                "amount": "Single",
                "visibility_start_timestamp": 0.0,
                "visibility_end_timestamp": 12.0,
                "actions": [_action("c1", "oxd:Stop", 0.0, 3.0, "red", key="action_type")],
                "properties": [{"id": "cp1", "property_type": "Signal", **_span(0.0, 3.0)}],
            },
            {
                "id": "walker",
                "type": "Pedestrian (Adult)",
                "amount": "Single",
                "visibility_start_timestamp": 2.0,
                "visibility_end_timestamp": 8.0,
                "actions": [_action("w1", "oxd:Walk", 2.0, 8.0, key="action_type")],
            },
        ],
        "traffic_lights": [
            {
                "id": "tl1",
                "signal_heads": [
                    {
                        "id": "h1",
                        "state_sequence": [
                            {
                                "id": "red",
                                "color": "Red",
                                "type": "Fixed",
                                "shape": "Round",
                                **_span(0.0, 4.0),
                            },
                            {
                                "id": "arrow",
                                "color": "Yellow",
                                "type": "Flashing",
                                "shape": "Arrow_Right",
                                **_span(8.0, 15.0),
                            },
                        ],
                    }
                ],
            }
        ],
    },
}


@pytest.fixture(scope="session")
def clip() -> Clip:
    return from_annotation(SYNTHETIC_ANNOTATION)
