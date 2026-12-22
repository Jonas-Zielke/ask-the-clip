from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from cascade_av.query.time import parse_timestamp

Interval = tuple[float, float]


def _iv(start, end, span: Interval) -> Interval:
    s = parse_timestamp(start) if isinstance(start, str) else start
    e = parse_timestamp(end) if isinstance(end, str) else end
    if s is None or e is None:
        return span
    return (float(s), float(e))


@dataclass(frozen=True)
class Action:
    id: str
    type: str
    iv: Interval
    because_of: tuple[str, ...] = ()
    action_target: tuple[str, ...] = ()
    illegal: bool = False
    owner: str = "ego"


@dataclass(frozen=True)
class Prop:
    id: str
    type: str
    iv: Interval
    intent: str | None = None
    owner: str = "ego"


@dataclass(frozen=True)
class Pose:
    position: str | None
    direction: str | None
    iv: Interval


@dataclass(frozen=True)
class Agent:
    id: str
    type: str
    amount: str
    vis: Interval
    actions: tuple[Action, ...] = ()
    props: tuple[Prop, ...] = ()
    poses: tuple[Pose, ...] = ()
    influenced_by: tuple[tuple[tuple[str, ...], Interval], ...] = ()


@dataclass(frozen=True)
class LightState:
    id: str
    color: str | None
    modulation: str | None
    shape: str | None
    iv: Interval
    head_id: str = ""
    light_id: str = ""
    affects_ego: bool | None = None
    yellow_on_ego_path: bool | None = None
    ego_in_intersection_on_yellow: bool | None = None
    ego_could_have_cleared_safely: bool | None = None


@dataclass(frozen=True)
class TrafficObject:
    id: str
    type: str
    vis: Interval
    quantity: str | None = None
    motion_states: tuple[tuple[str | None, str | None, Interval], ...] = ()


@dataclass(frozen=True)
class Environment:
    id: str
    type: str
    iv: Interval


@dataclass(frozen=True)
class Condition:
    id: str
    types: tuple[str, ...]
    iv: Interval
    env_id: str = ""


@dataclass(frozen=True)
class Clip:
    clip_id: str
    duration: float
    ego_actions: tuple[Action, ...] = ()
    ego_props: tuple[Prop, ...] = ()
    ego_influenced_by: tuple[tuple[tuple[str, ...], Interval], ...] = ()
    agents: tuple[Agent, ...] = ()
    lights: tuple[LightState, ...] = ()
    objects: tuple[TrafficObject, ...] = ()
    envs: tuple[Environment, ...] = ()
    conds: tuple[Condition, ...] = ()
    eventful_reason: str | None = None
    brief_description: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def span(self) -> Interval:
        return (0.0, max(0.0, self.duration))

    def all_actions(self):
        yield from self.ego_actions
        for a in self.agents:
            yield from a.actions

    def entity_ids(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for a in self.ego_actions:
            out[a.id] = "ego_action"
        for p in self.ego_props:
            out[p.id] = "ego_prop"
        for ag in self.agents:
            out[ag.id] = "agent"
            for a in ag.actions:
                out[a.id] = "agent_action"
            for p in ag.props:
                out[p.id] = "agent_prop"
        for state in self.lights:
            out[state.id] = "light_state"
            if state.head_id:
                out.setdefault(state.head_id, "signal_head")
            if state.light_id:
                out.setdefault(state.light_id, "traffic_light")
        for o in self.objects:
            out[o.id] = "object"
        for e in self.envs:
            out[e.id] = "env"
        for c in self.conds:
            out[c.id] = "cond"
        return out


def _bool(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    return None


def _influences(raw: list | None, span: Interval):
    out = []
    for inf in raw or []:
        out.append(
            (
                tuple(str(x) for x in inf.get("influencers") or []),
                _iv(inf.get("start_timestamp"), inf.get("end_timestamp"), span),
            )
        )
    return tuple(out)


def _text(record: dict, key: str) -> str:
    return str(record.get(key) or "")


def _strings(values) -> tuple[str, ...]:
    return tuple(str(x) for x in values or [])


def _interval(record: dict, span: Interval, prefix: str = "") -> Interval:
    return _iv(record.get(f"{prefix}start_timestamp"), record.get(f"{prefix}end_timestamp"), span)


def _actions(raw: list | None, owner: str, type_key: str, span: Interval) -> tuple[Action, ...]:
    return tuple(
        Action(
            id=_text(a, "id"),
            type=_text(a, type_key),
            iv=_interval(a, span),
            because_of=_strings(a.get("because_of")),
            action_target=_strings(a.get("action_target")),
            illegal=bool(a.get("illegal_flag") or False),
            owner=owner,
        )
        for a in raw or []
    )


def _intent(record: dict) -> str | None:
    details = record.get("signaling_details") or {}
    return (details.get("intent") or None) if isinstance(details, dict) else None


def _props(raw: list | None, owner: str, span: Interval) -> tuple[Prop, ...]:
    return tuple(
        Prop(
            id=_text(p, "id"),
            type=_text(p, "property_type"),
            iv=_interval(p, span),
            intent=_intent(p),
            owner=owner,
        )
        for p in raw or []
    )


def _agent(record: dict, span: Interval) -> Agent:
    agent_id = _text(record, "id")
    poses = tuple(
        Pose(
            p.get("position_rel_to_ego") or None,
            p.get("direction_rel_to_ego") or None,
            _interval(p, span),
        )
        for p in record.get("ego_relative_pose") or []
    )
    return Agent(
        id=agent_id,
        type=_text(record, "type"),
        amount=str(record.get("amount") or "Single"),
        vis=_interval(record, span, "visibility_"),
        actions=_actions(record.get("actions"), agent_id, "action_type", span),
        props=_props(record.get("properties"), agent_id, span),
        poses=poses,
        influenced_by=_influences(record.get("influenced_by"), span),
    )


def _lights(raw: list | None, span: Interval) -> tuple[LightState, ...]:
    return tuple(
        LightState(
            id=_text(state, "id"),
            color=state.get("color") or None,
            modulation=state.get("type") or None,
            shape=state.get("shape") or None,
            iv=_interval(state, span),
            head_id=_text(head, "id"),
            light_id=_text(light, "id"),
            affects_ego=_bool(head.get("affects_ego")),
            yellow_on_ego_path=_bool(state.get("yellow_on_ego_path")),
            ego_in_intersection_on_yellow=_bool(state.get("ego_in_intersection_on_yellow")),
            ego_could_have_cleared_safely=_bool(state.get("ego_could_have_cleared_safely")),
        )
        for light in raw or []
        for head in light.get("signal_heads") or []
        for state in head.get("state_sequence") or []
    )


def _traffic_object(record: dict, span: Interval) -> TrafficObject:
    states = tuple(
        (s.get("open_state") or None, s.get("motion_state") or None, _interval(s, span))
        for s in record.get("state_sequence") or []
    )
    return TrafficObject(
        id=_text(record, "id"),
        type=_text(record, "type"),
        vis=_interval(record, span, "visibility_"),
        quantity=record.get("quantity") or None,
        motion_states=states,
    )


def _condition(record: dict, span: Interval) -> Condition:
    kind = record.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    return Condition(
        _text(record, "id"), _strings(kinds), _interval(record, span), _text(record, "env_id")
    )


def from_annotation(payload: dict) -> Clip:
    ann = payload["annotation"]
    video = payload.get("video", {})
    duration = float(video.get("duration_s") or 0.0)
    span: Interval = (0.0, max(0.0, duration))
    ego = ann.get("ego_vehicle") or {}
    return Clip(
        clip_id=_text(video, "clip_id"),
        duration=duration,
        ego_actions=_actions(ego.get("actions"), "ego", "type", span),
        ego_props=_props(ego.get("properties"), "ego", span),
        ego_influenced_by=_influences(ego.get("influenced_by"), span),
        agents=tuple(_agent(a, span) for a in ann.get("agents") or []),
        lights=_lights(ann.get("traffic_lights"), span),
        objects=tuple(_traffic_object(o, span) for o in ann.get("traffic_objects") or []),
        envs=tuple(
            Environment(_text(e, "id"), _text(e, "type"), _interval(e, span))
            for e in ann.get("environments") or []
        ),
        conds=tuple(_condition(c, span) for c in ann.get("conditions") or []),
        eventful_reason=ann.get("eventful_reason") or None,
        brief_description=str(ann.get("brief_description") or ""),
    )


def load_clip(path: Path) -> Clip:
    return from_annotation(json.loads(path.read_text(encoding="utf-8")))


def load_corpus_clips(root: Path) -> dict[str, Clip]:
    out: dict[str, Clip] = {}
    for p in sorted(root.glob("batch_*/*.json")):
        c = load_clip(p)
        out[c.clip_id] = c
    return out
