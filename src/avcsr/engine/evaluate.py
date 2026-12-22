from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

from avcsr.engine.model import Agent, Clip, Interval, LightState
from avcsr.parser.ir import Atom, Entity, Expr, LightSpec

STOPPED_PROP_MODES = ("action_or_prop", "prop")


@dataclass(frozen=True)
class Semantics:
    overlap: Literal["strict", "closed"] = "strict"
    then_mode: Literal["gap_strict", "gap", "devkit", "start"] = "gap_strict"
    then_default_k: float | None = None
    because_ids: Literal["own+owner", "own"] = "own+owner"
    agent_prop_concurrent: bool = False
    not_action_mode: Literal["never", "overlap"] = "never"
    stopped_def: Literal["action_or_prop", "action", "prop"] = "action_or_prop"
    exists_interval: Literal["vis", "span"] = "vis"
    light_default_modulation: str | None = None
    only_mode: Literal["types", "ignore_drive"] = "types"
    turn_includes_uturn: bool = True
    road_user_types: Literal["all", "no_animal"] = "all"


DEFAULT = Semantics()


@dataclass(frozen=True)
class Match:
    iv: Interval
    bindings: tuple[tuple[str, str], ...] = ()
    ids: frozenset[str] = frozenset()


def _overlaps(a: Interval, b: Interval, sem: Semantics) -> bool:
    if sem.overlap == "strict":
        return min(a[1], b[1]) - max(a[0], b[0]) > 0
    return a[0] <= b[1] and b[0] <= a[1]


def _intersection(a: Interval, b: Interval) -> Interval:
    return (max(a[0], b[0]), min(a[1], b[1]))


def _hull(a: Interval, b: Interval) -> Interval:
    return (min(a[0], b[0]), max(a[1], b[1]))


def _endpoint(iv: Interval, endpoint: str | None) -> Interval:
    if endpoint == "start":
        return (iv[0], iv[0])
    if endpoint == "end":
        return (iv[1], iv[1])
    return iv


def action_type_matches(action_type: str, candidates: Iterable[str]) -> bool:
    if not action_type:
        return False
    return any(
        action_type == c or ("(" not in c and action_type.startswith(c + " (")) for c in candidates
    )


def _base_type(action_type: str) -> str:
    return action_type.split(" (", 1)[0]


def _ego_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    def match(record) -> Match:
        return Match(_endpoint(record.iv, atom.endpoint), ids=frozenset({record.id, "ego"}))

    if atom.pred == "prop":
        return [match(p) for p in clip.ego_props if p.type in atom.prop_types]
    if atom.pred == "exists":
        return [Match(clip.span, ids=frozenset({"ego"}))]
    if atom.pred != "action":
        return []

    actions = [a for a in clip.ego_actions if action_type_matches(a.type, atom.actions)]
    if atom.only:
        present = {
            _base_type(a.type)
            for a in clip.ego_actions
            if not (sem.only_mode == "ignore_drive" and _base_type(a.type) == "fst:DrivingInLane")
        }
        if not actions or not present <= {_base_type(x) for x in atom.actions}:
            return []
    out = [match(a) for a in actions]
    if sem.stopped_def in STOPPED_PROP_MODES and atom.prop_types:
        out += [match(p) for p in clip.ego_props if p.type in atom.prop_types]
    return out


def _agent_qualifies(agent: Agent, entity: Entity, sem: Semantics) -> bool:
    if entity.types is not None and agent.type not in entity.types:
        return False
    if entity.types is None and sem.road_user_types == "no_animal" and agent.type == "oxd:Animal":
        return False
    if entity.amount is not None and agent.amount != entity.amount:
        return False
    if entity.props and not sem.agent_prop_concurrent:
        return entity.props <= {p.type for p in agent.props}
    return True


def _concurrent_props_ok(agent: Agent, entity: Entity, iv: Interval, sem: Semantics) -> bool:
    if not entity.props or not sem.agent_prop_concurrent:
        return True
    return all(
        any(_overlaps(iv, p.iv, sem) for p in agent.props if p.type == prop_type)
        for prop_type in entity.props
    )


def _agent_candidates(atom: Atom, agent: Agent, sem: Semantics):
    if atom.pred == "action":
        if sem.stopped_def != "prop" or not atom.prop_types:
            for a in agent.actions:
                if action_type_matches(a.type, atom.actions):
                    yield a.iv, frozenset({agent.id, a.id})
        if atom.prop_types and sem.stopped_def in STOPPED_PROP_MODES:
            for p in agent.props:
                if p.type in atom.prop_types:
                    yield p.iv, frozenset({agent.id, p.id})
    elif atom.pred == "prop":
        for p in agent.props:
            if p.type in atom.prop_types:
                yield p.iv, frozenset({agent.id, p.id})


def _excluded_during(atom: Atom, agent: Agent, iv: Interval, sem: Semantics) -> bool:
    if not atom.not_actions or sem.not_action_mode != "overlap":
        return False
    return any(
        action_type_matches(a.type, atom.not_actions) and _overlaps(a.iv, iv, sem)
        for a in agent.actions
    )


def _agent_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    entity = atom.entity
    out: list[Match] = []
    for agent in clip.agents:
        if not _agent_qualifies(agent, entity, sem):
            continue
        if (
            atom.not_actions
            and sem.not_action_mode == "never"
            and any(action_type_matches(a.type, atom.not_actions) for a in agent.actions)
        ):
            continue
        bindings = ((entity.var, agent.id),) if entity.var else ()
        if atom.pred == "exists":
            iv = agent.vis if sem.exists_interval == "vis" else clip.span
            if _concurrent_props_ok(agent, entity, iv, sem):
                out.append(Match(_endpoint(iv, atom.endpoint), bindings, frozenset({agent.id})))
            continue
        for iv, ids in _agent_candidates(atom, agent, sem):
            if _excluded_during(atom, agent, iv, sem):
                continue
            if _concurrent_props_ok(agent, entity, iv, sem):
                out.append(Match(_endpoint(iv, atom.endpoint), bindings, ids))
    return out


def _light_ok(state: LightState, spec: LightSpec) -> bool:
    wanted = (
        (spec.color, state.color),
        (spec.modulation, state.modulation),
        (spec.shape, state.shape),
        (spec.on_ego_path, state.yellow_on_ego_path),
        (spec.ego_in_intersection, state.ego_in_intersection_on_yellow),
        (spec.could_have_cleared, state.ego_could_have_cleared_safely),
    )
    return all(want is None or have == want for want, have in wanted)


def _light_transitions(atom: Atom, spec: LightSpec, clip: Clip) -> list[Match]:
    by_head: dict[str, list[LightState]] = {}
    for state in clip.lights:
        by_head.setdefault(state.head_id or state.id, []).append(state)
    target = replace(spec, from_color=None)
    out = []
    for states in by_head.values():
        ordered = sorted(states, key=lambda s: s.iv[0])
        for prev, cur in zip(ordered, ordered[1:]):
            if prev.color == spec.from_color and _light_ok(cur, target):
                out.append(_light_match(atom, cur))
    return out


def _light_match(atom: Atom, state: LightState) -> Match:
    ids = frozenset({state.id, state.head_id, state.light_id} - {""})
    return Match(_endpoint(state.iv, atom.endpoint), ids=ids)


def _light_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    spec = atom.light or LightSpec()
    if spec.modulation is None and sem.light_default_modulation and spec.color is not None:
        spec = replace(spec, modulation=sem.light_default_modulation)
    if spec.from_color is not None:
        return _light_transitions(atom, spec, clip)
    return [_light_match(atom, state) for state in clip.lights if _light_ok(state, spec)]


def _object_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    out = []
    for obj in clip.objects:
        if atom.entity.types is not None and obj.type not in atom.entity.types:
            continue
        if atom.obj_motion is not None:
            windows = [iv for _, motion, iv in obj.motion_states if motion == atom.obj_motion]
        else:
            windows = [obj.vis if sem.exists_interval == "vis" else clip.span]
        out += [Match(_endpoint(iv, atom.endpoint), ids=frozenset({obj.id})) for iv in windows]
    return out


def _environment_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    types = atom.entity.types
    return [
        Match(e.iv, ids=frozenset({e.id})) for e in clip.envs if types is None or e.type in types
    ]


def _condition_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    types = atom.entity.types
    return [
        Match(c.iv, ids=frozenset({c.id}))
        for c in clip.conds
        if types is None or set(c.types) & types
    ]


_ENTITY_MATCHERS = {
    "ego": _ego_matches,
    "agent": _agent_matches,
    "light": _light_matches,
    "obj": _object_matches,
    "env": _environment_matches,
    "cond": _condition_matches,
}


def _atom_matches(atom: Atom, clip: Clip, sem: Semantics) -> list[Match]:
    if atom.pred == "no_agents":
        return [] if clip.agents else [Match(clip.span)]
    matcher = _ENTITY_MATCHERS.get(atom.entity.kind)
    return matcher(atom, clip, sem) if matcher else []


def _merge_bindings(a: Match, b: Match) -> tuple[tuple[str, str], ...] | None:
    merged = dict(a.bindings)
    for var, entity_id in b.bindings:
        if merged.setdefault(var, entity_id) != entity_id:
            return None
    return tuple(sorted(merged.items()))


def _pairs(left: list[Match], right: list[Match]):
    for a in left:
        for b in right:
            bindings = _merge_bindings(a, b)
            if bindings is not None:
                yield a, b, bindings


def _follows(a: Interval, b: Interval, k: float | None, sem: Semantics) -> bool:
    gap = b[0] - a[1]
    within = k is None or gap <= k
    if sem.then_mode == "devkit":
        return b[0] >= a[0] and (_overlaps(a, b, sem) or (gap >= 0 and within))
    if sem.then_mode == "gap":
        return gap >= 0 and within
    if sem.then_mode == "gap_strict":
        return gap > 0 and within
    return b[0] > a[0] and (k is None or b[0] - a[0] <= k)


def _because(effect: list[Match], cause: list[Match], clip: Clip, sem: Semantics) -> list[Match]:
    actions = {a.id: a for a in clip.all_actions() if a.id}
    kinds = clip.entity_ids()
    owner_kinds = ("agent", "signal_head", "traffic_light")
    out = []
    for a, b, bindings in _pairs(effect, cause):
        cause_ids = b.ids
        if sem.because_ids == "own":
            cause_ids = frozenset(i for i in cause_ids if kinds.get(i) not in owner_kinds)
        if any(cause_ids & set(actions[i].because_of) for i in a.ids if i in actions):
            out.append(Match(a.iv, bindings, a.ids | b.ids))
    return out


def evaluate(expr: Expr, clip: Clip, sem: Semantics = DEFAULT) -> list[Match]:
    op = expr.op
    if op == "atom":
        return _atom_matches(expr.args[0], clip, sem)
    if op == "exists":
        return evaluate(expr.args[0], clip, sem)
    if op == "not":
        return [] if evaluate(expr.args[0], clip, sem) else [Match(clip.span)]
    if op == "or":
        return [m for arg in expr.args for m in evaluate(arg, clip, sem)]
    if op not in ("and", "while", "then", "because"):
        raise ValueError(f"unknown op {op}")

    left = evaluate(expr.args[0], clip, sem)
    if not left:
        return []
    right = evaluate(expr.args[1], clip, sem)
    if op == "because":
        return _because(left, right, clip, sem) if right else []
    if op == "and":
        return [Match(_hull(a.iv, b.iv), bind, a.ids | b.ids) for a, b, bind in _pairs(left, right)]
    if op == "while":
        return [
            Match(_intersection(a.iv, b.iv), bind, a.ids | b.ids)
            for a, b, bind in _pairs(left, right)
            if _overlaps(a.iv, b.iv, sem)
        ]
    k = expr.k if expr.k is not None else sem.then_default_k
    return [
        Match(_hull(a.iv, b.iv), bind, a.ids | b.ids)
        for a, b, bind in _pairs(left, right)
        if _follows(a.iv, b.iv, k, sem)
    ]


def matches_clip(expr: Expr, clip: Clip, sem: Semantics = DEFAULT) -> bool:
    return bool(evaluate(expr, clip, sem))


def matching_clips(expr: Expr, clips: Iterable[Clip], sem: Semantics = DEFAULT) -> set[str]:
    return {c.clip_id for c in clips if evaluate(expr, c, sem)}
