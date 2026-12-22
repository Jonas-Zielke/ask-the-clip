from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field

from avcsr.engine.model import (
    Action,
    Agent,
    Clip,
    Condition,
    Environment,
    LightState,
    Pose,
    Prop,
    TrafficObject,
)

_ACTION_TOKENS = {
    "fst:DrivingInLane": "DrivingInLane",
    "oxd:FollowRoadUser": "Follow",
    "oxd:Stop": "Stop",
    "fst:Yield": "Yield",
    "oxd:Decelerate": "Decelerate",
    "oxd:MakeALeftTurn (unprotected)": "LeftTurn(unprotected)",
    "oxd:MakeALeftTurn (protected)": "LeftTurn(protected)",
    "oxd:MakeARightTurn (unprotected)": "RightTurn(unprotected)",
    "oxd:MakeARightTurn (protected)": "RightTurn(protected)",
    "fst:MakeAUTurn (unprotected)": "UTurn(unprotected)",
    "fst:MakeAUTurn (protected)": "UTurn(protected)",
    "oxd:ChangeLane (left)": "ChangeLaneLeft",
    "oxd:ChangeLane (right)": "ChangeLaneRight",
    "fst:Nudge (in lane)": "NudgeInLane",
    "fst:Nudge (out of lane)": "NudgeOutOfLane",
    "fst:Nudge (out of lane: into ego lane)": "NudgeIntoEgoLane",
    "fst:Nudge (out of lane: not into ego lane)": "NudgeOutNotEgoLane",
    "fst:Reverse": "Reverse",
    "fst:Park": "Park",
    "oxd:Walk": "Walk",
    "oxd:Stand": "Stand",
    "oxd:Run": "Run",
    "Jaywalk": "Jaywalk",
    "oxd:Overtake": "Overtake",
    "oxd:Overtake (using ego lane)": "Overtake(usingEgoLane)",
    "oxd:Overtake (not using ego lane)": "Overtake(notEgoLane)",
    "fst:Creep": "Creep",
    "fst:Enter": "Enter",
    "fst:Exit": "Exit",
    "fst:ManeuverAbort": "ManeuverAbort",
    "Other": "Other",
}
_AGENT_TOKENS = {
    "oxd:Car": "Car",
    "oxd:Truck": "Truck",
    "Heavy-duty vehicle": "HeavyDuty",
    "PublicBus": "Bus",
    "oxd:Motorcycle": "Motorcycle",
    "oxd:Bicycle": "Bicycle",
    "fst:Scooter": "Scooter",
    "oxd:EmergencyVehicle": "EmergencyVehicle",
    "oxd:Animal": "Animal",
    "Vehicle": "Vehicle",
    "Pedestrian (Adult)": "Adult",
    "Pedestrian (Kid/Teen)": "Kid",
    "Pedestrian (Personnel)": "Worker",
    "Pedestrian (Officer)": "Officer",
    "Pedestrian (Stroller)": "Stroller",
    "Pedestrian (oxd:Wheelchair)": "Wheelchair",
    "Pedestrian (Other)": "PedestrianOther",
    "Pedestrian": "Pedestrian",
    "Other": "Other",
}
_PROP_TOKENS = {
    "Signal": "Signal",
    "Stopped": "Stopped",
    "Slow": "Slow",
    "On Duty": "OnDuty",
    "Double Parked": "DoubleParked",
    "Outside Camera View": "OutsideView",
    "Emergency": "Emergency",
    "Erratic": "Erratic",
    "Aggressive": "Aggressive",
    "Fast": "Fast",
    "Other": "Other",
}
_OBJ_TOKENS = {
    "oxd:TrafficCone": "TrafficCone",
    "Other oxd:TrafficSign": "TrafficSign",
    "fst:YieldSign": "YieldSign",
    "fst:StopSign": "StopSign",
    "Barrier": "Barrier",
    "Other Small Portable Traffic Indicator": "PortableIndicator",
    "fst:SpeedLimitSign": "SpeedLimitSign",
    "oxd:WarningSign": "WarningSign",
    "Not identifiable": "Unidentified",
    "Boom gate": "BoomGate",
    "Do not enter": "DoNotEnter",
    "Other fst:FallenObject": "FallenObject",
    "Trash": "Trash",
    "Other oxd:Debris": "Debris",
    "oxd:Roadblocks": "Roadblock",
    "Merge ahead": "MergeAhead",
    "oxd:RailCrossing": "RailCrossingSign",
    "Dirt": "Dirt",
    "PortableDisplay": "PortableDisplay",
    "Adjacent lanes ahead": "AdjacentLanesAhead",
    "Bollard": "Bollard",
    "Toy": "Toy",
    "oxd:TollPlaza": "TollPlaza",
    "Other": "Other",
}
_ENV_TOKENS = {
    "oxd:Road": "Road",
    "fst:SpeedBump": "SpeedBump",
    "oxd:PedestrianCrossing": "Crosswalk",
    "oxd:Sidewalk": "Sidewalk",
    "oxd:CrossRoad": "CrossRoad",
    "oxd:TIntersection": "TIntersection",
    "oxd:RailCrossing": "RailCrossing",
    "oxd:Tunnel": "Tunnel",
    "fst:LightRailLane": "LightRailLane",
    "oxd:CycleLane": "CycleLane",
    "fst:LaneMerge": "LaneMerge",
    "oxd:PavedShoulder": "PavedShoulder",
    "oxd:Roundabout": "Roundabout",
    "oxd:Bridge": "Bridge",
    "fst:LaneFork": "LaneFork",
    "oxd:YIntersection": "YIntersection",
    "Other": "Other",
}
_COND_TOKENS = {
    "Construction Zone": "ConstructionZone",
    "oxd:wetRoadCondition": "WetRoad",
    "oxd:snowyRoadCondition": "SnowyRoad",
    "Lanes obscured / unmarked": "LanesObscured",
    "Temporarily marked": "TemporarilyMarked",
    "Overgrown": "Overgrown",
    "Other": "Other",
}
_POS_TOKENS = {"In front": "front", "Behind": "behind", "Left": "left", "Right": "right"}
_DIR_TOKENS = {
    "Same": "same",
    "Opposite": "opposite",
    "Perpendicular-L-R": "perpLR",
    "Perpendicular-R-L": "perpRL",
}
_QTY_TOKENS = {
    "Single": "single",
    "Line / Row": "row",
    "Channelizing Line": "channelizing",
    "Group": "group",
    "Perimeter": "perimeter",
}
_AMOUNT_TOKENS = {"Single": "single", "Row/group": "group"}


def _inv(d: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in d.items()}


_ACTION_BACK, _AGENT_BACK, _PROP_BACK, _OBJ_BACK, _ENV_BACK, _COND_BACK = map(
    _inv, (_ACTION_TOKENS, _AGENT_TOKENS, _PROP_TOKENS, _OBJ_TOKENS, _ENV_TOKENS, _COND_TOKENS)
)
_POS_BACK, _DIR_BACK, _QTY_BACK, _AMOUNT_BACK = map(
    _inv, (_POS_TOKENS, _DIR_TOKENS, _QTY_TOKENS, _AMOUNT_TOKENS)
)


def _tok(table: dict[str, str], value: str | None) -> str:
    if value is None or value == "":
        return "none"
    if value in table:
        return table[value]
    return '"' + value.replace('"', "'") + '"'


def _untok(table: dict[str, str], token: str) -> str | None:
    if token == "none":
        return None
    if token.startswith('"') and token.endswith('"'):
        return token[1:-1]
    return table.get(token, token)


def _t(x: float) -> str:
    return f"{x:.1f}"


def _iv(iv) -> str:
    return f"{_t(iv[0])}-{_t(iv[1])}"


def _id_map(clip: Clip, lights: list[LightState]) -> dict[str, str]:
    ids: dict[str, str] = {}
    for i, action in enumerate(clip.ego_actions, 1):
        ids[action.id] = f"E{i}"
    for i, prop in enumerate(clip.ego_props, 1):
        ids[prop.id] = f"EP{i}"
    for i, agent in enumerate(clip.agents, 1):
        ids[agent.id] = f"A{i}"
        for j, action in enumerate(agent.actions, 1):
            ids[action.id] = f"A{i}.{j}"
        for j, prop in enumerate(agent.props, 1):
            ids[prop.id] = f"A{i}.p{j}"
    traffic_lights: dict[str, str] = {}
    heads: dict[str, str] = {}
    for i, state in enumerate(lights, 1):
        ids[state.id] = f"L{i}"
        if state.light_id and state.light_id not in traffic_lights:
            traffic_lights[state.light_id] = f"TL{len(traffic_lights) + 1}"
            ids[state.light_id] = traffic_lights[state.light_id]
        if state.head_id and state.head_id not in heads:
            heads[state.head_id] = f"h{len(heads) + 1}"
            owner = traffic_lights.get(state.light_id, "TL0")
            ids[state.head_id] = f"{owner}/{heads[state.head_id]}"
    for prefix, records in (("O", clip.objects), ("V", clip.envs), ("C", clip.conds)):
        for i, record in enumerate(records, 1):
            ids[record.id] = f"{prefix}{i}"
    return ids


def _format_action(action: Action, ids: dict[str, str]) -> str:
    causes = [ids[i] for i in action.because_of if i in ids]
    because = " because " + " ".join(causes) if causes else ""
    illegal = " illegal" if action.illegal else ""
    return f"{_iv(action.iv)} {_tok(_ACTION_TOKENS, action.type)}{illegal}{because}"


def _format_prop(prop: Prop) -> str:
    return f"{_iv(prop.iv)} {_tok(_PROP_TOKENS, prop.type)}"


def _format_pose(pose: Pose) -> str:
    position = _POS_TOKENS.get(pose.position or "", "none")
    direction = _DIR_TOKENS.get(pose.direction or "", "none")
    return f"{_iv(pose.iv)} {position} {direction}"


def _format_agent(number: int, agent: Agent, ids: dict[str, str]) -> str:
    amount = _AMOUNT_TOKENS.get(agent.amount, "single")
    segments = [f"A{number} {_tok(_AGENT_TOKENS, agent.type)} {amount} vis {_iv(agent.vis)}"]
    segments += [f"act {_format_action(a, ids)}" for a in agent.actions]
    for prop in agent.props:
        intent = f" {prop.intent.replace(' ', '')}" if prop.intent else ""
        segments.append(f"prop {_format_prop(prop)}{intent}")
    segments += [f"pose {_format_pose(p)}" for p in agent.poses]
    return " | ".join(segments)


def _format_light(state: LightState, ids: dict[str, str]) -> str:
    flags = [
        name
        for name, value in (
            ("yellow_on_ego_path", state.yellow_on_ego_path),
            ("ego_in_intersection", state.ego_in_intersection_on_yellow),
            ("could_have_cleared", state.ego_could_have_cleared_safely),
            ("affects_ego", state.affects_ego is True),
        )
        if value
    ]
    head = ids.get(state.head_id, "TL0/h0") if state.head_id else "TL0/h0"
    looks = f"{state.color or 'none'} {state.modulation or 'none'} {state.shape or 'none'}"
    suffix = " flags " + " ".join(flags) if flags else ""
    return f"{ids[state.id]} {head} {_iv(state.iv)} {looks}{suffix}"


def _format_object(obj: TrafficObject, ids: dict[str, str]) -> str:
    moving = any(motion == "Moving / Rolling" for _, motion, _ in obj.motion_states)
    quantity = _QTY_TOKENS.get(obj.quantity or "", "none")
    return (
        f"{ids[obj.id]} {_tok(_OBJ_TOKENS, obj.type)} vis {_iv(obj.vis)} qty {quantity} "
        f"{'moving' if moving else 'static'}"
    )


def _format_condition(condition: Condition, ids: dict[str, str]) -> str:
    types = "+".join(_tok(_COND_TOKENS, t) for t in condition.types) or "none"
    return f"COND {ids[condition.id]} {types} {_iv(condition.iv)}"


def format_timeline(clip: Clip, *, include_env: bool = True) -> str:
    lights = sorted(clip.lights, key=lambda s: (s.light_id, s.head_id, s.iv[0]))
    ids = _id_map(clip, lights)
    lines = ["EGO" + "".join(f" | {_format_action(a, ids)}" for a in clip.ego_actions)]
    if clip.ego_props:
        lines.append("EGOPROP" + "".join(f" | {_format_prop(p)}" for p in clip.ego_props))
    lines += [_format_agent(i, agent, ids) for i, agent in enumerate(clip.agents, 1)]
    lines += [_format_light(state, ids) for state in lights]
    lines += [_format_object(obj, ids) for obj in clip.objects]
    if include_env:
        lines += [f"ENV {ids[e.id]} {_tok(_ENV_TOKENS, e.type)} {_iv(e.iv)}" for e in clip.envs]
        lines += [_format_condition(c, ids) for c in clip.conds]
    return "\n".join(lines)


_IV_RE = re.compile(r"^(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)$")


def _parse_iv(tok: str, span):
    m = _IV_RE.match(tok)
    if not m:
        return span
    return (float(m.group(1)), float(m.group(2)))


def _split_because(parts: list[str]) -> tuple[list[str], list[str]]:
    if "because" in parts:
        i = parts.index("because")
        return parts[:i], parts[i + 1 :]
    return parts, []


def _tokens(seg: str) -> list[str]:
    return re.findall(r'"[^"]*"|\S+', seg.strip())


@dataclass
class _Timeline:
    span: tuple[float, float]
    ego_actions: list[Action] = field(default_factory=list)
    ego_props: list[Prop] = field(default_factory=list)
    agents: list[Agent] = field(default_factory=list)
    lights: list[LightState] = field(default_factory=list)
    objects: list[TrafficObject] = field(default_factory=list)
    envs: list[Environment] = field(default_factory=list)
    conds: list[Condition] = field(default_factory=list)


def _parse_action(tokens: list[str], action_id: str, owner: str, span) -> Action:
    body, because = _split_because(tokens)
    return Action(
        id=action_id,
        type=_untok(_ACTION_BACK, body[1]) or "",
        iv=_parse_iv(body[0], span),
        because_of=tuple(because),
        illegal="illegal" in body[2:],
        owner=owner,
    )


def _parse_ego(head: list[str], segments: list[str], out: _Timeline) -> None:
    for k, segment in enumerate(segments, 1):
        tokens = _tokens(segment)
        if len(_split_because(tokens)[0]) >= 2:
            out.ego_actions.append(_parse_action(tokens, f"E{k}", "ego", out.span))


def _parse_ego_props(head: list[str], segments: list[str], out: _Timeline) -> None:
    for k, segment in enumerate(segments, 1):
        tokens = _tokens(segment)
        if len(tokens) >= 2:
            prop_type = _untok(_PROP_BACK, tokens[1]) or ""
            out.ego_props.append(
                Prop(id=f"EP{k}", type=prop_type, iv=_parse_iv(tokens[0], out.span), owner="ego")
            )


def _parse_agent(head: list[str], segments: list[str], out: _Timeline) -> None:
    agent_id = head[0]
    agent_type = _untok(_AGENT_BACK, head[1]) if len(head) > 1 else ""
    amount = _AMOUNT_BACK.get(head[2], "Single") if len(head) > 2 else "Single"
    vis = _parse_iv(head[4], out.span) if len(head) > 4 and head[3] == "vis" else out.span
    actions: list[Action] = []
    props: list[Prop] = []
    poses: list[Pose] = []
    for segment in segments:
        tokens = _tokens(segment)
        if not tokens:
            continue
        kind = tokens[0]
        if kind == "act" and len(tokens) >= 3:
            action_id = f"{agent_id}.{len(actions) + 1}"
            actions.append(_parse_action(tokens[1:], action_id, agent_id, out.span))
        elif kind == "prop" and len(tokens) >= 3:
            props.append(
                Prop(
                    id=f"{agent_id}.p{len(props) + 1}",
                    type=_untok(_PROP_BACK, tokens[2]) or "",
                    iv=_parse_iv(tokens[1], out.span),
                    intent=tokens[3] if len(tokens) > 3 else None,
                    owner=agent_id,
                )
            )
        elif kind == "pose" and len(tokens) >= 4:
            position, direction = _POS_BACK.get(tokens[2]), _DIR_BACK.get(tokens[3])
            poses.append(Pose(position, direction, _parse_iv(tokens[1], out.span)))
    out.agents.append(
        Agent(
            id=agent_id,
            type=agent_type or "",
            amount=amount,
            vis=vis,
            actions=tuple(actions),
            props=tuple(props),
            poses=tuple(poses),
        )
    )


def _parse_light(head: list[str], segments: list[str], out: _Timeline) -> None:
    if len(head) < 6:
        return
    reference = head[1]
    flags = head[7:] if len(head) > 6 and head[6] == "flags" else []

    def value(token: str) -> str | None:
        return None if token == "none" else token

    def flag(name: str) -> bool | None:
        return True if name in flags else None

    out.lights.append(
        LightState(
            id=head[0],
            color=value(head[3]),
            modulation=value(head[4]),
            shape=value(head[5]),
            iv=_parse_iv(head[2], out.span),
            head_id=reference,
            light_id=reference.partition("/")[0],
            affects_ego=flag("affects_ego"),
            yellow_on_ego_path=flag("yellow_on_ego_path"),
            ego_in_intersection_on_yellow=flag("ego_in_intersection"),
            ego_could_have_cleared_safely=flag("could_have_cleared"),
        )
    )


def _parse_object(head: list[str], segments: list[str], out: _Timeline) -> None:
    if len(head) < 4:
        return
    vis = _parse_iv(head[3], out.span) if head[2] == "vis" else out.span
    quantity = _QTY_BACK.get(head[5]) if len(head) > 5 and head[4] == "qty" else None
    motion = "Moving / Rolling" if "moving" in head[6:] else "Static"
    out.objects.append(
        TrafficObject(
            id=head[0],
            type=_untok(_OBJ_BACK, head[1]) or "",
            vis=vis,
            quantity=quantity,
            motion_states=((None, motion, vis),),
        )
    )


def _parse_environment(head: list[str], segments: list[str], out: _Timeline) -> None:
    if len(head) >= 4:
        env_type = _untok(_ENV_BACK, head[2]) or ""
        out.envs.append(Environment(head[1], env_type, _parse_iv(head[3], out.span)))


def _parse_condition(head: list[str], segments: list[str], out: _Timeline) -> None:
    if len(head) >= 4:
        types = tuple(_untok(_COND_BACK, t) or "" for t in head[2].split("+") if t != "none")
        out.conds.append(Condition(head[1], types, _parse_iv(head[3], out.span)))


_LINE_PARSERS = (
    (r"EGO", _parse_ego),
    (r"EGOPROP", _parse_ego_props),
    (r"A\d+", _parse_agent),
    (r"L\d+", _parse_light),
    (r"O\d+", _parse_object),
    (r"ENV", _parse_environment),
    (r"COND", _parse_condition),
)


def parse_timeline(text: str, *, clip_id: str = "", duration: float = 20.0) -> Clip:
    out = _Timeline((0.0, duration))
    for line in text.splitlines():
        head_segment, *segments = [s.strip() for s in line.strip().split("|")]
        head = _tokens(head_segment)
        if not head:
            continue
        for pattern, parse in _LINE_PARSERS:
            if re.fullmatch(pattern, head[0]):
                with contextlib.suppress(IndexError, ValueError):
                    parse(head, segments, out)
                break
    return Clip(
        clip_id=clip_id,
        duration=duration,
        ego_actions=tuple(out.ego_actions),
        ego_props=tuple(out.ego_props),
        agents=tuple(out.agents),
        lights=tuple(out.lights),
        objects=tuple(out.objects),
        envs=tuple(out.envs),
        conds=tuple(out.conds),
    )
