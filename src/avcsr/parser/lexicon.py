from __future__ import annotations

import re
from dataclasses import dataclass, replace

from avcsr.parser.ir import Atom, Entity, LightSpec

VEHICLE = frozenset(
    {
        "oxd:Car",
        "oxd:Truck",
        "Heavy-duty vehicle",
        "PublicBus",
        "oxd:Motorcycle",
        "oxd:EmergencyVehicle",
        "Vehicle",
    }
)
PEDESTRIAN = frozenset(
    {
        "Pedestrian (Adult)",
        "Pedestrian (Kid/Teen)",
        "Pedestrian (Personnel)",
        "Pedestrian (Officer)",
        "Pedestrian (Stroller)",
        "Pedestrian (oxd:Wheelchair)",
        "Pedestrian (Other)",
        "Pedestrian",
    }
)
CYCLIST = frozenset({"oxd:Bicycle", "fst:Scooter"})
TURNS = frozenset({"oxd:MakeALeftTurn", "oxd:MakeARightTurn", "fst:MakeAUTurn"})

AGENT_TYPES: dict[str, frozenset[str] | None] = {
    "road user": None,
    "road users": None,
    "vehicle": VEHICLE,
    "car": frozenset({"oxd:Car"}),
    "heavy-duty vehicle": frozenset({"Heavy-duty vehicle", "oxd:Truck"}),
    "truck": frozenset({"oxd:Truck", "Heavy-duty vehicle"}),
    "public bus": frozenset({"PublicBus"}),
    "bus": frozenset({"PublicBus"}),
    "motorcycle": frozenset({"oxd:Motorcycle"}),
    "cyclist": CYCLIST,
    "bicycle": CYCLIST,
    "emergency vehicle": frozenset({"oxd:EmergencyVehicle"}),
    "animal": frozenset({"oxd:Animal"}),
    "adult pedestrian": frozenset({"Pedestrian (Adult)"}),
    "pedestrian": frozenset(
        {
            "Pedestrian (Other)",
            "Pedestrian",
            "Pedestrian (Kid/Teen)",
            "Pedestrian (Stroller)",
            "Pedestrian (oxd:Wheelchair)",
        }
    ),
    "person": PEDESTRIAN,
    "road worker": frozenset({"Pedestrian (Personnel)"}),
    "group of pedestrians": PEDESTRIAN,
}
AGENT_MODIFIERS = {"signaling": "Signal", "slow": "Slow", "double-parked": "Double Parked"}

OBJECT_TYPES: dict[str, frozenset[str]] = {
    "traffic cone or bollard": frozenset({"oxd:TrafficCone", "Bollard"}),
    "traffic cones or bollards": frozenset({"oxd:TrafficCone", "Bollard"}),
    "stop sign": frozenset({"fst:StopSign"}),
    "yield sign": frozenset({"fst:YieldSign"}),
    "speed-limit sign": frozenset({"fst:SpeedLimitSign"}),
    "do-not-enter sign": frozenset({"Do not enter"}),
    "warning sign": frozenset({"oxd:WarningSign"}),
    "temporary road marker": frozenset({"Other Small Portable Traffic Indicator"}),
    "road debris": frozenset({"Other oxd:Debris", "Trash", "Dirt", "Other fst:FallenObject"}),
    "traffic-control barrier": frozenset(
        {"Barrier", "Bollard", "oxd:Roadblocks", "oxd:TrafficCone"}
    ),
    "boom gate": frozenset({"Boom gate"}),
}


@dataclass(frozen=True)
class VerbPhrase:
    pred: str
    actions: frozenset[str] = frozenset()
    prop_types: frozenset[str] = frozenset()
    not_actions: frozenset[str] = frozenset()
    endpoint: str | None = None
    only: bool = False


def _verb(pattern: str, pred: str, actions=(), props=(), nots=()) -> tuple[re.Pattern, VerbPhrase]:
    phrase = VerbPhrase(pred, frozenset(actions), frozenset(props), frozenset(nots))
    return re.compile(rf"^(?:{pattern})$"), phrase


def _action(pattern: str, *actions: str) -> tuple[re.Pattern, VerbPhrase]:
    return _verb(pattern, "action", actions)


def _prop(pattern: str, prop_type: str) -> tuple[re.Pattern, VerbPhrase]:
    return _verb(pattern, "prop", props=[prop_type])


VERB_PHRASES = [
    _verb(
        "stops or is stopped but is not parked|is stopping or is stopped but is not parked"
        "|comes to a stop or is stopped but is not parked",
        "action",
        ["oxd:Stop"],
        ["Stopped"],
        ["fst:Park"],
    ),
    _verb(
        "has stopped but is not parked|is stationary but not parked"
        "|is not moving(?: and is not parked)?|is not moving but is not parked",
        "prop",
        props=["Stopped"],
        nots=["fst:Park"],
    ),
    _action("stops|comes to a(?: full)? stop|has stopped|is stopping", "oxd:Stop"),
    _action("yields|gives way|is yielding", "fst:Yield"),
    _verb("is driving ahead of it in the lane", "exists"),
    _action(
        "follows another road user|is following another road user"
        "|continues to follow another road user|follows a (?:car|road user)"
        "|is engaged in following another road user",
        "oxd:FollowRoadUser",
    ),
    _action(
        "drives in its lane|is driving in its lane|keeps driving in its lane"
        "|travels in (?:its|their) lane|moves along (?:its|their) lane|rides in (?:its|their) lane"
        "|is riding in (?:its|their) lane|drives on",
        "fst:DrivingInLane",
    ),
    _action(
        "turns left|makes a left turn|is turning left|may turn left|finishes turning left"
        "|starts to turn left",
        "oxd:MakeALeftTurn",
    ),
    _action(
        "turns right|makes a right turn|is turning right|may turn right|finishes turning right"
        "|starts to turn right",
        "oxd:MakeARightTurn",
    ),
    _action("makes a u-turn|is making a u-turn|executes a u-turn", "fst:MakeAUTurn"),
    _action("turns|makes a turn|is turning", *TURNS),
    _action(
        "changes to the left lane|makes a left lane change|is changing to the left lane"
        "|starts to change to the left lane|finishes changing to the left lane",
        "oxd:ChangeLane (left)",
    ),
    _action(
        "changes to the right lane|makes a right lane change|is changing to the right lane"
        "|starts to change to the right lane|finishes changing to the right lane",
        "oxd:ChangeLane (right)",
    ),
    _action(
        "changes lanes|makes a lane change|is changing lanes|starts to change lanes"
        "|finishes changing lanes",
        "oxd:ChangeLane",
    ),
    _action("slows down|decelerates|is decelerating", "oxd:Decelerate"),
    _action("parks|performs a parking maneuver|is parking", "fst:Park"),
    _action("jaywalks|is jaywalking|crosses outside a designated crossing", "Jaywalk"),
    _action("walks|proceeds on foot|is walking", "oxd:Walk"),
    _action("stands|remains standing|is standing", "oxd:Stand"),
    _action("runs|is running", "oxd:Run"),
    _action("reverses|moves backward|is reversing", "fst:Reverse"),
    _action(
        "moves slightly within its lane|is nudging within its lane"
        "|makes a small move within its lane",
        "fst:Nudge (in lane)",
    ),
    _action(
        "moves slightly out of its lane|is nudging out of its lane"
        "|makes a small move out of its lane",
        "fst:Nudge (out of lane)",
    ),
    _action(
        "moves into the ego vehicle's lane|is moving into the ego vehicle's lane"
        "|enters the ego vehicle's lane",
        "fst:Nudge (out of lane: into ego lane)",
    ),
    _action(
        "makes a small lateral move|moves slightly sideways|is moving slightly sideways|nudges",
        "fst:Nudge",
    ),
    _action(
        "overtakes another road user|passes another road user|is overtaking another road user"
        "|overtakes",
        "oxd:Overtake",
    ),
    _prop(
        "is signaling|has a signal on|signals (?:it|the ego vehicle) to proceed"
        "|is signaling (?:it|the ego vehicle) to proceed",
        "Signal",
    ),
    _prop("is moving slowly|travels slowly|has a low speed", "Slow"),
    _prop("is double-parked|has double-parked|occupies a double-parking position", "Double Parked"),
    _prop("is on duty|is currently on duty|is working", "On Duty"),
    _verb("is visible|can be seen|is in view|is present|are present|are visible", "exists"),
]


def _alternatives(words) -> str:
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


_DET = r"(?:a|an|one|the|that same|the same|another)"
_SAME_DETERMINERS = ("that same", "the same", "the", "one")
_SUBJ_AGENT = re.compile(
    rf"^(?P<det>{_DET})\s+(?:(?P<mod>signaling|slow|double-parked)\s+)?"
    rf"(?P<noun>{_alternatives(AGENT_TYPES)})\b\s*(?P<rest>.*)$"
)
_SUBJ_EGO = re.compile(r"^(?:the ego vehicle|ego)\s+(?P<rest>.*)$")
_SUBJ_OBJ = re.compile(
    r"^(?:(?:a|an|the)\s+)?(?:the movement of a\s+)?"
    rf"(?P<noun>{_alternatives(OBJECT_TYPES)})\b\s*(?P<rest>.*)$"
)
_SIGNAL_FROM = re.compile(
    rf"^a signal from (?P<det>{_DET})\s+(?P<noun>{_alternatives(AGENT_TYPES)}) is visible$"
)
_OBJECT_PRESENCE = (
    "is moving",
    "can be seen",
    "is visible",
    "is in view",
    "is present",
    "are present",
    "are visible",
    "",
)

_COLOR = r"(?P<color>red|yellow|green)"
_MODE = r"(?:(?P<mod>flashing|solid) )?"
_LIGHT_PATTERNS = [
    (re.compile(pattern), fixed)
    for pattern, fixed in (
        (rf"^(?:a|the) traffic light (?:shows|turns|is showing) {_COLOR}$", {}),
        (
            rf"^(?:a|the) traffic light turns from (?P<from>red|yellow|green) to {_COLOR}"
            r"(?P<tail>.*)$",
            {},
        ),
        (
            rf"^(?:a|the) {_MODE}{_COLOR} (?:traffic )?light (?:is active|is visible|can be seen"
            r"|is in view|is present|appears|remains|is lit)(?P<tail>.*)$",
            {},
        ),
        (
            rf"^(?:a|the) {_MODE}{_COLOR} (?:traffic )?light (?:is|remains|appears|can be seen) "
            r"on (?:the ego vehicle's|its) path(?P<tail>.*)$",
            {"on_ego_path": True},
        ),
        (
            rf"^(?:a|the) {_COLOR} traffic light on the ego vehicle's path ends$",
            {"on_ego_path": True, "endpoint": "end"},
        ),
        (
            rf"^(?:a|the) {_COLOR} traffic light is active with the ego vehicle already in the "
            r"intersection$",
            {"ego_in_intersection": True},
        ),
        (
            rf"^(?:a|the) {_MODE}{_COLOR} (?P<arrow>left|right|upward|up)-arrow signal "
            r"(?:is active|is visible|can be seen|is in view|is present|is on)$",
            {},
        ),
    )
]
_ARROWS = {"left": "Arrow_Left", "right": "Arrow_Right", "upward": "Arrow_Up", "up": "Arrow_Up"}
_COLORS = {"red": "Red", "yellow": "Yellow", "green": "Green"}
_MODULATIONS = {"flashing": "Flashing", "solid": "Fixed"}
_LIGHT_TAILS = {
    "with the ego vehicle already in the intersection": "ego_in_intersection",
    "on the ego vehicle's path": "on_ego_path",
}

_NO_AGENTS = re.compile(
    r"^(?:no other road users are present(?: at any point)?|the scene contains no other road users"
    r"|there are no other road users|no other road user is present)$"
)

_PRESENT_FROM_INFINITIVE = {
    "change": "changes",
    "turn": "turns",
    "stop": "stops",
    "yield": "yields",
    "slow": "slows",
    "park": "parks",
    "walk": "walks",
    "follow": "follows",
    "reverse": "reverses",
    "overtake": "overtakes",
    "drive": "drives",
    "make": "makes",
    "nudge": "nudges",
    "jaywalk": "jaywalks",
    "stand": "stands",
    "run": "runs",
    "decelerate": "decelerates",
    "move": "moves",
}
_PRESENT_FROM_GERUND = {
    "changing": "changes",
    "turning": "turns",
    "stopping": "stops",
    "yielding": "yields",
    "slowing": "slows",
    "parking": "parks",
    "walking": "walks",
    "following": "follows",
    "reversing": "reverses",
    "overtaking": "overtakes",
    "driving": "drives",
    "making": "makes",
    "nudging": "nudges",
    "jaywalking": "jaywalks",
    "standing": "stands",
    "running": "runs",
    "decelerating": "decelerates",
    "moving": "moves",
}


def normalize(text: str) -> str:
    t = text.strip().lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", t).rstrip(" .")


def _replace_head(verb_phrase: str, forms: dict[str, str]) -> str:
    head, _, tail = verb_phrase.partition(" ")
    return f"{forms.get(head, head)} {tail}".strip()


def infinitive_to_present(verb_phrase: str) -> str:
    return _replace_head(verb_phrase, _PRESENT_FROM_INFINITIVE)


def gerund_to_present(verb_phrase: str) -> str:
    return _replace_head(verb_phrase, _PRESENT_FROM_GERUND)


def parse_light(clause: str) -> Atom | None:
    for pattern, fixed in _LIGHT_PATTERNS:
        m = pattern.match(clause)
        if not m:
            continue
        groups = m.groupdict()
        flags = {name: True for name in ("on_ego_path", "ego_in_intersection") if fixed.get(name)}
        tail = (groups.get("tail") or "").strip()
        for qualifier, flag in _LIGHT_TAILS.items():
            if qualifier in tail:
                flags[flag] = True
                tail = tail.replace(qualifier, "").strip()
        if tail:
            continue
        spec = LightSpec(
            color=_COLORS.get(groups.get("color") or ""),
            modulation=_MODULATIONS.get(groups.get("mod") or ""),
            shape=_ARROWS.get(groups.get("arrow") or ""),
            from_color=_COLORS.get(groups.get("from") or ""),
        )
        spec = replace(spec, **flags)
        return Atom(
            Entity("light"), "light", light=spec, endpoint=fixed.get("endpoint"), text=clause
        )
    return None


def parse_verb_phrase(rest: str) -> VerbPhrase | None:
    rest = rest.strip()
    endpoint = None
    only = rest.endswith(" only")
    if only:
        rest = rest.removesuffix(" only").strip()
    if m := re.match(r"^(starts to|begins to|finishes)\s+(.*)$", rest):
        if m.group(1) == "finishes":
            endpoint, rest = "end", gerund_to_present(m.group(2))
        else:
            endpoint, rest = "start", infinitive_to_present(m.group(2))
    for pattern, phrase in VERB_PHRASES:
        if pattern.match(rest):
            return replace(phrase, endpoint=endpoint, only=only)
    return None


def _agent_entity(det: str, modifier: str | None, noun: str) -> Entity:
    return Entity(
        "agent",
        types=AGENT_TYPES[noun],
        var="same" if det in _SAME_DETERMINERS else None,
        amount="Row/group" if noun == "group of pedestrians" else None,
        props=frozenset({AGENT_MODIFIERS[modifier]}) if modifier else frozenset(),
    )


def _verb_atom(entity: Entity, rest: str, clause: str) -> Atom | None:
    phrase = parse_verb_phrase(rest)
    if phrase is None:
        return None
    if entity.kind == "ego" and phrase.pred == "exists":
        return Atom(entity, "exists", text=clause)
    return Atom(
        entity,
        phrase.pred,
        actions=phrase.actions,
        prop_types=phrase.prop_types,
        not_actions=phrase.not_actions,
        endpoint=phrase.endpoint,
        only=phrase.only,
        text=clause,
    )


def _object_atom(noun: str, rest: str, clause: str) -> Atom | None:
    if rest not in _OBJECT_PRESENCE:
        return None
    moving = rest == "is moving" or clause.startswith("the movement of")
    entity = Entity("obj", types=OBJECT_TYPES[noun])
    return Atom(entity, "exists", obj_motion="Moving / Rolling" if moving else None, text=clause)


def parse_clause(clause: str) -> Atom | None:
    c = normalize(clause)
    if not c:
        return None
    if _NO_AGENTS.match(c):
        return Atom(Entity("scene"), "no_agents", text=c)
    if light := parse_light(c):
        return light
    if m := _SIGNAL_FROM.match(c):
        entity = _agent_entity(m.group("det"), None, m.group("noun"))
        return Atom(entity, "prop", prop_types=frozenset({"Signal"}), text=c)
    if m := _SUBJ_EGO.match(c):
        return _verb_atom(Entity("ego"), m.group("rest"), c)
    if m := _SUBJ_AGENT.match(c):
        entity = _agent_entity(m.group("det"), m.group("mod"), m.group("noun"))
        return _verb_atom(entity, m.group("rest"), c)
    if m := _SUBJ_OBJ.match(c):
        return _object_atom(m.group("noun"), m.group("rest").strip(), c)
    return None
