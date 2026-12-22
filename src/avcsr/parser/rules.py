from __future__ import annotations

import re
from dataclasses import dataclass

from avcsr.parser.ir import Atom, Entity, Expr
from avcsr.parser.lexicon import (
    gerund_to_present,
    infinitive_to_present,
    normalize,
    parse_clause,
)

_EGO_INFINITIVE = re.compile(
    r"(?:prompting|leading|causing|which causes|allowing|which allows|making|forcing"
    r"|which forces|which leads|which prompts) the ego vehicle to (?P<vp>[a-z' -]+)"
)
_EGO_MAY = re.compile(
    r" (?:indicates|means|shows|signals) that the ego vehicle may (?P<vp>[a-z' -]+)"
)
_DURING_POSSESSIVE = re.compile(
    r"during the ego vehicle's (?P<what>left turn|right turn|turn|lane change|u-turn)"
)
_DURING_CLAUSES = {
    "left turn": "the ego vehicle turns left",
    "right turn": "the ego vehicle turns right",
    "turn": "the ego vehicle turns",
    "lane change": "the ego vehicle changes lanes",
    "u-turn": "the ego vehicle makes a u-turn",
}
_WITHIN = re.compile(r"\b(?:within|no more than|at most) (?P<k>\d+) seconds?\b")
_ONLY_ACTIVITY = re.compile(
    r"^(?:in this scene, |here, )?the ego vehicle's only (?:activity|action) is (?P<vp>[a-z' -]+)$"
)
_NEITHER = re.compile(r"^(?P<a>.+?),? and the ego vehicle neither (?P<x>[a-z]+) nor (?P<y>[a-z]+)$")
_LIGHT_THEN = re.compile(r", and the light then turns (?P<c>red|green|yellow)$")
_EGO_VERBS = (
    "makes|turns|changes|stops|yields|slows|nudges|parks|comes|keeps|drives|reverses|follows"
    "|decelerates|proceeds|continues|moves"
)
_ELIDED_EGO_AFTER_AND = re.compile(rf",? and (?P<v>{_EGO_VERBS}) ")
_ELIDED_EGO_AFTER_COMMA = re.compile(rf", (?P<v>{_EGO_VERBS}) ")
_MAY_PERMIT = re.compile(
    r"^(?:when|with) (?P<light>a .+?)(?: is active)?, the ego vehicle may (?P<vp>.+)$"
)
_ONLY_FORMS = [
    (re.compile(pattern), form)
    for pattern, form in (
        (
            r"^(?:throughout the scene, |in this scene, )?the ego vehicle does nothing "
            r"(?:other than|but) (?P<vp>.+)$",
            "infinitive",
        ),
        (r"^the ego vehicle is engaged in (?P<vp>\w+ing .+?) and nothing else$", "gerund"),
        (r"^apart from (?P<vp>\w+ing .+?), the ego vehicle does nothing$", "gerund"),
        (r"^the only thing the ego vehicle does is (?P<vp>.+)$", "gerund"),
        (r"^the ego vehicle (?P<vp>.+?), and that is its only activity$", "present"),
        (
            r"^(?:in this scene, |here, )?the ego vehicle's (?:only|sole) (?:activity|action) is "
            r"(?P<vp>.+)$",
            "gerund",
        ),
        (r"^(?P<vp>\w+ing .+?) is the only thing the ego vehicle does$", "gerund"),
        (r"^the ego vehicle (?P<vp>.+?) and does nothing else$", "present"),
    )
]

_NEVER_DURING = re.compile(r"^(.+?),? and the ego vehicle never (.+?) during it$")
_TOP_LEVEL_AND = re.compile(
    r"^(.+?), and ((?:the ego vehicle|a |an |no other road users|there are no|the scene) .+)$"
)
_EXISTENCE_WRAPPERS = (
    re.compile(
        r"^(?:at some point|in this scene|here|throughout the scene|at a point in time),? (.*)$"
    ),
    re.compile(r"^(.*?),? (?:at some point|in this scene|throughout the scene)$"),
)

_CAUSAL_AND_SIMULTANEOUS = [
    (re.compile(pattern), op, left, right)
    for pattern, op, left, right in (
        (r"^(?:because|since) (.+?), (.+)$", "because", 2, 1),
        (r"^(.+?) (?:because|since) (.+)$", "because", 1, 2),
        (r"^(.+?), so (.+)$", "because", 2, 1),
        (r"^(?:at the same time as|while|as) (.+?), (.+)$", "while", 2, 1),
        (r"^(.+?),? (?:at the same time as|while) (.+)$", "while", 1, 2),
        (r"^(.+?), (?:and )?(.+?) at the same time$", "while", 1, 2),
        (r"^(.+?), at the same time, (.+)$", "while", 1, 2),
    )
]

_PAUSE = r"(?:some time |a while |shortly )?"
_SEQUENCES = [
    (re.compile(pattern), on_stripped, first, second)
    for pattern, on_stripped, first, second in (
        (r"^it is only after (.+?) that (.+)$", True, 1, 2),
        (r"^(.+?) only after (.+)$", True, 2, 1),
        (r"^(?:after|once) (.+?), (.+)$", True, 1, 2),
        (r"^(.+?) (?:after|once) (.+)$", True, 2, 1),
        (
            rf"^(.+?), {_PAUSE}(?:afterward|afterwards|later|and later|then|and then"
            r"|and afterward|and afterwards), (.+)$",
            True,
            1,
            2,
        ),
        (
            rf"^(.+?),? {_PAUSE}(?:and later|and then|and afterward|and afterwards|afterward"
            r"|afterwards|later|then) (.+)$",
            True,
            1,
            2,
        ),
        (r"^before (.+?), (.+)$", True, 2, 1),
        (r"^(.+?) before (.+)$", True, 1, 2),
        (
            r"^(?:no more than \d+ seconds pass )?from (?:the time |the moment |when "
            r"|the time when |the moment when )?(.+?) until (.+)$",
            False,
            1,
            2,
        ),
        (r"^(.+?) until (.+)$", True, 1, 2),
    )
]

_ALONE_SUFFIX = re.compile(
    r"^(.+?) (?:in a scene (?:that contains|with) no other road users"
    r"|with no other road users present|without any other road user (?:around|present)"
    r"|with not a single other road user present|in a scene without other road users)$"
)
_EGO_NEGATION = re.compile(r"^the ego vehicle (?:does not|never|doesn't) (.+)$")
_EITHER_ROAD_USER_OR_EGO = re.compile(
    r"^(a road user|a car|a vehicle|a person) or the ego vehicle (.+)$"
)
_COMPOUND_MARKER = re.compile(
    r"\b(?:while|at the same time|because|since|after|before|, so |afterward|later|until|once)\b"
)


@dataclass
class ParseResult:
    expr: Expr | None
    reason: str = ""
    clauses: tuple[str, ...] = ()


def _infinitive_clause(verb_phrase: str) -> str:
    return "the ego vehicle " + infinitive_to_present(verb_phrase.strip())


def _gerund(verb_phrase: str) -> str:
    return gerund_to_present(verb_phrase.strip())


def _third_person_to_base(verb: str) -> str:
    return verb[:-1] if verb.endswith("s") else verb


def rewrite(text: str) -> str:
    t = normalize(text)
    t = re.sub(r"^ego (?=[a-z])", "the ego vehicle ", t)
    t = re.sub(r"\s*;\s*", ", ", t)
    t = _EGO_INFINITIVE.sub(lambda m: "so " + _infinitive_clause(m.group("vp")), t)
    t = _EGO_MAY.sub(lambda m: " is active, so " + _infinitive_clause(m.group("vp")), t)
    t = t.replace(", at a later point, ", ", later, ").replace(" at a later point ", " later ")
    t = re.sub(r"^it is because (.+?) that (.+)$", r"because \1, \2", t)
    t = re.sub(
        r"^it is (?:only )?(?:while|at the same time as) (.+?) that (.+)$", r"while \1, \2", t
    )
    t = _DURING_POSSESSIVE.sub(lambda m: "while " + _DURING_CLAUSES[m.group("what")], t)
    t = t.replace(", and because of that, ", ", so ")
    t = t.replace(" and because of that ", " so ")
    t = re.sub(r",? (?:consequently|therefore|as a result|in response),? ", ", so ", t)
    if m := _ONLY_ACTIVITY.match(t):
        t = f"the ego vehicle {_gerund(m.group('vp'))} only"
    if m := _NEITHER.match(t):
        x, y = _third_person_to_base(m.group("x")), _third_person_to_base(m.group("y"))
        t = f"{m.group('a')}, and the ego vehicle does not {x}, and the ego vehicle does not {y}"
    t = _LIGHT_THEN.sub(r", then a traffic light shows \g<c>", t)
    if t.startswith("the ego vehicle "):
        t = _ELIDED_EGO_AFTER_AND.sub(r", and the ego vehicle \g<v> ", t)
        t = _ELIDED_EGO_AFTER_COMMA.sub(r", and the ego vehicle \g<v> ", t)
    t = _rewrite_only_activity(t)
    t = _rewrite_within(t)
    t = _rewrite_no_agents(t)
    if m := _MAY_PERMIT.match(t):
        light = m.group("light")
        if not re.search(r"\b(?:shows|is active|turns|is on)\b", light):
            light += " is active"
        t = f"{light}, so {_infinitive_clause(m.group('vp'))}"
    t = re.sub(r" and (no other road users are present(?: at any point)?)$", r", and \1", t)
    t = re.sub(
        r"because of a (\w+ing) (person|pedestrian|road user|car|vehicle)$",
        lambda m: f"because a {m.group(2)} {_gerund(m.group(1))}",
        t,
    )
    return t.strip(" ,")


def _rewrite_only_activity(t: str) -> str:
    for pattern, form in _ONLY_FORMS:
        if m := pattern.match(t):
            verb_phrase = m.group("vp").strip()
            if form == "infinitive":
                return _infinitive_clause(verb_phrase) + " only"
            if form == "gerund":
                return f"the ego vehicle {_gerund(verb_phrase)} only"
            return f"the ego vehicle {verb_phrase} only"
    return t


def _rewrite_within(t: str) -> str:
    if m := re.match(r"^(.+?), and within (\d+) seconds of that, (.+)$", t):
        return f"{m.group(1)}, then {m.group(3)} within {m.group(2)} seconds"
    if m := re.match(r"^(.+?) within (\d+) seconds of when (.+)$", t):
        return f"after {m.group(3)}, {m.group(1)} within {m.group(2)} seconds"
    return re.sub(r", with no more than (\d+) seconds between them$", r" within \1 seconds", t)


def _rewrite_no_agents(t: str) -> str:
    leading = (
        r"^(?:without any other road user around|with no other road users present"
        r"|in a scene with no other road users|with not a single other road user present), (.+)$"
    )
    if m := re.match(leading, t):
        return f"{m.group(1)}, and no other road users are present"
    t = re.sub(
        r", with not a single other road user present$", ", and no other road users are present", t
    )
    if m := re.match(r"^(.+?), (no other road users are present(?: at any point)?)$", t):
        return f"{m.group(1)}, and {m.group(2)}"
    return t


def _atom(clause: str) -> Expr | None:
    if m := _EITHER_ROAD_USER_OR_EGO.match(clause.strip()):
        other = parse_clause(f"{m.group(1)} {m.group(2)}")
        ego = parse_clause(f"the ego vehicle {m.group(2)}")
        return Expr("or", (Expr.atom(other), Expr.atom(ego))) if other and ego else None
    atom = parse_clause(clause)
    return Expr.atom(atom) if atom else None


def _split_time_bound(t: str) -> tuple[str, float | None]:
    m = _WITHIN.search(t)
    if not m:
        return t, None
    k = float(m.group("k"))
    t = (t[: m.start()] + " " + t[m.end() :]).strip()
    t = re.sub(r"\s+(?:of that|of|after that|later|afterward)$", "", t).strip(" ,")
    return re.sub(r"\s+", " ", t), k


def _clause_result(expr: Expr | None, clause: str) -> ParseResult:
    return ParseResult(expr, "" if expr else "clause", (clause,))


def parse_query(text: str) -> ParseResult:
    t = rewrite(text)

    if m := _NEVER_DURING.match(t):
        context = parse_query(m.group(1))
        forbidden = _atom("the ego vehicle " + infinitive_to_present(m.group(2)))
        if context.expr is not None and forbidden is not None:
            never = Expr("not", (Expr("while", (forbidden, context.expr)),))
            return ParseResult(Expr("and", (context.expr, never)), "", (m.group(1), m.group(2)))

    m = _TOP_LEVEL_AND.match(t)
    if m and not t.endswith(" at the same time") and not _WITHIN.search(t):
        return _binary("and", m.group(1), m.group(2))

    for pattern in _EXISTENCE_WRAPPERS:
        if m := pattern.match(t):
            inner = parse_query(m.group(1))
            expr = Expr("exists", (inner.expr,)) if inner.expr else None
            return ParseResult(expr, inner.reason or "exists-inner", inner.clauses)

    for pattern, op, left, right in _CAUSAL_AND_SIMULTANEOUS:
        if m := pattern.match(t):
            return _binary(op, m.group(left), m.group(right))

    return _parse_sequence(t) or _parse_conjunction_or_clause(t)


def _parse_sequence(t: str) -> ParseResult | None:
    stripped, k = _split_time_bound(t)
    for pattern, on_stripped, first, second in _SEQUENCES:
        if m := pattern.match(stripped if on_stripped else t):
            return _binary("then", m.group(first), m.group(second), k=k)
    if k is not None:
        m = re.match(r"^(.+?), (?:and )?(.+)$", stripped)
        if m and not _looks_compound(m.group(1)) and not _looks_compound(m.group(2)):
            return _binary("then", m.group(1), m.group(2), k=k)
    return None


def _parse_conjunction_or_clause(t: str) -> ParseResult:
    if m := _ALONE_SUFFIX.match(t):
        atom = _atom(m.group(1))
        alone = Expr.atom(Atom(Entity("scene"), "no_agents"))
        return _clause_result(Expr("and", (atom, alone)) if atom else None, m.group(1))
    if m := re.match(r"^(.+?), and (.+)$", t):
        return _binary("and", m.group(1), m.group(2))
    if m := _EGO_NEGATION.match(t):
        atom = _atom("the ego vehicle " + infinitive_to_present(m.group(1)))
        return _clause_result(Expr("not", (atom,)) if atom else None, t)
    return _clause_result(_atom(t), t)


def _binary(op: str, left: str, right: str, *, k: float | None = None) -> ParseResult:
    parsed_left = parse_query(left)
    parsed_right = parse_query(right)
    if parsed_left.expr is None or parsed_right.expr is None:
        side = "left" if parsed_left.expr is None else "right"
        return ParseResult(None, f"{op}:{side}", (left, right))
    return ParseResult(Expr(op, (parsed_left.expr, parsed_right.expr), k=k), "", (left, right))


def _looks_compound(t: str) -> bool:
    return bool(_COMPOUND_MARKER.search(t)) or ", and " in t
