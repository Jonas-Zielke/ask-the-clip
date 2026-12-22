from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EntityKind = Literal["ego", "agent", "light", "obj", "env", "cond", "scene"]
Predicate = Literal["action", "prop", "exists", "light", "no_agents"]
Operator = Literal["atom", "while", "then", "because", "and", "or", "not", "exists"]


@dataclass(frozen=True)
class Entity:
    kind: EntityKind
    types: frozenset[str] | None = None
    var: str | None = None
    amount: str | None = None
    props: frozenset[str] = frozenset()

    def label(self) -> str:
        types = "any" if self.types is None else "|".join(sorted(self.types))
        props = "".join(f" +{p}" for p in sorted(self.props))
        amount = f" x{self.amount}" if self.amount else ""
        var = f" @{self.var}" if self.var else ""
        return f"{self.kind}[{types}]{props}{amount}{var}"


@dataclass(frozen=True)
class LightSpec:
    color: str | None = None
    modulation: str | None = None
    shape: str | None = None
    on_ego_path: bool | None = None
    ego_in_intersection: bool | None = None
    could_have_cleared: bool | None = None
    from_color: str | None = None


@dataclass(frozen=True)
class Atom:
    entity: Entity
    pred: Predicate
    actions: frozenset[str] = frozenset()
    not_actions: frozenset[str] = frozenset()
    prop_types: frozenset[str] = frozenset()
    light: LightSpec | None = None
    obj_motion: str | None = None
    endpoint: Literal["start", "end"] | None = None
    only: bool = False
    text: str = field(default="", compare=False, hash=False)

    def label(self) -> str:
        bits = [self.entity.label(), self.pred]
        if self.actions:
            bits.append("act=" + "|".join(sorted(self.actions)))
        if self.not_actions:
            bits.append("!act=" + "|".join(sorted(self.not_actions)))
        if self.prop_types:
            bits.append("prop=" + "|".join(sorted(self.prop_types)))
        if self.light:
            spec = self.light.__dict__.items()
            bits.append("light=" + ",".join(f"{k}={v}" for k, v in spec if v is not None))
        if self.obj_motion:
            bits.append(f"motion={self.obj_motion}")
        if self.endpoint:
            bits.append(f"@{self.endpoint}")
        if self.only:
            bits.append("ONLY")
        return " ".join(bits)


@dataclass(frozen=True)
class Expr:
    op: Operator
    args: tuple = ()
    k: float | None = None

    @staticmethod
    def atom(a: Atom) -> Expr:
        return Expr("atom", (a,))

    def label(self) -> str:
        if self.op == "atom":
            return self.args[0].label()
        inner = ", ".join(a.label() for a in self.args)
        bound = f"<={self.k}s" if self.k is not None else ""
        return f"{self.op}{bound}({inner})"

    def atoms(self) -> list[Atom]:
        if self.op == "atom":
            return [self.args[0]]
        return [atom for arg in self.args for atom in arg.atoms()]

    def depth(self) -> int:
        return 1 if self.op == "atom" else 1 + max(a.depth() for a in self.args)

    def is_causal_or_negated(self) -> bool:
        ops = {self.op} | {a.op for a in self.args if isinstance(a, Expr)}
        return bool(ops & {"because", "not"})

    def complexity(self) -> Literal[1, 2, 3]:
        n_atoms = len(self.atoms())
        if n_atoms == 1:
            return 1
        return 2 if n_atoms == 2 and not self.is_causal_or_negated() else 3
