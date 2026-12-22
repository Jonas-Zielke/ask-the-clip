from __future__ import annotations

import numpy as np

from avcsr.parser.ir import Expr
from avcsr.parser.rules import parse_query
from avcsr.perception.egoflow import family_of


def ego_requirements(text: str, families: set[str]) -> list[set[str]]:
    expr = parse_query(text).expr
    if expr is None:
        return []
    required: list[set[str]] = []

    def walk(node: Expr, negated: bool) -> None:
        if node.op != "atom":
            for child in node.args:
                walk(child, negated or node.op == "not")
            return
        atom = node.args[0]
        if negated or atom.entity.kind != "ego" or atom.pred != "action" or not atom.actions:
            return
        alternatives = {family_of(action) for action in atom.actions}
        if None not in alternatives and alternatives <= families:
            required.append(alternatives)

    walk(expr, False)
    return required


def mean_atom_logit(required: list[set[str]], logits: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean([np.max([logits[f] for f in families], axis=0) for families in required], axis=0)
