from avcsr.synth.contrast import _label, edits, swap_tokens


def test_swap_is_simultaneous_and_keeps_case():
    assert swap_tokens("Left then right.", "left", "right") == "Right then left."
    assert swap_tokens("A bus stops.", "bus", "motorcycle") == "A motorcycle stops."


def test_edits_change_the_parse():
    query = "The ego vehicle yields while a bus stops."
    original = _label(query)[0]
    kinds = {}
    for kind, text in edits(query):
        label = _label(text)
        if label and label[0] != original:
            kinds.setdefault(kind, text)
    assert {"op", "agent", "action"} <= set(kinds)
    assert _label(kinds["op"])[1].op == "then"


def test_order_swap_reverses_arguments():
    before = _label("The ego vehicle yields before a truck turns right.")[1]
    after = _label("The ego vehicle yields after a truck turns right.")[1]
    assert before.op == after.op == "then"
    assert before.args[0].label() == after.args[1].label()
