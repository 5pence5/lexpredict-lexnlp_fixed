# SPDX-License-Identifier: MIT
"""An inflection can find a passage without licensing new links on breach."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, Facts, ask, build_graph, facts_from_result

from .helpers import norm, party


@pytest.mark.parametrize(
    ("action", "form"),
    [
        ("copy the drawings", "copies"),
        ("notify the authorities", "notifying"),
        ("transfer the licence", "transferred"),
        ("supply the parts", "supplying"),
        ("pay the taxes", "tax"),
        ("pay the import duties", "import duty"),
        ("rely on the records", "relies"),
        ("file the return", "filing"),
        ("deliver the materials", "deliveries"),
        ("provide signed copies", "copy"),
        ("arrange for filing", "file"),
    ],
)
def test_the_form_alone_can_find_the_duty_of_the_right_party(action, form):
    first = f"Orla shall {action}."
    other = "Orla shall count the trees."
    third = "Pike shall mend the door."
    text = f"{first} {other} {third}"
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=(
                norm(text, "wanted", first, bearer="Orla"),
                norm(text, "other", other, bearer="Orla"),
                norm(text, "third", third, bearer="Pike"),
            ),
        )
    )
    answer = ask(graph, f"What must Orla do about {form}?")
    assert [m.duty for m in answer.matches] == ["wanted"]
    assert not ask(graph, f"What must Pike do about {form}?")


@pytest.fixture(scope="module")
def contract():
    text = """ACCESS AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. DUTIES
1.1 The Supplier shall copy the records.
1.2 The Supplier shall file an inventory.
1.3 The Supplier shall deliver letters.
1.4 The Buyer shall pay a fixed price.
1.5 The Supplier shall count the trees.
1.6 The Buyer shall fix the door.
1.7 The Buyer shall maintain the stock using reasonable care.
"""
    result = extract(text, locale="en")
    return text, build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "clause", "action"),
    [
        ("What must the Supplier do about copies?", "1.1", "copy the records"),
        ("What must the Supplier do about filing?", "1.2", "file an inventory"),
        ("What must the Supplier do about deliveries?", "1.3", "deliver letters"),
        ("What must the Buyer fix?", "1.6", "fix the door"),
    ],
)
def test_picked_passage_and_answer_refer_to_the_same_act(contract, question, clause, action):
    text, graph, picker = contract
    (match,) = ask(graph, question).matches
    (pick,) = picker.choose(question)
    assert pick.clause == clause
    assert action in match.quote.text
    assert match.quote.text in pick.text == text[pick.start : pick.end]


def test_using_care_describes_the_means_and_the_wrong_party_cannot_be_substituted(contract):
    _, graph, picker = contract
    for question in ("What must the Buyer use?", "What must the Buyer do about filing?"):
        assert not ask(graph, question)
        assert not picker.choose(question)
