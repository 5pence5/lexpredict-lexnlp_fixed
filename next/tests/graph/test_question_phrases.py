# SPDX-License-Identifier: MIT
"""Distinguish the action in an everyday expression from individual words."""

import pytest

from lexnext import extract
from lexnext.graph import FactPicker, ask, build_graph, facts_from_result, read_question
from lexnext.graph.topics import subject

_TEXT = """ACCESS AGREEMENT

This Agreement is made between Orla Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. REQUIREMENTS
1.1 The Supplier shall give notice of damage.
1.2 The Supplier shall return the keys.
1.3 The Buyer shall hand the passes back.
1.4 The Supplier shall give the equipment back.
1.5 The Buyer shall pay a fixed price.
1.6 The Supplier shall correct any defects.
1.7 The Supplier shall charge the agreed fees.
1.8 The Supplier may raise the fees once a year.
1.9 The Buyer shall pay the fees monthly.
"""


@pytest.fixture(scope="module")
def contract():
    result = extract(_TEXT, locale="en")
    return build_graph(facts_from_result(result)), FactPicker(result)


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What must the Supplier give back?", ["1.2", "1.4"]),
        ("What must the Supplier give?", ["1.1"]),
        ("What must the Supplier give notice of?", ["1.1"]),
        ("What must the Buyer bring back?", ["1.3"]),
        ("Who must return the passes?", ["1.3"]),
        ("When must the Supplier give the keys back?", ["1.2"]),
        ("Do the keys have to come back?", ["1.2"]),
        ("When must I hand back the keys?", ["1.2"]),
        ("Who must return the equipment?", ["1.4"]),
        ("Give me the duties of the Buyer.", ["1.3", "1.5", "1.9"]),
        ("Can the Supplier put the fees up?", ["1.8"]),
        ("May the Supplier put up the fees?", ["1.8"]),
        ("Are the fees going up?", ["1.8"]),
        ("Can the Buyer put the fees up?", []),
        ("How soon must the defects be fixed?", ["1.6"]),
        ("Does the Buyer pay a fixed price?", ["1.5"]),
    ],
)
def test_everyday_question_points_to_the_original_words(contract, question, wanted):
    graph, _ = contract
    answer = ask(graph, question)
    assert answer.query == read_question(graph, question)
    assert [m.quote.clause for m in answer.matches] == wanted
    for match in answer.matches:
        span = match.quote.span
        assert match.quote.text == _TEXT[span.start : span.end]


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("When must the Supplier give the keys back?", "1.2"),
        ("What must the Buyer return?", "1.3"),
        ("How soon must the defects be fixed?", "1.6"),
        ("What if the fees go up?", "1.8"),
    ],
)
def test_first_passage_quotes_the_contract(contract, question, clause):
    _, picker = contract
    first = picker.choose(question)[0]
    assert first.clause == clause
    assert first.text == _TEXT[first.start : first.end]


@pytest.mark.parametrize(
    ("plain", "formal"),
    [
        ("hand the materials back", "return the materials"),
        ("give it back", "return it"),
        ("send them back", "return them"),
        ("fees will go up", "fees increase"),
        ("rent may go down", "rent may reduce"),
        ("prices went up", "prices increased"),
        ("the leak was fixed", "fix the leak"),
    ],
)
def test_search_both_ways(plain, formal):
    assert subject(plain) == subject(formal)


@pytest.mark.parametrize(
    ("text", "misreading"),
    [
        ("give notice and report back", "return"),
        ("send a back-up copy", "return"),
        ("will give a back order number", "return"),
        ("hear back from the engineer", "return"),
        ("pay back the loan", "return"),
        ("put the goods up for auction", "increase"),
        ("pay up to the annual fee", "increase"),
        ("give notice if the price is fixed", "fix"),
        ("a fixed term for the equipment", "fix"),
        ("the agreed fee for the repair is fixed", "fix"),
    ],
)
def test_overlapping_words_do_not_imply_the_same_action(text, misreading):
    assert subject(text).isdisjoint(subject(misreading))
