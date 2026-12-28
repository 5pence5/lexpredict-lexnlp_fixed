# SPDX-License-Identifier: MIT
"""A first-person parenthesis identifies the speaker for one clause."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, build_graph

from .helpers import at, clause, norm, party

_NAME = "North Harbour Authority"
_DECLARATION = f"For this purpose, we (the {_NAME}) will fund repairs."
_ORDER = "We shall inspect the pumps."


def _voice(*, name=_NAME, declaration=_DECLARATION, order=_ORDER, bearer="we", insert=""):
    intro = f"{name} and Bell County agree."
    before = "We will ask for bids."
    after = "We will hold a public meeting."
    section = f"{before} {declaration} {insert} {order}"
    text = f"{intro} {section} {after}"
    owner = party(text, "h", name, "Operator")
    mention = at(text, name, len(intro)) if name in declaration else ()
    return Facts(
        doc="harbour",
        text=text,
        parties=(
            replace(owner, mentions=(mention,) if mention else ()),
            party(text, "b", "Bell County", "Council"),
        ),
        clauses=(clause(text, "5", section), clause(text, "6", after)),
        norms=(
            norm(text, "bids", before, bearer="We", action="ask for bids"),
            norm(text, "fund", declaration, bearer=bearer, action="fund repairs"),
            norm(text, "inspect", order, bearer="We", action="inspect the pumps"),
            norm(text, "meeting", after, bearer="We", action="hold a public meeting"),
        ),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"declaration": "For this purpose, we (the Operator) will fund repairs."},
        {"declaration": "For this purpose, we (the Council) will fund repairs."},
        {"declaration": f"Someone reports that we ({_NAME}) will fund repairs."},
        {"declaration": f"Bell County said “we ({_NAME}) shall fund repairs.”"},
        {"declaration": f"For this purpose, we (the {_NAME} staff) will fund repairs."},
        {"declaration": f"For this purpose, we ({_NAME} and others) will fund repairs."},
        {"declaration": f"Should we ({_NAME}) fund repairs?"},
        {"name": "Harbour", "declaration": "For this purpose, we (Harbour) will fund repairs."},
        {"insert": "Later we (Bell County) will send a receipt."},
        {"insert": "Our annex defines “we” as the Council."},
    ],
)
def test_an_incomplete_or_competing_identification_establishes_no_speaker(change):
    assert not list(build_graph(_voice(**change)).edges("bound"))


@pytest.mark.parametrize(
    "order",
    [
        "They said “We will inspect the pumps.”",
        "We and our staff shall inspect the pumps.",
        "We might inspect the pumps.",
        "We shall be asked to inspect the pumps.",
    ],
)
def test_the_later_bearer_must_also_be_a_direct_statement(order):
    assert not build_graph(_voice(order=order)).out("inspect", "bound")


def test_the_formal_name_must_be_marked_and_unambiguous():
    facts = _voice()
    first, second = facts.parties
    for pair in (
        (replace(first, mentions=()), second),
        (first, replace(second, aliases=(_NAME,))),
    ):
        assert not list(build_graph(replace(facts, parties=pair)).edges("bound"))


def test_an_explicit_alias_stays_in_force():
    facts = _voice()
    first, second = facts.parties
    graph = build_graph(replace(facts, parties=(first, replace(second, aliases=("we",)))))
    assert {(e.target, e.rule) for e in graph.edges("bound")} == {("b", "named")}


def test_a_conflicting_tagged_speaker_blocks_propagation():
    facts = _voice()
    first, second = facts.parties
    tagged = replace(second, mentions=(at(facts.text, "We"),))
    graph = build_graph(replace(facts, parties=(first, tagged)))
    assert [e.target for e in graph.out("bids", "bound")] == ["b"]
    assert not graph.out("inspect", "bound")
