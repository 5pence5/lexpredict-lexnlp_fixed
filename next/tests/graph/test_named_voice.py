# SPDX-License-Identifier: MIT
"""A first-person parenthesis identifies the speaker for one clause."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Query, Term, build_graph, find
from lexnext.graph.who import Parties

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


@pytest.mark.parametrize("subject", ["we", "For this purpose", None])
def test_only_the_direct_declaration_and_later_instructions_in_the_same_clause_bind(subject):
    facts = _voice(bearer=subject)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (first,) = graph.out("fund", "bound")
    (later,) = graph.out("inspect", "bound")
    assert (first.target, first.rule) == (later.target, later.rule) == ("h", "named_voice")
    quote = f"we (the {_NAME})"
    assert [graph.quote(s) for s in first.evidence] == [quote]
    assert [graph.quote(s) for s in later.evidence] == ["We", quote]
    assert not graph.out("bids", "bound")
    assert not graph.out("meeting", "bound")
    assert {m.duty for m in find(graph, Query(party="h")).matches} == {"fund", "inspect"}
    assert Parties(facts).lookup("we") is None


def test_the_subject_tag_at_this_declaration_is_not_a_competing_definition():
    facts = _voice()
    start, end = at(facts.text, "we")
    term = Term(id="voice", start=start, end=end, term="we")
    graph = build_graph(replace(facts, terms=(term,)))
    assert [e.target for e in graph.out("inspect", "bound")] == ["h"]
    a, b = at(facts.text, "We")
    other = replace(term, id="other", start=a, end=b)
    assert not list(build_graph(replace(facts, terms=(term, other))).edges("bound"))


def test_without_a_containing_clause_only_the_direct_declaration_binds():
    facts = replace(_voice(), clauses=())
    graph = build_graph(facts)
    assert [(e.source, e.target) for e in graph.edges("bound")] == [("fund", "h")]


def test_an_intervening_subclause_ends_the_speakers_scope():
    other = "County matters."
    facts = _voice(insert=other)
    child = clause(facts.text, "5.1", other, facts.clauses[0].id)
    graph = build_graph(replace(facts, clauses=(*facts.clauses, child)))
    assert [(e.source, e.target) for e in graph.edges("bound")] == [("fund", "h")]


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
