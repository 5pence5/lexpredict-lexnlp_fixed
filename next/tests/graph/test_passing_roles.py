# SPDX-License-Identifier: MIT
"""A party may be the recipient of one disclosure and the source of another."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Facts,
    Query,
    Span,
    Term,
    ask,
    build_graph,
    describe,
    facts_from_result,
    find,
    to_markdown,
)

from .helpers import at, clause, norm, party

_HEAD = "Elm and Vale agree."
_MEANS = 'Each party is called the "Custodian" when it receives an original drawing'
_ACT = "The Custodian must protect the drawing"
_BLANK = "[Insert name of individual] of [address]\nOR\n[Name of company] of [office]"


def _deal(definition=_MEANS, designation="Custodian", fixed=False):
    text = f"{_HEAD}\n1. {definition}.\n2. {_ACT}."
    start, end = at(text, designation)
    return Facts(
        doc="deal",
        text=text,
        clauses=(clause(text, "1", definition), clause(text, "2", _ACT)),
        parties=(
            party(text, "e", "Elm"),
            party(text, "v", "Vale", *(["Custodian"] if fixed else [])),
        ),
        terms=(Term(id="t", term=designation, start=start, end=end),),
        norms=(norm(text, "protect", _ACT, bearer="The Custodian"),),
    )


@pytest.mark.parametrize("who", ["e", "v", None])
def test_quote_the_condition_on_the_role_once(who):
    f = _deal()
    g = build_graph(f)
    edges = g.out("protect", "bound")
    assert {e.target for e in edges} == {"e", "v"}
    for edge in edges:
        assert edge.rule == "role"
        assert edge.attrs["role"] == "custodian"
        assert edge.attrs["any_party"]
        assert [g.quote(s) for s in edge.evidence] == ["The Custodian", _MEANS]
    answer = find(g, Query(party=who))
    (match,) = answer.matches
    assert match.who == ("Elm", "Vale")
    assert any("custodian" in note for note in match.notes)
    (condition,) = match.related
    assert condition.text == g.quote(condition.span) == _MEANS
    assert condition.clause == "1"
    assert not match.conditions
    assert condition.text in to_markdown(answer)
    assert describe(g, match.duty).related == match.related
    assert find(ContractGraph.from_json(g.to_json()), answer.query) == answer


def test_passages_and_clauses_limit_the_extra_quote():
    f = _deal()
    g = build_graph(f)
    duty = Span("deal", *at(f.text, _ACT))
    definition = Span("deal", *at(f.text, _MEANS))
    clipped = replace(definition, start=definition.start + 1)
    for q in (Query(clause="2"), Query(passages=(duty,)), Query(passages=(clipped, duty))):
        (match,) = find(g, q).matches
        assert not match.related
        assert any("custodian" in note for note in match.notes)
    (match,) = find(g, Query(passages=(duty, definition))).matches
    assert [r.span for r in match.related] == [definition]


@pytest.mark.parametrize(
    "definition",
    [
        _MEANS.replace("Each party", "Each party to this Agreement"),
        _MEANS.replace("is called", "shall be known as"),
        _MEANS.replace("is called", "is referred to as").replace("when it", "if that party"),
        _MEANS.replace("Each party", "Each of the parties").replace("when it", "while it"),
    ],
)
def test_explicit_role_definitions_are_valid_with_a_narrow_or_wide_term(definition):
    f = _deal(definition)
    start, end = at(f.text, definition)
    for t in (f.terms[0], replace(f.terms[0], start=start, end=end)):
        match = describe(build_graph(replace(f, terms=(t,))), "protect")
        assert match.who == ("Elm", "Vale")
        assert [p.text for p in match.related] == [definition]


@pytest.mark.parametrize(
    "definition",
    [
        _MEANS.replace("Each party", "One party"),
        _MEANS.replace("Each party", "Each party's officer"),
        _MEANS.replace("Each party", "Each party to that agreement"),
        _MEANS.replace("is called", "is not called"),
        _MEANS.replace("it receives", "its agent receives"),
        _MEANS.replace("when it", "if Vale"),
        _MEANS.replace("when it receives", "when it does not receive"),
        _MEANS.split(" when", maxsplit=1)[0],
        _MEANS.replace("Each party", "Not every party"),
        _MEANS.replace("Each party", "Not each party"),
        _MEANS.replace("Each party", "If each party"),
    ],
)
def test_avoid_conditional_or_incomplete_declarations(definition):
    match = describe(build_graph(_deal(definition)), "protect")
    assert not match.who
    assert not match.related


def test_an_explicit_name_takes_precedence_and_repeated_terms_do_not_choose_a_reading():
    m = describe(build_graph(_deal(fixed=True)), "protect")
    assert m.who == ("Vale",)
    assert not m.related
    f = _deal()
    start, end = at(f.text, "Custodian", f.norms[0].start)
    again = replace(f.terms[0], id="other", start=start, end=end)
    for terms in ((), (again,), (*f.terms, again)):
        assert not describe(build_graph(replace(f, terms=terms)), "protect").who


@pytest.mark.parametrize(
    ("head", "labels"),
    [
        (f"Parties:\n{_BLANK}\nand\n{_BLANK}", ("First party", "Second party")),
        (
            "Agreement between Willow Inc. and Tern Holdings Ltd.",
            ("Willow Inc.", "Tern Holdings Ltd."),
        ),
    ],
)
@pytest.mark.parametrize("role", ["Custodian", "Recipient", "Receiving Party"])
def test_the_previous_company_does_not_acquire_a_passing_role(head, labels, role):
    condition = _MEANS.replace("Custodian", role)
    action = _ACT.replace("Custodian", role)
    text = f"{head}\n\n1. {condition}.\n\n2. {action}."
    result = extract(text, locale="en")
    raw = [item for item in result if item.kind == "party"]
    assert len(raw) == 2
    assert all(role not in p.value.aliases for p in raw)
    if head.startswith("Parties"):
        assert all(p.value.name is None for p in raw)
    facts = facts_from_result(result)
    assert tuple(p.name for p in facts.parties) == labels
    assert [text[p.start : p.end] for p in facts.parties] == [p.text for p in raw]
    g = build_graph(facts)
    (match,) = ask(g, f"What must the {role} do?").matches
    assert match.who == labels
    assert [p.text for p in match.related] == [condition]
