# SPDX-License-Identifier: MIT
"""An explicit count can refer back to the complete repeated list of institutions."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Query, Term, build_graph, find
from lexnext.graph.who import Parties

from .helpers import at, clause, norm, party

_NAMES = ("Council of Elm", "Council of Pine")
_OPENING = "Agreement between"


def _group(
    names=_NAMES,
    subject="The two Councils",
    *,
    intro=_OPENING,
    again=None,
    prefix="",
    suffix="",
    others=("Wharf Office",),
):
    listed = (
        " and ".join(names) if len(names) == 2 else ", ".join(names[:-1]) + ", and " + names[-1]
    )
    repeated = f"{listed} hereby agree as follows" if again is None else again
    order = f"{prefix}{subject}{suffix} must maintain the bridge."
    text = f"{intro} {listed}.\n\n{repeated}.\n\n{order} Notify {' and '.join(others)}."
    return Facts(
        doc="bridge",
        text=text,
        parties=tuple(party(text, f"p{i}", name) for i, name in enumerate((*names, *others))),
        norms=(norm(text, "bridge", order, bearer=subject, action="maintain the bridge"),),
    )


@pytest.mark.parametrize(
    ("names", "subject"),
    [
        (_NAMES, "The two Councils"),
        (_NAMES, "each of the two Councils"),
        (_NAMES, "and each of the two Councils"),
        (("River Agency of East", "River Agency of West"), "the two Agencies"),
        (("Office in Oak", "Office in Elm", "Office in Ash"), "the three Offices"),
        (("Board of East", "Board of West", "Board of North", "Board of South"), "the four Boards"),
    ],
)
def test_the_full_count_and_repeated_titles_support_an_exact_group(names, subject):
    facts = _group(names, subject)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    edges = graph.out("bridge", "bound")
    assert {e.target for e in edges} == {p.id for p in facts.parties[:-1]}
    for edge in edges:
        assert edge.rule == "counted"
        counted, first, second = edge.evidence
        assert graph.quote(counted) == subject
        assert graph.quote(first) == graph.quote(second)
        assert first.end < second.start < second.end < counted.start
        assert all(name in graph.quote(first) for name in names)
    assert not find(graph, Query(party=facts.parties[-1].id))
    parties = Parties(facts)
    assert parties.lookup(subject) is None
    assert not parties.collective(subject).parties


@pytest.mark.parametrize(
    "options",
    [
        {"subject": "The three Councils"},
        {"subject": "The two Offices"},
        {"subject": "The Councils"},
        {"subject": "Some of the two Councils"},
        {"subject": "the two Councils", "prefix": "One of "},
        {"subject": "The two Councils", "suffix": "' staff"},
        {"subject": "The two Councils", "suffix": " Personnel"},
        {"subject": "The two Councils", "prefix": "Our agent said “"},
        {"intro": "Review prepared for"},
        {"others": ("Council of Ash",)},
        {"names": ("Council of Elm", "Advisory Council of Pine")},
        {"names": ("Council of Elm", "Board of Pine")},
        {"again": ""},
        {"again": "Council of Elm and Council of Pine held talks"},
        {"again": "Council of Elm and Council of Ash hereby agree as follows"},
        {"again": "Council of Pine and Council of Elm agree as follows"},
        {"again": "Council of Elm and Council of Pine and the Mayor agree as follows"},
    ],
)
def test_a_count_alone_is_insufficient(options):
    assert not build_graph(_group(**options)).out("bridge", "bound")


def test_a_competing_role_or_attachment_blocks_the_inference():
    facts = _group()
    where = at(facts.text, "The two Councils")
    term = Term(id="term", start=where[0], end=where[1], term="Councils")
    assert not build_graph(replace(facts, terms=(term,))).out("bridge", "bound")
    exhibit = clause(facts.text, "Exhibit A", facts.text[where[0] :])
    assert not build_graph(replace(facts, clauses=(exhibit,))).out("bridge", "bound")


def test_an_explicit_alias_takes_precedence():
    facts = _group()
    a, b, other = facts.parties
    other = replace(other, aliases=("two Councils",))
    graph = build_graph(replace(facts, parties=(a, b, other)))
    assert [e.target for e in graph.out("bridge", "bound")] == [other.id]
