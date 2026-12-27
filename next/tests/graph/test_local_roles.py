# SPDX-License-Identifier: MIT
"""An attached agreement can give the same companies fresh roles within its own bounds."""

from dataclasses import replace

import pytest

from lexnext.graph import Clause, Facts, Query, Term, build_graph, find
from lexnext.graph.who import Parties

from .helpers import at, norm, party

FIRST = "Orla Tools Ltd"
SECOND = "Pike Foods LLC"
OFFICE = ", a Nevada corporation with a principal place of business at 18 Park Road, Arlo"
ADDRESS = ", a limited liability company with its principal place of business at [***]"


def _contract(*, left=OFFICE, right=ADDRESS, join=", and ", heading="Exhibit B", tail="."):
    before = "The Incoming must retain books."
    after = "The Incoming must open premises."
    intro = (
        f"{heading} Transfer Agreement between {FIRST}{left} (the “Outgoing”)"
        f'{join}{SECOND}{right} ("Incoming"){tail}'
    )
    inside = (
        f"{intro} The Incoming must review invoices. The Outgoing must pay the Incoming. "
        "Each party must insure the goods. The Incoming must keep copies."
    )
    text = f"{FIRST}, {SECOND} and Rowan agree. {before}\n{inside}\nExhibit C {after}"
    start, end = at(text, inside)
    outgoing = at(text, "Outgoing", start)
    incoming = at(text, "Incoming", start)
    review = at(text, "Incoming", incoming[1])
    pay = at(text, "Outgoing", review[1])
    return Facts(
        doc="transfer",
        text=text,
        clauses=(
            Clause(id="form", label=heading, start=start, end=end),
            Clause(id="other", label="Exhibit C", start=at(text, "Exhibit C")[0], end=len(text)),
        ),
        parties=(
            replace(party(text, "o", FIRST), mentions=(at(text, FIRST, start),)),
            replace(party(text, "p", SECOND), mentions=(at(text, SECOND, start),)),
            party(text, "r", "Rowan"),
        ),
        terms=(
            Term(id="out", term="Outgoing", start=start, end=outgoing[1] + 2, uses=(pay,)),
            Term(
                id="in",
                term="Incoming",
                start=start,
                end=incoming[1] + 2,
                uses=(
                    at(text, "Incoming"),
                    review,
                    at(text, "Incoming", pay[1]),
                    at(text, "Incoming", end),
                ),
            ),
        ),
        norms=(
            norm(text, "retain", before, bearer="The Incoming"),
            norm(text, "review", "The Incoming must review invoices.", bearer="The Incoming"),
            norm(
                text,
                "pay",
                "The Outgoing must pay the Incoming.",
                bearer="The Outgoing",
                counterparties=("the Incoming",),
            ),
            norm(text, "insure", "Each party must insure the goods.", bearer="Each party"),
            norm(text, "copy", "The Incoming must keep copies.", bearer="The Incoming"),
            norm(text, "open", after, bearer="The Incoming"),
        ),
    )


@pytest.mark.parametrize("heading", ["Exhibit B", "Annex IV", "Schedule 4"])
@pytest.mark.parametrize(("left", "right"), [(OFFICE, ADDRESS), ("", ""), (", a corporation", "")])
def test_evidence_and_uses_stay_inside_the_attached_agreement(heading, left, right):
    facts = _contract(heading=heading, left=left, right=right)
    groups = Parties(facts)
    assert groups.lookup("Outgoing") is None
    assert groups.lookup("Incoming") is None
    graph = build_graph(facts)
    for key, owner in (("in", "p"), ("out", "o")):
        (edge,) = graph.out(key, "names")
        assert edge.target == owner
        assert graph.quote(edge.evidence[0]).startswith(heading)
    assert [e.target for e in graph.out("review", "bound")] == ["p"]
    assert [e.target for e in graph.out("pay", "bound")] == ["o"]
    assert [e.target for e in graph.out("pay", "owed_to")] == ["p"]
    assert [e.target for e in graph.out("insure", "bound")] == ["o", "p", "r"]
    for key in ("retain", "copy", "open"):
        assert not graph.out(key, "bound")
    assert {m.duty for m in find(graph, Query(party="p")).matches} == {"review", "insure"}


def test_a_nested_exhibit_ends_the_first_exhibits_roles():
    facts = _contract()
    parent, child = facts.clauses
    graph = build_graph(
        replace(facts, clauses=(replace(parent, end=child.end), replace(child, parent=parent.id)))
    )
    assert not graph.out("open", "bound")
    assert [e.target for e in graph.out("review", "bound")] == ["p"]


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "single",
        "duplicate",
        "alias",
        "scope",
        "ordinary",
        "agent",
        "neither",
        "more",
        "offset",
    ],
)
def test_roles_require_two_matching_names_labels_and_a_clear_scope(issue):
    facts = _contract(
        heading="Section 2" if issue == "ordinary" else "Exhibit B",
        left=", through the broker Oriel" if issue == "agent" else OFFICE,
        join=" or " if issue == "neither" else ", and ",
        tail=", and Coast Ltd." if issue == "more" else ".",
    )
    first, second = facts.terms
    orla, pike, rowan = facts.parties
    if issue == "missing":
        facts = replace(facts, parties=(replace(orla, mentions=()), pike, rowan))
    elif issue == "single":
        facts = replace(facts, terms=(second,))
    elif issue == "duplicate":
        facts = replace(facts, terms=(*facts.terms, replace(first, id="again")))
    elif issue == "alias":
        facts = replace(facts, parties=(orla, pike, replace(rowan, aliases=("Outgoing",))))
    elif issue == "scope":
        facts = replace(
            facts, clauses=(*facts.clauses, replace(facts.clauses[0], id="overlap", end=first.end))
        )
    elif issue == "offset":
        facts = replace(facts, terms=(replace(first, start=first.start + 1), second))
    graph = build_graph(facts)
    assert not graph.out("in", "names")
    assert not graph.out("review", "bound")


def test_the_term_mention_may_include_an_article_outside_the_actor():
    facts = _contract()
    first, second = facts.terms
    start, end = second.uses[1]
    review = replace(facts.norms[1], bearer=(start, end))
    tagged = replace(second, uses=((start - 4, end),))
    changed = replace(facts, terms=(first, tagged), norms=(review,))
    assert [e.target for e in build_graph(changed).out("review", "bound")] == ["p"]
