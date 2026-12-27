# SPDX-License-Identifier: MIT
"""A list of states of affairs can be the object of a mandatory undertaking."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

OPENING = "Pike must ensure that the leased devices:"
DEFINITION = "Covered Duties means the obligations under clause 4"
FIRST = "constitute new inventory"
NEXT = "remain properly labelled"
LAST = "are subject to annual inspections"


def equipment(
    *,
    opening=OPENING,
    named=True,
    connector="and",
    labels=("a.", "b.", "c."),
    gap="",
    nested=False,
):
    first = f"{labels[0]} {FIRST};"
    second = f"{labels[1]} {NEXT}; {connector}"
    last = f"{labels[2]} {LAST}."
    section = f"4. {opening}\n{first}\n{second}\n{gap}{last}"
    event = "If Pike breaches the Covered Duties" if named else "If Pike breaches clause 4"
    grant = f"{event}, Orla may suspend service"
    terms = [("Covered Duties", DEFINITION)] if named else []
    definition = DEFINITION + ". " if named else ""
    clauses = [
        ("4", section),
        ("4.a", first, "c4"),
        ("4.b", second, "c4"),
        ("4.c", last, "c4"),
    ]
    if nested:
        clauses.append(("4.a.i", FIRST, "c4.a"))
    facts = contract(
        f"{section} {definition}{grant}.",
        [
            duty("new", f"{opening}\n{first}", "Pike", action=FIRST),
            duty("label", NEXT, None, action=NEXT),
            duty("check", LAST, None, action=LAST),
            duty("end", grant, "Orla", kind="right", action="suspend service", conditions=[event]),
        ],
        clauses=clauses,
        refs=[("clause 4", "c4")],
        terms=terms,
    )
    actor = at(facts.text, "Pike", facts.text.index(opening))
    return replace(
        facts, norms=tuple(n if n.id == "end" else replace(n, bearer=actor) for n in facts.norms)
    )


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("labels", [("a.", "b.", "c."), ("(i)", "(ii)", "(iii)")])
def test_only_the_mandatory_lead_turns_the_list_into_a_promise(named, labels):
    facts = equipment(named=named, labels=labels)
    graph = saved(facts)
    found = graph.into("end", "on_breach")
    assert {e.source for e in found} == {"new", "label", "check"}
    for edge in found:
        assert edge.attrs == {"scope": "clause", "certain": True}
        assert edge.rule == ("defined_duties" if named else "cited_clause")
        assert graph.quote(edge.evidence[-1]) == OPENING
        assert edge.evidence[-1].start == facts.text.index(OPENING)
        assert graph.quote(edge.evidence[-2]) == "clause 4"
        assert not any(
            c.stated for c in describe(graph, edge.source, confirm=lambda _: False).consequences
        )


@pytest.mark.parametrize(
    "change",
    [
        {"opening": "Pike acknowledges that the leased devices:"},
        {"opening": "Pike shall report whether the leased devices:"},
        {"opening": "Pike need not ensure that the leased devices:"},
        {"opening": "Pike shall use reasonable efforts to ensure that the leased devices:"},
        {"opening": "Pike must ensure that the following is true if asked:"},
        {"opening": "Pike must ensure that the leased devices."},
        {"connector": "or"},
        {"labels": ("(a)", "(iii)", "(c)")},
        {"gap": "Additional terms apply. "},
        {"nested": True},
    ],
)
def test_a_description_an_alternative_or_a_broken_list_does_not_supply_the_undertaking(change):
    graph = saved(equipment(**change))
    assert not any(e.attrs["certain"] for e in graph.into("end", "on_breach"))
    for source in ("new", "label", "check"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_only_items_bearing_the_shared_actor_inherit_the_undertaking():
    facts = equipment()
    other = at(facts.text, "Pike", facts.text.index(DEFINITION))
    norms = tuple(replace(n, bearer=other) if n.id == "label" else n for n in facts.norms)
    graph = saved(replace(facts, norms=norms))
    certain = {e.source for e in graph.into("end", "on_breach") if e.attrs["certain"]}
    assert certain == {"new", "check"}
