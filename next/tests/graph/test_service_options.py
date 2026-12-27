# SPDX-License-Identifier: MIT
"""A service failure can govern a list of options for the customer."""

import re
from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Term, build_graph, describe

from .helpers import at, norm, party

LEVEL = "Service Level means the minimum availability of the booking system"
EVENT = "When Alder fails to meet the Service Level"
NOTICE = "Alder must promptly notify Fern in writing and "
EXTRA = "if a Service Failure has occurred"


def options(
    *,
    notice=NOTICE,
    holder="Fern",
    actor="Alder",
    modal="may",
    action="maintain the Service Level",
    first_label="(a)",
    second_label="(b)",
    first_action="require a corrective plan",
    extra=EXTRA,
    ambiguous=False,
    exception=False,
):
    duty = f"{actor} shall {action}"
    report = "Reports shall cover every Service Level failure"
    charge = "deduct a service credit"
    options_for = f"{holder} {modal}".replace(" ,", ",")
    text = (
        f"Alder, Birch and Fern agree.\n{LEVEL}.\n{duty}.\n{report}.\n"
        f"{EVENT}, {notice}{options_for}:\n"
        f"{first_label} {first_action}; or\n"
        f"{second_label} {extra}, {charge}."
    )
    owner = at(text, options_for)
    bearer = (owner[0], owner[0] + len(holder))
    first = norm(text, "plan", first_action, action=first_action, kind="permission")
    second = norm(text, "credit", charge, action=charge, kind="right")
    definition = at(text, LEVEL)
    uses = tuple(m.span() for m in re.finditer("Service Level", text) if m.start() > definition[1])
    term = Term(id="t", term="Service Level", start=definition[0], end=definition[1], uses=uses)
    facts = Facts(
        doc="booking",
        text=text,
        parties=(party(text, "a", "Alder"), party(text, "b", "Birch"), party(text, "f", "Fern")),
        terms=(term, replace(term, id="second")) if ambiguous else (term,),
        norms=(
            norm(text, "level", duty, bearer=actor, action=action),
            norm(text, "report", report, action="cover every Service Level failure"),
            replace(first, bearer=bearer),
            replace(
                second,
                bearer=bearer,
                conditions=(at(text, extra),),
                exceptions=(at(text, "a service credit"),) if exception else (),
            ),
        ),
    )
    return ContractGraph.from_json(build_graph(facts).to_json())


@pytest.mark.parametrize("notice", ["", NOTICE])
@pytest.mark.parametrize("labels", [("(a)", "(b)"), ("1.", "2."), ("3.c.1", "3.c.2")])
@pytest.mark.parametrize("modal", ["may", ", at its sole discretion, may"])
def test_permissions_keep_the_shared_trigger_and_their_own_conditions(notice, labels, modal):
    graph = options(notice=notice, first_label=labels[0], second_label=labels[1], modal=modal)
    edges = {e.target: e for e in graph.out("level", "on_breach") if e.attrs["certain"]}
    assert set(edges) == {"plan", "credit"}
    for key, edge in edges.items():
        assert edge.rule == "service_level"
        evidence = [graph.quote(s) for s in edge.evidence]
        assert evidence[:3] == [EVENT, "Service Level", LEVEL]
        assert evidence[3] == f"{notice}Fern {modal}:".replace(" ,", ",")
        assert evidence[4:] == ([EXTRA] if key == "credit" else [])
    assert not graph.out("report", "on_breach")
    assert not any(c.stated for c in describe(graph, "level").consequences)


@pytest.mark.parametrize(
    "change",
    [
        {"actor": "Birch"},
        {"action": "monitor the Service Level"},
        {"ambiguous": True},
        {"holder": "Alder", "notice": ""},
        {"notice": "Alder shall notify Birch and "},
        {"notice": "Birch shall notify Fern and "},
        {"notice": "the parties must discuss the matter. "},
        {"modal": "may not"},
        {"modal": "may, subject to approval"},
        {"first_label": "(b)"},
        {"second_label": "(c)"},
        {"first_label": "2.a.1", "second_label": "2.b.2"},
        {"first_action": "require a plan. A second schedule applies"},
        {"extra": "if a Payment Failure has occurred"},
        {"exception": True},
    ],
)
def test_a_shared_actor_alone_cannot_extend_the_option(change):
    graph = options(**change)
    assert not any(e.attrs["certain"] for e in graph.into("credit", "on_breach"))
