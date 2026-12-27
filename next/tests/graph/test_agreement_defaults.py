# SPDX-License-Identifier: MIT
"""Explicit failures to perform this contract's terms identify who is in default."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_any_breach import garden
from .test_duty_terms import saved
from .test_graph_links import duty

ACT = "Pike shall keep the fence in repair"
REPAIR = duty("repair", ACT, "Pike", action="keep the fence in repair")
COMPLETE = "If Pike fails to perform any of its responsibilities or obligations under this Lease"
PASSIVE = (
    "If Orla determines that any substantial obligation under this Agreement "
    "is not being fulfilled by Pike"
)
DEFAULT = (
    "If default shall at any time be made by Pike in the performance of "
    "any of the covenants contained in this Mortgage"
)


def agreement(event, *, tagged=True, grant="may"):
    result = f"{event}, Orla {grant} recover damages"
    items = [REPAIR]
    if tagged:
        items.append(
            duty(
                "claim", result, "Orla", kind="right", action="recover damages", conditions=[event]
            )
        )
    return saved(garden(f"{ACT}. {result}", *items))


@pytest.mark.parametrize(
    "event",
    [
        COMPLETE,
        PASSIVE,
        "When there is reasonable evidence that Pike has failed to comply "
        "with the terms of this Agreement",
        "If Orla determines that Pike has breached a material provision of this Agreement",
        "Where Pike has not complied with the terms and conditions of this Contract",
        "If Pike fails to carry out its obligations under this Arrangement",
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_only_the_defaulter_owes_the_broken_promises(event, tagged):
    graph = agreement(event, tagged=tagged)
    if tagged:
        edges = graph.into("claim", "on_breach")
        assert {e.source for e in edges} == {"repair", "mow"}
        for edge in edges:
            assert edge.attrs == {"scope": "agreement", "certain": True}
            assert graph.quote(edge.evidence[0]) == event
            assert edge.evidence[0].start == graph.documents["d"].index(event)
    assert not any(c.stated for c in describe(graph, "pay").consequences)
    for source in ("mow", "repair"):
        (claim,) = describe(graph, source).consequences
        assert claim.stated
        assert claim.scope == "agreement"
        assert claim.why[0].text == event
        if tagged:
            denied = describe(graph, source, confirm=lambda _: False)
            assert not any(c.stated for c in denied.consequences)


@pytest.mark.parametrize(
    "actor",
    ["the director of Pike", "Pike or Orla", "Pike's agent", "a third party", "the Tenant"],
)
def test_an_unresolved_or_different_actor_does_not_mean_the_party_named_nearby(actor):
    graph = agreement(COMPLETE.replace("Pike", actor))
    assert not graph.into("claim", "on_breach")
    for source in ("mow", "pay", "repair"):
        assert not any(c.stated for c in describe(graph, source).consequences)


@pytest.mark.parametrize("event", [COMPLETE, PASSIVE, DEFAULT])
def test_a_denied_right_cannot_be_recovered_through_an_explicit_condition(event):
    graph = agreement(event, grant="may not")
    assert not graph.into("claim", "on_breach")
    for source in ("mow", "pay", "repair"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_a_shared_notice_condition_and_a_narrower_repair_default():
    hearing = "after Pike has been given notice and an opportunity to be heard"
    grant = "recover the costs of performance"
    specific = "in the case of a failure to repair"
    right = "enter the premises"
    ending = f"{specific}, {right}"
    section = f"{DEFAULT}, Orla may, {hearing}, (a) {grant}, and (b) {ending}"
    facts = garden(
        f"{ACT}. {section}",
        REPAIR,
        duty("cost", grant, None, kind="right", action=grant),
        duty("entry", ending, None, kind="right", action=right),
    )
    parent = (at(facts.text, DEFAULT), at(facts.text, hearing))
    norms = list(facts.norms)
    norms[-2] = replace(norms[-2], conditions=parent)
    norms[-1] = replace(norms[-1], conditions=(*parent, at(facts.text, specific)))
    graph = saved(replace(facts, norms=tuple(norms)))
    costs = graph.into("cost", "on_breach")
    assert {e.source for e in costs} == {"repair", "mow"}
    for edge in costs:
        assert edge.attrs["scope"] == "agreement"
        assert [graph.quote(s) for s in edge.evidence] == [DEFAULT, hearing]
    assert not any(e.attrs["scope"] == "agreement" for e in graph.into("entry", "on_breach"))
