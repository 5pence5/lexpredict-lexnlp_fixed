# SPDX-License-Identifier: MIT
"""Distinguish the person who performs an act from an approver in a modifier."""

import pytest

from lexnext.graph import ContractGraph, Facts, Query, build_graph, find

from .helpers import norm, party


def _order(action, *, tagged=True, kind="obligation", subject="The invoice", modal="shall"):
    words = f"{subject} {modal} {action}."
    text = f"Mica Works and Glade Retail agree. {words}"
    return Facts(
        doc="invoice",
        text=text,
        parties=(
            party(text, "m", "Mica Works", "Provider"),
            party(text, "g", "Glade Retail", "Customer"),
        ),
        norms=(
            norm(
                text, "order", words, action=action, bearer=subject if tagged else None, kind=kind
            ),
        ),
    )


@pytest.mark.parametrize(
    "action",
    [
        "be issued in the currency that shall be chosen by the Customer",
        "be prepared as may be requested by the Customer",
        "be numbered as required by the Customer",
        "be posted to such address as may be specified from time to time by the Customer",
        "include details which must be approved by the Customer",
        "provide such information as may reasonably be required by the Customer",
        "be issued on a form approved by the Customer",
        "be limited to the amount paid by Glade Retail",
        "be reimbursed under a policy selected by the Customer",
        "be sent in any format specified by the Customer",
        "be published with the notes made by the Customer",
        "be sent by the Customer's agent",
        "be signed by a representative of the Customer",
    ],
)
def test_a_passive_modifier_or_an_indirect_mention_is_not_the_main_doer(action):
    assert not build_graph(_order(action)).out("order", "bound")


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    "action",
    [
        "be issued by the Provider",
        "be approved in writing by Mica Works",
        "be prepared and sent by the Provider",
        "be fully reviewed by the Provider",
    ],
)
def test_the_link_cites_the_passive_act_and_its_doer(action, tagged):
    facts = _order(f"{action} on Monday", tagged=tagged)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (edge,) = graph.out("order", "bound")
    assert (edge.target, edge.rule) == ("m", "done_by")
    assert [graph.quote(s) for s in edge.evidence] == [action]
    assert [m.duty for m in find(graph, Query(party="m")).matches] == ["order"]
    assert not find(graph, Query(party="g"))


def test_a_later_modifier_does_not_displace_an_explicit_doer():
    action = "be sent by the Provider on a form approved by the Customer"
    graph = build_graph(_order(action))
    (edge,) = graph.out("order", "bound")
    assert edge.target == "m"
    assert [graph.quote(s) for s in edge.evidence] == ["be sent by the Provider"]


@pytest.mark.parametrize(
    "doers", ["the Provider and the Customer", "Mica Works or Glade Retail", "each party"]
)
def test_a_complete_joint_reference_is_cited_on_both_links(doers):
    action = f"be retained by {doers}"
    graph = build_graph(_order(f"{action} until April"))
    edges = graph.out("order", "bound")
    assert {edge.target for edge in edges} == {"m", "g"}
    assert {graph.quote(s) for edge in edges for s in edge.evidence} == {action}


def test_a_protected_person_is_not_cited_as_the_doer_of_a_prohibited_act():
    facts = _order(
        "be charged by the Provider",
        subject="The Customer",
        modal="must not",
        kind="prohibition",
    )
    graph = build_graph(facts)
    (edge,) = graph.out("order", "bound")
    assert edge.target == "m"
    assert [graph.quote(s) for s in edge.evidence] == ["be charged by the Provider"]
