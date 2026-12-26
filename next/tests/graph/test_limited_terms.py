# SPDX-License-Identifier: MIT
"""A default may be limited to a single subject or to a different agreement."""

import pytest

from lexnext.graph import describe

from .test_agreement_defaults import agreement


@pytest.mark.parametrize(
    "event",
    [
        "If Pike fails to comply with the payment terms of this Agreement",
        "If Pike breaches a payment provision of this Agreement",
        "If Pike fails to comply with the terms of this Agreement relating to fees",
        "If Pike breaches any of its obligations in respect of fees",
        "If Pike breaches its confidentiality obligations under this Agreement",
        "If Pike commits a material breach of the Data Protection Act",
        "If Pike fails to comply with the terms of a separate contract",
        "If Pike fails to comply with the terms of the Subcontract",
        "If Pike breaches any provision of the contract dated 1 January 2020",
        "If Pike fails to perform its repair obligations under the other Contract",
        "If Pike fails to perform any of its repair obligations under a prior Lease",
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_selected_terms_never_cover_unrelated_duties(event, tagged):
    graph = agreement(event, tagged=tagged)
    assert not any(e.attrs["scope"] == "agreement" for e in graph.edges("on_breach"))
    for source in ("mow", "pay", "repair"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_repair_obligations_still_identify_the_repair_duty():
    event = "If Pike fails to perform any of its repair obligations under this Lease"
    graph = agreement(event)
    (edge,) = graph.into("claim", "on_breach")
    assert edge.source == "repair"
    assert edge.attrs == {"certain": True, "scope": "duty"}
    assert graph.quote(edge.evidence[0]) == event
    (claim,) = describe(graph, "repair").consequences
    assert claim.stated
    assert claim.scope == "duty"
    for source in ("mow", "pay"):
        assert not any(c.stated for c in describe(graph, source).consequences)


@pytest.mark.parametrize(
    "event",
    [
        "If Pike breaches this Agreement or applicable law",
        "If Pike fails to comply with any material provision of this Agreement",
        "If Pike fails to perform any of its other obligations under this Contract",
        "If Pike breaches a material provision of this Agreement",
    ],
)
def test_general_terms_remain_general_even_with_an_alternative_or_a_severity_threshold(event):
    graph = agreement(event)
    assert {e.source for e in graph.into("claim", "on_breach")} == {"repair", "mow"}
    for source in ("mow", "repair"):
        (claim,) = describe(graph, source).consequences
        assert claim.stated
        assert claim.scope == "agreement"
