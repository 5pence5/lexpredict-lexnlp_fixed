# SPDX-License-Identifier: MIT
"""A warranty can suggest where to check a defect claim without proving liability."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

WARRANTY = "Pike warrants that the kiln doors will be free from defects in manufacture for one year"
CAUSE = "caused by a defect in the Kiln Doors"
CLAIM = f"Pike shall defend and indemnify Orla against claims for injuries {CAUSE}"


def furnace(claim, *, promises=(WARRANTY,), condition=None, local=False):
    items = [duty(f"w{i}", p, p.split()[0]) for i, p in enumerate(promises)]
    items.append(
        duty("result", claim, claim.split()[0], conditions=[condition] if condition else [])
    )
    first = "1 " + ". ".join(promises) + "."
    last = "2 " + claim + "."
    text = f"{first} {last}"
    clauses = [("1", text)] if local else [("1", first), ("2", last)]
    return saved(contract(text, items, clauses=clauses))


@pytest.mark.parametrize("condition", [CAUSE, None])
def test_an_indemnity_for_a_defect_in_the_warranted_product_is_only_a_suggestion(condition):
    graph = furnace(CLAIM, condition=condition)
    (edge,) = graph.edges("on_breach")
    assert (edge.source, edge.target, edge.rule) == ("w0", "result", "defect_claim")
    assert edge.attrs == {"scope": "duty", "certain": False}
    assert [graph.quote(span) for span in edge.evidence] == [CAUSE, WARRANTY]
    assert not graph.node("result").attrs.get("unlinked")
    (answer,) = describe(graph, "w0").consequences
    assert answer.duty == "result"
    assert not answer.stated
    assert not answer.certain


@pytest.mark.parametrize(
    "claim",
    [
        CLAIM.replace("Pike", "Orla").replace("indemnify Orla", "indemnify Pike"),
        CLAIM.replace("Kiln Doors", "Kiln Door Handles"),
        CLAIM.replace("caused", "not caused"),
        CLAIM.replace("shall", "shall not"),
        CLAIM.replace("shall defend and", "must arrange for Lark to"),
        CLAIM.replace("the Kiln Doors", "them"),
        CLAIM.replace("caused by", "other than those caused by"),
    ],
)
def test_a_different_or_excluded_claim_is_not_a_warranty_remedy(claim):
    assert not list(furnace(claim).edges("on_breach"))


@pytest.mark.parametrize(
    "promises",
    [
        (WARRANTY.replace("warrants", "does not warrant"),),
        (WARRANTY.replace("Pike", "Orla"),),
        (WARRANTY, "Pike warrants the kiln doors to be free from all defects for six months"),
    ],
)
def test_an_indemnity_requires_a_unique_matching_warranty(promises):
    assert not list(furnace(CLAIM, promises=promises).edges("on_breach"))


@pytest.mark.parametrize(
    "repair",
    [
        "Pike shall repair defects in the roof",
        "Pike shall not repair any defects",
        "Orla shall repair any defects",
    ],
)
def test_even_a_nearby_repair_must_fit_the_warranty(repair):
    assert not list(furnace(repair, local=True).edges("on_breach"))


def test_two_nearby_warranties_do_not_both_cover_a_named_repair():
    promises = (WARRANTY, "Pike warrants that the roof is free from defects")
    repair = "Pike must repair defects in the roof within five days"
    (edge,) = furnace(repair, local=True, promises=promises).edges("on_breach")
    assert (edge.source, edge.rule) == ("w1", "warranty")
    unnamed = "Pike must repair any defects"
    assert not list(furnace(unnamed, local=True, promises=promises).edges("on_breach"))
