# SPDX-License-Identifier: MIT
"""A reference to a schedule can incorporate just one of its charges."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    ContractGraph,
    Query,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
    find,
    to_markdown,
)

from .helpers import at, clause
from .test_price_tables import _facts

_ACTION = "pay the Supplier the maintenance fee as specified in Schedule A"
_FIRST = "1. MAINTENANCE FEE\n1.1 The maintenance fee is $125 per year."
_LAST = "2. SUPPORT FEE\n2.1 The support fee is $65."


def _deal(action=_ACTION, first=_FIRST, last=_LAST, *, heading="Charges"):
    table = f"Schedule A\n{heading}\n{first}\n{last}"
    base = _facts(action, table)
    root = replace(base.clauses[0], heading=heading)
    return replace(
        base,
        clauses=(
            root,
            replace(clause(base.text, "1", first, root.id), heading=first.splitlines()[0][3:]),
            replace(clause(base.text, "2", last, root.id), heading=last.splitlines()[0][3:]),
        ),
    )


def test_the_section_heading_and_charge_identify_a_single_figure():
    f = _deal()
    low = replace(f.clauses[1], confidence=0.6)
    g = build_graph(replace(f, clauses=(f.clauses[0], low, f.clauses[2])))
    for graph in (g, ContractGraph.from_json(g.to_json())):
        (e,) = graph.out("n", "amount")
        assert e.rule == "named_price"
        assert e.confidence <= 0.6
        assert e.attrs["via"] == low.id
        assert [graph.quote(s) for s in e.evidence] == ["Schedule A", "$125", _FIRST]
        m = describe(graph, "n")
        (q,) = m.amounts
        assert q.text == graph.quote(q.span) == _FIRST
        assert q.clause == "Schedule A, 1"
        assert m.price_review is None
        assert any("billing period" in note for note in m.notes)
        assert cost_of_delay(graph, e.target, 3) is None


@pytest.mark.parametrize(
    "action",
    [
        "pay the maintenance fee set out in Schedule A",
        "pay to Cove a maintenance fee as shown in Schedule A",
        "remit the MAINTENANCE FEE specified in Schedule A",
    ],
)
def test_the_section_matches_the_payment_name(action):
    m = describe(build_graph(_deal(action)), "n")
    assert [q.text for q in m.amounts] == [_FIRST]


@pytest.mark.parametrize(
    "action",
    [
        "pay fees as specified in Schedule A",
        "pay an annual maintenance fee as specified in Schedule A",
        "pay the Supplier a service fee as specified in Schedule A",
        "report the maintenance fee as specified in Schedule A",
        "pay the maintenance fee to the account specified in Schedule A",
        "pay the maintenance fee on the dates specified in Schedule A",
        "pay the maintenance fee only if required by Schedule A",
        "pay half the maintenance fee as specified in Schedule A",
        "pay the balance of the maintenance fee as specified in Schedule A",
        "pay an amount equal to the maintenance fee as specified in Schedule A",
        "pay twice the maintenance fee as specified in Schedule A",
        "pay the maintenance fee as specified in Schedule A or Schedule B",
        "pay the maintenance fee instead of a charge as specified in Schedule A",
    ],
)
def test_incorporation_must_be_explicit_and_specific(action):
    m = describe(build_graph(_deal(action)), "n")
    assert not m.amounts
    assert not m.price_review


@pytest.mark.parametrize(
    "wording",
    [
        "A handling fee is $132.",
        "The maintenance fee is not $132.",
        "If the Supplier agrees, the maintenance fee is $132.",
        "An illustrative maintenance fee is $132.",
        "The maintenance fee notice must identify the $132 deposit.",
        "The cost of repainting must not exceed $132.",
    ],
)
def test_an_unrelated_example_or_restriction_is_not_the_stated_price(wording):
    g = build_graph(_deal(first=f"1. MAINTENANCE FEE\n1.1 {wording}"))
    assert not g.out("n", "amount")


@pytest.mark.parametrize(
    "wording",
    [
        "is $50 or $85 by agreement.",
        "is $120 plus an administration charge of $15.",
        "is $150 if repairs are completed on time.",
        "is $200 unless agreed otherwise.",
        "is $270 excluding taxes.",
        "is $95 multiplied by the number of users.",
        "is 3% of revenue.",
        "due under paragraph 2.1 is $100.",
    ],
)
def test_a_qualified_price_keeps_the_section_and_its_own_citation_for_review(wording):
    first = f"1. MAINTENANCE FEE\n1.1 The maintenance fee {wording}"
    g = build_graph(_deal(first=first))
    assert not g.out("n", "amount")
    m = describe(ContractGraph.from_json(g.to_json()), "n")
    assert m.price_review
    assert m.price_review.text == first
    assert m.price_review.clause == "Schedule A, 1"
    assert not m.amounts
    assert any("cited fee section" in note for note in m.notes)
    assert "Fees to check" in to_markdown(find(g, Query()))


def test_repeated_or_hypothetical_headings_do_not_authorize_a_guess():
    repeated = _LAST.replace("SUPPORT", "MAINTENANCE").replace("support", "maintenance")
    illustrative = _deal(heading="Charges\nThese fees are indicative.")
    root = replace(illustrative.clauses[0], heading="Charges")
    for f in (
        _deal(last=repeated),
        _deal(heading="Sample schedule"),
        replace(illustrative, clauses=(root, *illustrative.clauses[1:])),
    ):
        m = describe(build_graph(f), "n")
        assert not m.amounts
        assert m.price_review is None


def test_adjustments_after_the_citation_need_review():
    m = describe(build_graph(_deal(_ACTION + " less the annual credit")), "n")
    assert not m.amounts
    assert m.price_review
    assert m.price_review.text == _FIRST


@pytest.mark.parametrize("phrase", ["on each anniversary of delivery", "each anniversary"])
def test_recurring_payment_keeps_the_cited_anniversary_and_any_credit(phrase):
    first = (
        f"1. MAINTENANCE FEE\n1.1 The maintenance fee is: {phrase}: $125.\n"
        "1.2 Deposits are credited in that year only."
    )
    assert describe(build_graph(_deal(first=first)), "n").amounts[0].text == first


@pytest.mark.parametrize("issue", ["value", "currency", "caution", "cap", "outside"])
def test_unusable_values_do_not_supply_an_exact_price(issue):
    f = _deal()
    first = f.amounts[0]
    change = {
        "value": {"value": "not a number"},
        "currency": {"currency": None},
        "caution": {"caution": "Review"},
        "cap": {"cap": "210"},
        "outside": {"end": at(f.text, "2. SUPPORT")[0] + 1},
    }
    f = replace(f, amounts=(replace(first, **change[issue]), f.amounts[1]))
    assert not build_graph(f).out("n", "amount")


@pytest.mark.parametrize(
    ("title", "obj", "amount"),
    [
        ("SERVICE FEE", "service fee", "$95 per year"),
        ("SUPPORT CHARGE", "support charge", "$150"),
        ("LICENSE FEE", "licence fee", "$3,500"),
        ("MINIMUM ANNUAL ROYALTIES", "minimum annual royalties", "$250 per year"),
    ],
)
def test_the_engine_preserves_the_payment_reference_and_the_terms(title, obj, amount):
    text = (
        f"This Agreement is made between Vale LLC and Elm Ltd.\n\n"
        f"1. Vale shall pay the {obj} as stated in Exhibit B.\n\n"
        f"EXHIBIT B\nCHARGES\n\n1. {title}\n1.1 The {obj} is {amount}.\n\n"
        "2. HANDLING FEE\n2.1 The handling fee is $70."
    )
    g = build_graph(facts_from_result(extract(text, locale="en")))
    duty = next(n for n in g.nodes("duty") if "shall pay" in g.quote(n.spans[0]))
    (edge,) = g.out(duty.id, "amount")
    assert g.quote(edge.evidence[0]) == "Exhibit B"
    assert amount in g.quote(edge.evidence[-1])
    assert "$70" not in g.quote(edge.evidence[-1])
