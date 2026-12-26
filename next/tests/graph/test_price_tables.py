# SPDX-License-Identifier: MIT
"""Schedules can state prices, illustrate them, or just set a filing procedure."""

import re
from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    Amount,
    ContractGraph,
    Facts,
    Reference,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
)

from .helpers import at, clause, norm

_FEES = "Schedule A — Fees\nBand  Price\nBasic  $20\nPremium  $65"
_PAY = "pay the fees set out in Schedule A"


def _facts(action=_PAY, table=_FEES, *, scope=None):
    sentence = "Nile shall " + action
    text = "📃 " + sentence + ".\n\n" + table
    start, end = at(text, "Schedule A")
    cited = clause(text, "Schedule A", table)
    ref = Reference(id="r", start=start, end=end, targets=(cited.id,))
    a = scope or action
    duty = norm(text, "n", "Nile shall " + a, action=a, bearer="Nile")
    amounts = tuple(
        Amount(
            id=f"a{i}",
            start=m.start(),
            end=m.end(),
            kind="percent" if "%" in m[0] else "fixed",
            value=m[0].strip("$€%"),
            currency="USD" if "$" in m[0] else "EUR" if "€" in m[0] else None,
        )
        for i, m in enumerate(re.finditer(r"[$€]\d+|\d+%", text))
    )
    return Facts(
        doc="doc", text=text, norms=(duty,), amounts=amounts, references=(ref,), clauses=(cited,)
    )


def test_a_schedule_is_one_quote_but_each_cell_has_its_own_evidence():
    g = build_graph(_facts())
    for graph in (g, ContractGraph.from_json(g.to_json())):
        edges = graph.out("n", "amount")
        assert [e.target for e in edges] == ["a0", "a1"]
        for e, expected in zip(edges, ("$20", "$65"), strict=True):
            assert e.rule == "price_table"
            assert e.attrs["via"] == "cSchedule A"
            assert [graph.quote(s) for s in e.evidence] == ["Schedule A", expected, _FEES]
            assert cost_of_delay(graph, e.target, 3) is None
        match = describe(graph, "n")
        assert len(match.amounts) == 1
        quote = match.amounts[0]
        assert quote.text == graph.quote(quote.span) == _FEES
        assert quote.clause
        assert "Schedule A" in quote.clause
        assert any("table" in note for note in match.notes)
        assert match.confidence <= edges[0].confidence


@pytest.mark.parametrize(
    "action",
    [
        "pay rates in Schedule A",
        "pay the rates in accordance with Schedule A",
        "pay fixed rates as listed in the attached Schedule A",
        "remit the rates according to Schedule A",
    ],
)
def test_uses_the_price_words(action):
    facts = _facts(action, "Schedule A — Rates\nJanuary $20\nFebruary $40")
    assert len(build_graph(facts).out("n", "amount")) == 2


def test_shares_in_a_flattened_grid_keep_their_column_and_row_headings():
    action = "share the revenue"
    words = action + ", without deductions, as per the attached Schedule A"
    grid = "Revenue  Below threshold  Above threshold  Goods  40% 30%  Services  50% 60%"
    table = "Schedule A. The parties attach the following table. " + grid + ". No refunds."
    for scope in (action, words):
        graph = build_graph(_facts(words, table, scope=scope))
        assert len(graph.out("n", "amount")) == 4
        assert [q.text for q in describe(graph, "n").amounts] == [grid]


@pytest.mark.parametrize("relation", ["subject_to", "notwithstanding", "breach_of"])
def test_an_exception_or_override_does_not_supply_a_fee(relation):
    facts = _facts()
    ref = replace(facts.references[0], relation=relation)
    assert build_graph(replace(facts, references=(ref,))).out("n", "amount") == []


def test_a_reference_inside_a_condition_does_not_set_the_price():
    facts = _facts()
    n = replace(facts.norms[0], conditions=(facts.references[0].range,))
    assert build_graph(replace(facts, norms=(n,))).out("n", "amount") == []


def test_a_reference_to_the_whole_current_clause_cannot_pick_up_later_figures():
    facts = _facts()
    section = replace(facts.clauses[0], start=0)
    assert build_graph(replace(facts, clauses=(section,))).out("n", "amount") == []


def test_the_weakest_source_limits_each_link():
    facts = _facts()
    section = replace(facts.clauses[0], confidence=0.4)
    ref = replace(facts.references[0], confidence=0.7)
    first, second = facts.amounts
    amounts = (replace(first, confidence=0.2), second)
    graph = build_graph(replace(facts, clauses=(section,), references=(ref,), amounts=amounts))
    assert [e.confidence for e in graph.out("n", "amount")] == [0.16, 0.32]
    assert describe(graph, "n").confidence <= 0.16


def test_conflicting_cells_do_not_form_a_table():
    facts = _facts()
    duplicate = replace(facts.amounts[0], id="duplicate")
    graph = build_graph(replace(facts, amounts=(*facts.amounts, duplicate)))
    assert graph.out("n", "amount") == []


def test_do_not_choose_between_an_unresolved_and_a_resolved_reference():
    facts = _facts()
    unknown = replace(facts.references[0], id="missing", targets=())
    for refs in [(unknown,), (unknown, *facts.references), (*facts.references, unknown)]:
        assert build_graph(replace(facts, references=refs)).out("n", "amount") == []


@pytest.mark.parametrize(
    "action",
    [
        "report the fees specified in Schedule A",
        "pay the rent as specified in Schedule A",
        "pay fees subject to Schedule A",
        "pay no fees as set forth in Schedule A",
        "pay fees, if approved as set out in Schedule A",
        "pay the fees and file the report as specified in Schedule A",
        "pay fees and keep a register according to Schedule A",
        "pay the fees by the dates set out in Schedule A",
        "pay the fees to the account set out in Schedule A",
        "pay fees at the address specified in Schedule A",
        "pay the fees. Report the dates as specified in Schedule A",
        "pay the fees, rather than those listed in Schedule A",
        "pay only the fees set out in Schedule A",
        "pay fees as set out in Schedule A or Appendix B",
        "pay fees as set out in Schedule A for illustration only",
        "pay fees and Pine shall work as specified in Schedule A",
        "pay fees not listed in Schedule A",
        "make the fee details available as specified in Schedule A",
        "share the fee report as shown in Schedule A",
        "pay the fees except as specified in Schedule A",
        "pay damages in lieu of fees as shown in Schedule A",
        "pay fees according to the example shown in Schedule A",
    ],
)
def test_nearby_reference_is_not_enough(action):
    assert build_graph(_facts(action)).out("n", "amount") == []


@pytest.mark.parametrize(
    "table",
    [
        "Schedule A — Rents\nEast $20\nWest $40",
        "Schedule A — Fees\nYear 1 $20",
        "Schedule A — Fees\nYear 1 €20\nYear 2 $40",
        "Schedule A — Fee illustration\nBasic $20\nPremium $40",
        "Schedule A — Fees\nBasic $20\nRefunds $40",
        "Schedule A — Fees\nBasic $20\nRenewal notice costs $40",
        "Schedule A — Neither party shall pay fees\nEast $20\nWest $40",
        "Schedule A — Fees\nBasic $20 and $40 for overtime",
        "Schedule A — Fees\nBasic $20\nNile shall pay $40 within a week",
        "Schedule A — Fees\nEast $20\nWest $40. All rates are illustrative.",
        "Schedule A — Fees and deposits\nService $20\nDeposit $40",
        "Schedule A — Fees\nEast $20\nExample\nWest $40",
    ],
)
def test_ambiguous_or_incidental_amounts(table):
    assert build_graph(_facts(table=table)).out("n", "amount") == []


def test_a_shared_opening_does_not_give_the_schedule_to_a_neighbouring_action():
    a, b = "pay fees annually", "pay the fees shown in Schedule A"
    facts = _facts(a + " and " + b)
    duty = facts.norms[0]
    facts = replace(
        facts,
        norms=(
            replace(duty, action=at(facts.text, a)),
            replace(duty, id="other", action=at(facts.text, b)),
        ),
    )
    g = build_graph(facts)
    assert g.out("n", "amount") == []
    assert len(g.out("other", "amount")) == 2


def test_raw_contract_quotes_an_entire_fee_table():
    text = "1. Terms\nNile shall pay the fees specified in Schedule A.\n\n" + _FEES
    f = facts_from_result(extract(text))
    graph = build_graph(f)
    assert len(f.norms) == 1
    match = describe(graph, f.norms[0].id)
    assert [q.text for q in match.amounts] == [_FEES]
