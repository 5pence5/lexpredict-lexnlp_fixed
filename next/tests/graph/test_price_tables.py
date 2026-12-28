# SPDX-License-Identifier: MIT
"""Schedules can state prices, illustrate them, or just set a filing procedure."""

import re
from dataclasses import replace

import pytest

from lexnext.graph import (
    Amount,
    Facts,
    Reference,
    build_graph,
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
