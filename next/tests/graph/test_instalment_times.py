# SPDX-License-Identifier: MIT
"""An express payment schedule can continue past the end of the duty quote."""

from datetime import date
from decimal import Decimal

import pytest

from lexnext import MoneyValue, extract
from lexnext.graph import ContractGraph, Facts, Length, Query, build_graph, facts_from_result, find

from .test_read_result import Builder, only


def _read(text):
    facts = Facts.from_json(facts_from_result(extract(text, locale="en")).to_json())
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    return facts, graph


def test_payment_events_keep_exact_quotes_and_stop_before_the_next_heading():
    rows = (
        "25% Deposit ($250) to be paid at the start of the project. "
        "50% ($500) to be paid upon completion of Milestone #1. "
        "25% ($250) to be paid upon completion of Milestone #2."
    )
    text = (
        f"The Buyer shall pay the Seller: {rows}\n\n*Delivery Schedule\nMilestone #2 - May 1, 2030."
    )
    facts, graph = _read(text)
    duty = only(facts.norms)
    expected = [
        "at the start of the project",
        "upon completion of Milestone #1",
        "upon completion of Milestone #2",
    ]
    assert [text[slice(*span)] for span in duty.timing] == expected
    assert [n.label for n in graph.targets(duty.id, "due")] == expected
    assert not find(graph, Query(due_by=date.max)).matches
    match = only(find(graph, Query()).matches)
    assert only(match.amounts).text.endswith(rows)
    assert all(graph.quote(q.span) == q.text for q in match.deadlines)


def test_blanked_prices_do_not_hide_the_stated_payment_times():
    text = (
        "The Buyer shall pay the Seller as follows: (i) $[***] payable on the Effective Date; "
        "(ii) $[***] payable within 5 days of delivery; "
        "and (iii) $[***] payable within 10 days of inspection."
    )
    facts, graph = _read(text)
    duty = only(facts.norms)
    assert [text[slice(*p)] for p in duty.timing] == [
        "on the Effective Date",
        "within 5 days of delivery",
        "within 10 days of inspection",
    ]
    times = graph.targets(duty.id, "due")
    assert [t.attrs.get("value") for t in times] == [None, 5, 10]
    assert not find(graph, Query(within=Length(4, "day"))).matches
    assert only(find(graph, Query(within=Length(5, "day"))).matches).duty == duty.id


def test_shares_without_currency_keep_both_times_once():
    text = "Buyer shall pay: 20% within 3 days of signing; 80% within 7 days of delivery."
    facts, graph = _read(text)
    duty = only(facts.norms)
    assert [n.attrs["value"] for n in graph.targets(duty.id, "due")] == [3, 7]
    assert len(duty.timing) == 2


@pytest.mark.parametrize(
    ("first", "second", "matches"),
    [
        ("on signing", "by June 5, 2030", True),
        ("on acceptance", "before June 6, 2030", True),
        ("on receipt of an order", "on receipt of a notice dated June 1, 2030", False),
        ("upon completion", "on or after June 1, 2030", False),
        ("on signing", "before 4 p.m. on June 6, 2030", False),
    ],
)
def test_the_second_row_can_supply_a_calendar_cutoff_but_only_as_an_upper_limit(
    first, second, matches
):
    text = f"The Buyer shall pay: $100 {first}; $200 {second}."
    facts, graph = _read(text)
    assert [text[slice(*p)] for p in only(facts.norms).timing] == [first, second]
    assert bool(find(graph, Query(due_by=date(2030, 6, 5))).matches) == matches


@pytest.mark.parametrize(
    ("action", "rows"),
    [
        ("pay", "$100 on signing; or $200 on delivery."),
        ("pay", "$100 on signing; $200 on delivery; alternatively pay in kind."),
        ("pay", "$100 on signing; $200 on delivery if approved."),
        ("pay", "$100 on signing; $200 within 5 days unless extended."),
        ("pay", "$100 on signing. Fees: $200 on delivery."),
        ("pay the following rates", "$100 on signing; $200 on delivery."),
        ("pay an estimated sum", "$100 on signing; $200 on delivery."),
        ("record", "$100 on signing; $200 on delivery."),
    ],
)
def test_an_alternative_condition_or_reference_is_not_a_schedule(action, rows):
    lead = f"The Buyer shall {action}"
    b = Builder(f"{lead}: {rows}")
    b.add("obligation", lead, action=action)
    b.add("money", "$100", MoneyValue(Decimal(100), "USD"))
    b.add("money", "$200", MoneyValue(Decimal(200), "USD"))
    assert not only(b.facts().norms).timing


def test_no_row_crosses_another_duty():
    text = "The Buyer shall pay: $100 on signing; $200 on delivery."
    b = Builder(text)
    b.add("obligation", "The Buyer shall pay", action="pay")
    b.add("obligation", "$200 on delivery", action="$200")
    b.add("money", "$100", MoneyValue(Decimal(100), "USD"))
    b.add("money", "$200", MoneyValue(Decimal(200), "USD"))
    assert not b.facts().norms[0].timing


def test_the_date_inside_a_longer_condition_does_not_set_the_payment_time():
    text = "The Buyer shall pay: $100 on signing; $200 on delivery."
    b = Builder(text)
    b.add("obligation", text, action="pay", condition="$200 on delivery")
    b.add("money", "$100", MoneyValue(Decimal(100), "USD"))
    b.add("money", "$200", MoneyValue(Decimal(200), "USD"))
    assert only(b.facts().norms).timing == (b.at("on signing"),)
