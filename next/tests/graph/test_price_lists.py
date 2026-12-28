# SPDX-License-Identifier: MIT
"""Keep prices next to their own time or role even after a sentence break."""

import re
from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    Amount,
    Facts,
    build_graph,
    describe,
    facts_from_result,
)

from .helpers import norm

_ROWS = "25% ($250) on signing. 75% ($750) on delivery."
_RATES = "Engineer £150/hr. Analyst £100/hr. Assistant £50/hr."
_LEAD = "Nile shall pay Orla"
_TOTAL = "Total fee: $1000. Payment schedule: "


def _facts(words=_ROWS, *, verb="pay Orla", before="", after="", long=False):
    duty = "Nile shall " + verb
    text = before + duty + ": " + words + after
    utterance = text[len(before) : len(text) - len(after)].strip(".") if long else duty
    figures = []
    for i, m in enumerate(re.finditer(r"(\d+(?:\.\d+)?)%|([$£€])(\d+(?:\.\d+)?)(/hr|/day)?", text)):
        share, currency, price, per = m.groups()
        figures.append(
            Amount(
                id=f"a{i}",
                start=m.start(),
                end=m.end(),
                kind="percent" if share else "rate" if per else "fixed",
                value=price or share,
                currency={"$": "USD", "£": "GBP", "€": "EUR"}.get(currency),
                per={"/hr": "hour", "/day": "day"}.get(per),
            )
        )
    n = norm(text, "n", utterance, bearer="Nile", action=utterance.removeprefix("Nile shall "))
    return Facts(doc="d", text=text, amounts=tuple(figures), norms=(n,))


def _answer(facts):
    graph = build_graph(facts)
    return describe(graph, "n", consequences=False)


@pytest.mark.parametrize(
    "rows",
    [
        _ROWS.replace("$750", "€750"),
        _ROWS.replace("75%", "if approved, 75%"),
        _ROWS.replace("on delivery", "when the rates change"),
        _ROWS.replace("($250)", "$250"),
        _ROWS.replace("75%", "Nile shall pay 75%"),
        _ROWS.replace("75%", "or 75%"),
        "50% ($500) on signing.",
        "25% ($250) on signing. 25% ($250) at delivery. 50% on renewal.",
    ],
)
def test_ambiguous_incomplete_or_conditional_rows_are_not_a_price_list(rows):
    assert not _answer(_facts(rows)).amounts


@pytest.mark.parametrize(
    "rows",
    [
        _RATES.replace("£100", "€100"),
        _RATES.replace("£50/hr", "£50/day"),
        _RATES.replace("£150/hr", "£150"),
        _RATES.replace("Engineer", "Example"),
        _RATES.replace("Analyst", "Orla must pay"),
    ],
)
def test_an_unrelated_figure_or_unit_breaks_a_list_of_rates(rows):
    assert not _answer(_facts(rows, verb="be paid at the following rates")).amounts


def test_another_action_starts_before_the_second_row():
    f = _facts()
    other = norm(f.text, "n2", "75% ($750) on delivery", action="75% ($750)")
    graph = build_graph(replace(f, norms=(*f.norms, other)))
    assert not graph.out("n", "amount")


@pytest.mark.parametrize(
    "rows",
    [
        "$100 on signing; $100 on delivery; or $50 on return.",
        "$100 on signing; $200 on delivery; instead pay in kind.",
        "$100 on signing; $100 on delivery if accepted.",
        "$100 on signing; $100 on delivery, subject to inspection.",
        "$100 on signing; $100 on delivery; unless agreed otherwise.",
        "$100 on signing; $100 on delivery; but only when title passes.",
        "$100 on signing; $100 on delivery; provided that the goods pass inspection.",
        "$100 on signing; 20% on delivery.",
        "$100 on signing; £200 on delivery.",
        "$100 on signing; $200 on delivery; $100 per day of delay.",
        "$100 on signing; $200 on delivery; $300.",
        "$100 on signing; $200 on delivery; USD 100 on return.",
        "$100 on signing; $200 on delivery; 50% of the balance on acceptance.",
    ],
)
def test_other_charges_and_partial_schedules_cannot_create_an_implied_total(rows):
    assert not _answer(_facts(rows, before=_TOTAL)).amounts


def test_an_amount_in_an_exception_cannot_turn_into_an_instalment():
    f = _facts("$100 on signing; $200 on delivery.")
    first = f.amounts[0]
    n = replace(f.norms[0], exceptions=(first.range,))
    assert not _answer(replace(f, norms=(n,))).amounts


def test_a_qualifier_after_the_last_row_prevents_assuming_an_unconditional_schedule():
    contract = (
        _TOTAL + _LEAD + " as follows: $300 by 12 May 2027; and $700 by 19 May 2027; "
        "provided that the goods pass inspection."
    )
    facts = facts_from_result(extract(contract, locale="en"))
    graph = build_graph(facts)
    (duty,) = facts.norms
    assert not graph.out(duty.id, "amount")
    assert not graph.out(duty.id, "due")


@pytest.mark.parametrize(
    "rows",
    [
        "$100 on signing or $400 on delivery.",
        "$100 on signing and $400 on delivery or $10 on request.",
        "$100 on signing, alternatively $400 on delivery.",
        "$100 on signing and $400 on delivery if accepted.",
        "$100 on signing and $400 on delivery, or as otherwise agreed.",
        "$100 on signing and $400 on delivery, and $500.",
        "$100 on signing and $400 on delivery, $50 per day.",
        "$100 on signing, $400 on delivery and £10 on acceptance.",
        "$100 on signing and $400 on delivery of $700 in equipment.",
        "$100 on signing and $400 on delivery, subject to approval.",
    ],
)
def test_a_comma_or_and_cannot_hide_a_qualifier_or_another_amount(rows):
    assert not _answer(_facts(rows, verb="pay Orla as follows")).amounts


@pytest.mark.parametrize(
    "verb",
    [
        "pay Orla $500 in three instalments",
        "pay $500 in 4 installments",
        "pay €500 in two instalments",
    ],
)
def test_a_different_currency_or_missing_instalment_cannot_validate_the_total(verb):
    f = _facts("$100 on signing and $400 on delivery.", verb=verb)
    graph = build_graph(f)
    assert not any(e.rule == "instalments" for e in graph.out("n", "amount"))


def test_a_figure_qualifying_the_payer_is_not_a_total():
    f = _facts(
        "$100 on signing and $400 on delivery.", verb="pay Orla for orders above $450 as follows"
    )
    assert not any("add up" in note for note in _answer(f).notes)


@pytest.mark.parametrize(
    "rows",
    [
        "Setup: $10.",
        "Setup: $10. Setup: $20.",
        "Setup: $10, or training: $30.",
        "Setup: $20. Maximum: $25.",
        "Setup: $20. Sales tax: $2.",
        "Setup: $10. Optional training: $40.",
        "Setup: $10; Training: $40; Total: $50.",
        "Setup: $10; Training: $40, subject to approval.",
        "Setup: $10; Training: $40; Additional service: TBD.",
        "Setup: $10; Training: $40. Service: -$5.",
        "Setup: $10; Training: $40, less a credit of $5.",
        "Setup: $10; Training: $40 for up to three people.",
        "Setup: $10; Training: $40 unless waived.",
        "Setup: $10 on signing; Training: $40 on delivery.",
        "Setup: $10; or instead license: $10.",
        "Setup: $10; Discount: $5.",
        "Setup: $10; Training: £14.",
        "Setup: $10; Commission: 5%.",
        "Setup: $10; If accepted: $15.",
        "Setup: $10. Pike must pay: $20.",
        "Setup: $10.\n\nTraining: $20.",
        "Setup: $10; Training $40.",
        "Setup: $10. Example: $40.",
        "Setup: $10; Renewal: $30; Training up to $5.",
        "Setup: $10; Renewal: $30; Alternative: $25.",
    ],
)
def test_mixed_or_unclear_fee_lists_do_not_attach_new_prices_to_an_action(rows):
    assert not _answer(_facts(rows, verb="pay the following fees")).amounts


@pytest.mark.parametrize(
    "verb",
    [
        "present the following fees",
        "pay a share of the following fees",
        "pay the following invoices",
        "pay the following fees if asked",
        "pay the following fees unless exempt",
        "pay Orla the following fees to Nile",
        "pay OR the following charges",
        "charge NO additional fees",
        "pay the following charges to No Other",
        "pay the maximum of the following fees",
    ],
)
def test_fees_must_have_a_clear_payment_heading(verb):
    assert not _answer(_facts("Setup: $10. Training: $12.", verb=verb)).amounts


@pytest.mark.parametrize("attr", [{"caution": "Ambiguous."}, {"cap": "100"}, {"value": None}])
def test_capped_or_uncertain_prices_are_not_used_for_a_fee_list(attr):
    facts = _facts("Setup: £10; Review: £11/day.", verb="pay the following fees")
    first, second = facts.amounts
    assert not _answer(replace(facts, amounts=(first, replace(second, **attr)))).amounts
