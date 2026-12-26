"""Tables that lost their lines or their currency. All are invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.extractors.money import analyse
from lexnext.extractors.money.read import Reader


def money(text: str) -> list[Decimal]:
    return [m.quantity.value for m in Reader(text).mentions() if m.form == "money" and m.quantity]


def cells(*words: str) -> str:
    return "\n\n".join(words) + "\n\n"


def test_bad_figures_in_flattened_tables_are_skipped_individually() -> None:
    damaged = "9" * 4500 + ".00"
    for text, kept in [
        (f"$1,000, {damaged} and 2,000", ["$1,000", "2,000"]),
        (f"$1,000 Acme {damaged} Beta 1,100.00", ["$1,000", "1,100.00"]),
        (
            f"Item Count Price (£) Total (£) Lamps 12 {damaged} 540.00 Desks 5 120.00 600.00",
            ["540.00", "120.00", "600.00"],
        ),
        ("Staff (ECU) // " + "44 000 // " * 14 + "33" + " 000" * 200, ["44 000"] * 14),
    ]:
        assert [text[m.start : m.end] for m in analyse(text).mentions] == kept


READ = {
    "currency only elsewhere": (
        "The deposit is £500.\n\nItem | Price\nLamp | 45.00\nDesk | 1,120.00\n",
        "500 45 1120",
    ),
    "one line under headings": (
        "Item Quantity Unit price (£) Total (£) Chairs 12 45.00 540.00 Desks 5 120.00 600.00",
        "45 540 120 600",
    ),
    "one line after an amount": (
        "Year 1 $10,000 Year 2 11,000 Year 3 12,100 Total 33,100",
        "10000 11000 12100 33100",
    ),
    "a cell on each line": (
        cells("Item", "Qty", "Price (£)", "Chairs", "12", "45.00", "Desks", "5", "120.00"),
        "45 120",
    ),
    "two money columns": (
        cells("Year", "Fee (USD)", "Cap (USD)", "2031", "10,000", "50,000", "2032", "11,000", "-"),
        "10000 50000 11000",
    ),
    "scale in the heading": (
        cells("Site", "Grant (£'000)", "North", "£40", "South", "£55"),
        "40000 55000",
    ),
    "rates": ("Rates (£)\nLabourer 12.50 per hour\nCrane 400.00 per day\n", "12.5 400"),
    "pence": ("Royalty (pence per copy)\nHardback 45\nPaperback 30\n", "0.45 0.3"),
    "caption with a colon": ("Charges in GBP:\nBasic plan: 25.00\nTeam plan: 99.00\n", "25 99"),
    "caption in a sentence": (
        "The Fees are set out below, in US dollars.\n\nPhase One 25,000\nPhase Two 40,000\n",
        "25000 40000",
    ),
    "rows name the unit": (
        "Base rent ($) | 1,000 | 1,100\nParking ($) | 100 | 110\nArea (sq ft) | 900 | 900\n",
        "1000 1100 100 110",
    ),
    "blank last cells": ("Item\tFee (£)\tNote\nA\t100\t\nB\t\tnone\nC\t300\tx\n", "100 300"),
    "printed like money": ("Paid $693,634.00 20,809.02 to the Trustee.", "693634 20809.02"),
    "listed after an amount": (
        "payments of $5,000, 6,000 and 7,500 respectively",
        "5000 6000 7500",
    ),
}


@pytest.mark.parametrize(("text", "expected"), READ.values(), ids=READ)
def test_money_that_borrows_its_currency(text: str, expected: str) -> None:
    assert money(text) == [Decimal(v) for v in expected.split()]


@pytest.mark.parametrize(
    "text",
    [
        "The price is £3.\n\nSite | Units\nLeeds | 4,000\nYork | 5,000\n",
        "The price is £3 for a farm of 1,250.50 acres, or 1,100.25 net.",
        "The price is £3 and the licence fee is PhP 1,250.00 a year.",
        "The price is £3.\n\n" + cells("Number", "Fees", "1", "General", "2", "Payment"),
        "The price is £3.\n\n" + cells("Clause", "Payment", "8.4", "8.5", "8.6", "9.1"),
        "Year 1 £3 Year 2 is 2,000 hours.",
        "£3 per annum\nThe words were added by deed on 29 April 2030\n",
    ],
)
def test_figures_that_are_not_money(text: str) -> None:
    assert money(text) == [3]


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Room SIT 7 and pump SHP 2 are included.", None),
        ("The SHP2 inhibitor and well VES-01.", None),
        ("A fee of KES 500 a day.", "KES"),
        ("The buyer owes KES 5,000.", "KES"),
        ("THB 3 billion", "THB"),
        ("PLN 40 (forty Polish zloty)", "PLN"),
        ("USD 7", "USD"),
    ],
)
def test_a_rare_code_needs_a_reason(text: str, code: str | None) -> None:
    found = [m.currency for m in Reader(text).mentions() if m.form == "money"]
    assert found == ([code] if code else [])


@pytest.mark.parametrize(
    "text",
    [
        "insured for [$ insert amount] per claim",
        "insured for $ .......... per claim",
        "insured for $<Amount> per claim",
        "insured for [£      ] per claim",
        "insured for £XX,XXX per claim",
    ],
)
def test_an_amount_still_to_be_filled_in(text: str) -> None:
    (found,) = Reader(text).mentions()
    assert found.form == "money"
    assert found.quantity is None


def test_dots_that_lead_to_a_figure_are_not_a_blank() -> None:
    assert money("Labourer ........ £12.50\n") == [Decimal("12.50")]
