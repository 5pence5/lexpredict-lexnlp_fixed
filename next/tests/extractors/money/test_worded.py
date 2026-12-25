"""Payments given only in words. All sentences are invented."""

from __future__ import annotations

import itertools
import time

import pytest

from lexnext.extractors.money import UnitMismatchError, analyse, percent

FOUND = [
    ("The Hirer shall pay the balance of the Hire Fee on 1 May.", "balance of the Hire Fee", "fee"),
    (
        "The Hirer owes a pro-rated portion of the Annual Rent.",
        "pro-rated portion of the Annual Rent",
        "rent",
    ),
    (
        "The Agent shall refund a pro rata share of the fees paid.",
        "pro rata share of the fees",
        "discount",
    ),
    (
        "Late sums carry interest at the maximum rate permitted by law on demand.",
        "maximum rate permitted by law",
        "interest",
    ),
    ("Interest accrues at the prime lending rate.", "prime lending rate", "interest"),
    ("The agency bills at the prevailing rates.", "prevailing rates", "fee"),
    (
        "Interest at the maximum rate permitted by law shall accrue daily.",
        "maximum rate permitted by law",
        "interest",
    ),
    (
        "Interest at the highest rate allowed under applicable law will be charged.",
        "highest rate allowed under applicable law",
        "interest",
    ),
    (
        "Extra copies are supplied at Oakmere's then current charges.",
        "Oakmere's then current charges",
        "fee",
    ),
    (
        "The Buyer shall pay an amount equal to the purchase price of the lamps.",
        "the purchase price",
        "price",
    ),
]


@pytest.mark.parametrize(("text", "words", "purpose"), FOUND)
def test_found(text: str, words: str, purpose: str) -> None:
    (found,) = [t for t in analyse(text).terms if text[t.start : t.end] == words]
    assert found.term.purpose == purpose
    assert found.purpose_probability < 1


@pytest.mark.parametrize(
    "name",
    [
        "prevailing rate",
        "prevailing rates",
        "current interest rates",
        "prevailing rates of interest",
    ],
)
def test_interest_takes_a_percentage_even_when_rates_are_plural(name: str) -> None:
    (found,) = analyse(f"Interest accrues at the {name}.").terms
    assert found.term.purpose == "interest"
    assert found.term.evaluate({name: percent(5)}) == percent(5, "year")
    with pytest.raises(UnitMismatchError):
        found.term.evaluate({name: 5})


@pytest.mark.parametrize(
    "text",
    [
        "The shares may be sold at prevailing market prices.",
        "Interest is never charged at a rate greater than the highest lawful rate.",
        "Dollars are converted at the current exchange rate.",
        "The unpaid principal balance of the loan is shown in the ledger.",
        "An amount equal to the Service Charge Percentage is held.",
        "The balance of the evidence favours the Tenant.",
    ],
)
def test_not_a_payment(text: str) -> None:
    assert not analyse(text).terms


def test_a_figure_is_read_once() -> None:
    text = "Interest is payable at the prime rate plus 2% per annum."
    terms = analyse(text).terms
    assert all(a.end <= b.start for a, b in itertools.pairwise(terms))
    assert any("2%" in text[t.start : t.end] for t in terms)


def test_long_text_is_read_in_a_moment() -> None:
    text = "interest at the balance of the then current " * 4000
    begin = time.perf_counter()
    analyse(text)
    assert time.perf_counter() - begin < 20
