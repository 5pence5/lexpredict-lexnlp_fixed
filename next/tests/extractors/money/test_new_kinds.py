"""Faults found in kinds of contract that were not read before. Every sentence is invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext import extract
from lexnext.extractors.money import FoundTerm, analyse
from lexnext.extractors.money.expr import Quantity, to_text
from lexnext.extractors.money.plugin import MoneyExtractor


def terms(text: str) -> tuple[FoundTerm, ...]:
    return analyse(text).terms


def kinds(text: str) -> list[str]:
    wanted = MoneyExtractor.spec.kinds - {"money", "percent", "ratio", "number.multiple"}
    return [e.kind for e in extract(text, locale="en") if e.kind in wanted]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("The bidder shall pay Rs.450,000 as a deposit.", "450000"),
        ("The bidder shall pay Rs.5 for the form.", "5"),
        ("The royalty is 27.183 4 cents per tonne.", "0.271834"),
        ("The ticket costs $2~75.", "2.75"),
        ("The rate is $1;200 a year.", "1200"),
        ("The charge is $.50 for a copy.", "0.50"),
        ("The deposit is $5; 200 chairs are included.", "5"),
        ("The fees are 27.183 cents and 4 cents.", "0.27183"),
    ],
)
def test_figures(text: str, value: str) -> None:
    quantity = analyse(text).mentions[0].quantity
    assert quantity is not None
    assert quantity.value == Decimal(value)


@pytest.mark.parametrize("words", ["one-and-one-half", "one and one-half", "one-and-a-half"])
def test_overtime(words: str) -> None:
    (term,) = terms(f"Overtime is paid at {words} times the hourly rate.")
    assert to_text(term.term.formula) == "1.5x × [hourly rate]"  # noqa: RUF001


def test_a_cent_of_a_named_currency() -> None:
    text = "La tarifa es de un centavo de dólar de los Estados Unidos."
    (found,) = [e for e in extract(text, locale="es-CO") if e.kind == "money"]
    assert str(found.value.currency) == "USD"
    assert found.value.amount == Decimal("0.01")


@pytest.mark.parametrize(
    ("text", "per"),
    [
        ("The fee is $3 per arriving passenger.", "arriving passenger"),
        ("The fee is $3 per eligible employee per month.", "eligible employee per month"),
        ("The fee is $3 per adult.", "adult"),
        ("The fee is $3 per adult and $2 per child.", "adult"),
        ("The fee is $5 for each contractual year.", "year"),
        ("The fee is $5 for every month.", "month"),
        ("The fee is $5 for each day of delay.", None),
        ("The fee is $5 for each chair.", None),
    ],
)
def test_units(text: str, per: str | None) -> None:
    assert analyse(text).mentions[0].per == per


@pytest.mark.parametrize(
    ("text", "bounds"),
    [
        (
            "The penalty must not:\n(a) exceed 20,000 dollars; or\n(b) exceed 4% of turnover.",
            ["at_most", "at_most"],
        ),
        ("The fee shall not (a) exceed $5; or (b) exceed $6.", ["at_most", "at_most"]),
        (
            "Tell the Owner if the costs:\n(a) exceed $5; or\n(b) exceed $6.",
            ["more_than", "more_than"],
        ),
        ("The fee shall not be raised; if the costs exceed $6, tell the Owner.", ["more_than"]),
        ("The supplier must hold >92% uptime.", ["more_than"]),
        ("Uptime ≥ 92% is needed.", ["at_least"]),
        ("The defect rate must be <2%.", ["less_than"]),
        ("The defect rate must be <= 2%.", ["at_most"]),
        ("> > $50 is the fee.", ["exact"]),
        ("The monthly pay is as shown below: $3,100.", ["exact"]),
        ("The monthly pay is below $3,100.", ["less_than"]),
    ],
)
def test_limits(text: str, bounds: list[str]) -> None:
    assert [t.term.bound for t in terms(text)] == bounds


def test_a_share_of_time_or_work_is_no_payment() -> None:
    text = "If less than 25% of the fixed term has passed, the tenant shall pay rent of $900."
    assert kinds(text) == ["measure.term", "payment.term"]
    assert kinds("Teaching takes 40% of a lecturer's workload and rent is due.") == ["measure.term"]
    assert kinds("The tenant shall pay 40% of the rent for the term.") == ["payment.term"]


def test_a_distance_is_no_share() -> None:
    assert not analyse("The fence runs for a quarter of a mile.").mentions
    assert analyse("The partner owns a quarter of the business.").mentions


@pytest.mark.parametrize(
    ("text", "purpose"),
    [
        ("The defendant shall pay a civil penalty of $75,000 and damages.", "penalty"),
        ("The Bank gives the Recipient a grant of $5,000,000 for schools.", "grant"),
        ("Each member shall pay 3% of salary into the pension fund.", "contribution"),
        ("The Holder shall pay a commitment charge of 0.5% per annum on the loan.", "fee"),
        ("The Supplier shall pay liquidated damages of $75,000.", "damages"),
    ],
)
def test_purposes_the_wording_settles(text: str, purpose: str) -> None:
    assert terms(text)[0].term.purpose == purpose


def test_a_purpose_needs_a_word_for_it() -> None:
    purposes = {t.term.purpose for t in terms("Item\tAmount\nDesk repair\t$2,000\nTotal\t$2,000\n")}
    assert not purposes & {"principal", "rent", "royalty", "commission", "tax"}


def test_every_deduction_is_taken_off() -> None:
    (term,) = terms("The Company shall pay 3.5% of net sales less returns, discounts and freight.")
    assert (
        to_text(term.term.formula) == "3.5% × [net sales] − [returns] − [discounts] − [freight]"  # noqa: RUF001
    )
    (term,) = terms("The Company shall pay 3% of net sales less returns and taxes shall be extra.")
    assert to_text(term.term.formula) == "3% × [net sales] − [returns]"  # noqa: RUF001


def test_a_band_before_its_rate() -> None:
    text = (
        "Tons per year: first 400,000 tons 6 cents; next 400,000 tons 8 cents; "
        "over 800,000 tons 10 cents."
    )
    (term,) = terms(text)
    assert term.term.evaluate({"number of tons": 1_000_000}).value == 24_000 + 32_000 + 20_000
    (term,) = terms("Pay as follows: first $1,000 of Net Sales: 5%; thereafter 3%.")
    quantity = term.term.evaluate({"Net Sales": Quantity(Decimal(2000), "USD")})
    assert quantity.value == 80


def test_one_sum_for_a_band_is_no_unit_price() -> None:
    found = terms("Rent: first 30 days $500; next 30 days $400.")
    assert [to_text(t.term.formula) for t in found] == ["USD 500", "USD 400"]


@pytest.mark.parametrize(
    "text",
    [
        "Schedule 2: Example of a completed form\nItem\tAmount\nDesk repair\t$2,000\n",
        "Worked example\n\nThe fee for ten days is $2,000.\n",
        "Example: the fee for ten days is $2,000.\n",
        "The fee follows the days. For example, ten days cost no more than $2,000. It is due.",
    ],
)
def test_samples_are_marked(text: str) -> None:
    (term,) = terms(text)
    assert term.is_note
    assert kinds(text) == ["payment.term"]


@pytest.mark.parametrize(
    "text",
    [
        "Example: the fee is due.\nThe fee is $2,000.",
        "Worked example\n\nTen days.\n\n4. Fees\nThe fee is $2,000.",
        "It is due at once, for example by card. The fee is $2,000.",
        "Water samples\nThe fee is $2,000.",
    ],
)
def test_what_follows_a_sample_is_not(text: str) -> None:
    (term,) = [t for t in terms(text) if t.term.formula]
    assert not term.is_note


@pytest.mark.parametrize("mark", ["\t", " | "])
def test_minimum_and_maximum_columns(mark: str) -> None:
    rows = [["Grade", "Minimum", "Maximum"], ["1", "$30", "$40"], ["2", "$35", "$45"]]
    found = terms("Salary table\n" + "\n".join(mark.join(r) for r in rows) + "\n")
    assert [t.term.bound for t in found] == ["at_least", "at_most"] * 2


def test_a_limit_above_a_table_does_not_reach_into_it() -> None:
    found = terms("Grade\tMaximum\tPay\n1\t5\t$30\n")
    assert [t.term.bound for t in found] == ["exact"]
