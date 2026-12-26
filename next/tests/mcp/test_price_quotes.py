"""A literal match can drop the sign or the unit of a price."""

from __future__ import annotations

import pytest

from lexnext import Annotation, Document
from lexnext.mcp.contracts import Contract
from lexnext.mcp.quotes import check_quotes


@pytest.mark.parametrize(
    ("part", "full"),
    [
        ("$500", "$500 per share"),
        ("$500", "$500/hour"),
        ("five hundred dollars", "five hundred dollars per month"),
        ("five percent", "five percent per year"),
        ("5%", "5% per annum"),
        ("£5 per user", "£5 per user\r\nper month"),
        ("-$500", "-$500 per share"),
        ("$500", "($500)"),
        ("12%", "(12%)"),
    ],
)
def test_the_unit_qualifies_the_figure(part: str, full: str) -> None:
    text = f"Label\tAmount (USD)\nFee\t{full}\nTax\t$12\n"
    price, rate = check_quotes(Contract("fees.txt", Document(text)), [part, full])
    assert price["found"] is False
    assert rate["found"] is True
    assert "warning" not in rate


@pytest.mark.parametrize(
    ("part", "full"),
    [
        ("USD [**]", "USD [**] per share"),
        ("five hundred dollars", "five hundred dollars ($500) per share"),
        ("75 bps", "75 bps monthly"),
    ],
)
def test_more_complex_rates_still_show_context(part: str, full: str) -> None:
    text = f"The fee is {full}."
    price, rate = check_quotes(Contract("fees.txt", Document(text)), [part, full])
    assert price["found"] is True
    assert text[slice(*price["at"])] == part
    assert "rate" in price["warning"]
    assert full in text[slice(*price["context_at"])]
    assert rate["found"] is True
    assert "warning" not in rate


def test_an_ellipsis_cannot_silently_drop_the_rate_or_a_condition() -> None:
    text = "The Buyer shall not pay USD [**] per share on signing."
    (quote,) = check_quotes(
        Contract("terms.txt", Document(text)), ["The Buyer shall ... pay USD [**] ... on signing."]
    )
    assert quote["found"] is True
    assert quote["left_out"] == ["not", "per share"]
    assert "not" in quote["warning"]
    assert "rate" in quote["warning"]
    assert text[slice(*quote["context_at"])] == text


@pytest.mark.parametrize(
    ("text", "part", "full"),
    [
        ("Label\tAmount (USD)\nFee\t($500)\nTax\t$12\n", "Fee ($500", "Fee\t($500)"),
        ("(£50) | Refund\n£20 | Tax\n", "£50", "(£50)"),
        (
            "The loss is negative five hundred dollars.",
            "five hundred dollars",
            "negative five hundred dollars",
        ),
        ("The change is minus five percent.", "five percent", "minus five percent"),
    ],
)
def test_omitting_the_sign_changes_the_reading(text: str, part: str, full: str) -> None:
    short, complete = check_quotes(Contract("prices.txt", Document(text)), [part, full])
    assert short["found"] is True
    assert "negative" in short["warning"]
    assert full in text[slice(*short["context_at"])]
    assert complete["found"] is True
    assert "warning" not in complete


@pytest.mark.parametrize(
    ("text", "piece"),
    [
        ("The price ($500) is final.", "$500"),
        ("A deposit of $500 and a fee of $75 per month.", "$500"),
        ("A deposit of five hundred dollars.", "five hundred dollars"),
        ("(3) The annual fee is $500.", "3"),
        ("The terms of Section (5) apply.", "5"),
        ("Name | Section\nA | (3)\nB | (5)\n", "(3)"),
    ],
)
def test_flat_amounts_and_references_still_match(text: str, piece: str) -> None:
    (item,) = check_quotes(Contract("terms.txt", Document(text)), [piece])
    assert item["found"] is True
    assert "warning" not in item


@pytest.mark.parametrize("price", ["$500", "USD [**]"])
def test_a_rate_cannot_run_across_a_missing_page(price: str) -> None:
    text = f"Pay {price}\n\nper share."
    start = text.index("\n")
    gap = Annotation("reading.gap", start, start + 2)
    source = Contract("terms.pdf", Document(text, annotations=(gap,)))
    (item,) = check_quotes(source, [price])
    assert item["found"] is True
    assert "warning" not in item
