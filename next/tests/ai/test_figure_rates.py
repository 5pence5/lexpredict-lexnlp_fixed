"""Keep the sign and the unit of each amount when checking a statement."""

import pytest

from lexnext import Document, Span
from lexnext.ai.evidence import Checker, figures_agree
from lexnext.ai.prompts import Item, Pointed
from lexnext.ai.reading import Mask


@pytest.mark.parametrize(
    ("claim", "quote"),
    [
        ("$500 per hour", "$500 per share"),
        ("$500", "$500 per share"),
        ("$500 per share", "$500"),
        ("USD 500", "$500/month"),
        ("$500 a month", "$500 a year"),
        ("USD 500 per user", "USD 500 per user per month"),
        ("$500 per user per year", "$500 per user per month"),
        ("$500 per calendar day", "$500 per business day"),
        ("$500 per share", "$500 per 100 shares"),
        ("$500 per common share", "$500 per common unit"),
        ("5% per year", "5% per month"),
        ("5 basis points per year", "5 bps per month"),
        ("30 days per year", "30 days per month"),
        ("5% per month", "5% per annum"),
        ("$500 per hour", "$500 per share and $200 per hour"),
        ("$500 per hour", "$500 per share and €500 per hour"),
        ("$500 per hour", "$500 per share and 500 per hour"),
        ("$500 per hour and $500 per day", "$500 per hour"),
        ("500", "-500"),
        ("-500", "500"),
        ("500", "negative 500"),
        ("$500", "−$500"),
        ("$500", "negative USD 500"),
        ("5%", "-5%"),
        ("$500", "− $500"),
        ("$500", "minus $500"),
        ("5%", "- 5%"),
    ],
)
def test_a_different_rate_or_sign_is_unsupported(claim: str, quote: str) -> None:
    assert not figures_agree(f"The price is {claim}.", f"The cost is {quote}.", "")


@pytest.mark.parametrize(
    ("claim", "quote"),
    [
        ("$500 per hour", "USD 500/hour"),
        ("$500 a month", "monthly rent of $500"),
        ("$500 per month", "$500/month"),
        ("$500 per share", "five hundred dollars per Share"),
        ("$500 per user per month", "$500/user/month"),
        ("$5 million per year", "$5,000,000 per annum"),
        ("5% per year", "five percent per annum"),
        ("5.5%", "5.50% per annum"),
        ("$500 per share", "$500 per share and $500 per hour"),
        ("$500", "$500 for the license and $500 per hour for support"),
        ("-$500", "negative USD 500"),
        ("-500", "−500"),
        ("− $500", "negative USD 500"),
        ("minus 5%", "-5%"),
        ("$500 per hour", "$500 hourly"),
        ("5 basis points per year", "5 bps per annum"),
        ("500", "300-500"),
    ],
)
def test_an_equivalent_rate_still_agrees(claim: str, quote: str) -> None:
    assert figures_agree(f"The price is {claim}.", f"Pay {quote}.", "")


def test_a_question_cannot_supply_the_missing_rate() -> None:
    assert not figures_agree("It is $500 per hour.", "Pay $500 per share.", "Is it $500 per hour?")
    assert not figures_agree("It is $500 per hour.", "It applies.", "Is it $500 per share?")
    assert figures_agree("It is $500 per hour.", "It applies.", "Is it $500 per hour?")


def test_the_whole_quote_and_a_numbered_piece_both_check_the_rate() -> None:
    text = "The buyer pays $500 per share."
    claim = "The buyer pays $500 per hour."
    mask = Mask({})
    checker = Checker(mask.view(Document(text)), mask)
    spans = [Span(0, len(text))]
    for result in (
        checker.statement(Item((text,), claim), spans, ""),
        checker.pointed(Pointed((1,), claim), spans, ""),
    ):
        assert isinstance(result, list)
        assert [problem.code for problem in result] == ["figure_not_in_quote"]
