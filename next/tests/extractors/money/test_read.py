"""Numbers and currencies as people write them. All sentences are invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.extractors.money import Mention, analyse


def only(text: str) -> Mention:
    (mention,) = analyse(text).mentions
    assert mention.quantity is not None
    return mention


@pytest.mark.parametrize(
    ("sample", "kept"),
    [
        ("£4 {}", ["£4"]),
        ("£4 {}s 2d.", ["£4"]),
        ("£7 {}/12.", ["£7"]),
        ("$5 1/{}", ["$5"]),
        ("25 1/{} percent", []),
        ("1/{} USD", []),
        ("$30" + ", 000" * 15, []),
    ],
)
def test_damaged_number_does_not_hide_nearby_amounts(sample: str, kept: list[str]) -> None:
    text = "Pay $20. " + sample.format("9" * 4800) + " Then pay €8."
    assert [text[m.start : m.end] for m in analyse(text).mentions] == ["$20", *kept, "€8"]


def test_repeated_scanned_scales_do_not_hide_later_amounts() -> None:
    text = "one " + "hundred " * 300 + "dollars. A later charge is £20."
    found = only(text)
    assert text[found.start : found.end] == "£20"


@pytest.mark.parametrize("gap", ["\n", "\n\n", "\t", "   "])
def test_scanned_thousands_do_not_join_the_next_cell_or_line(gap: str) -> None:
    text = f"Pay $30,{gap}000"
    found = only(text)
    assert text[found.start : found.end] == "$30"


@pytest.mark.parametrize("space", [" ", "\u00a0", "\u2007", "\u2009", "\u202f"])
@pytest.mark.parametrize(
    ("written", "value", "code"),
    [
        ("€1 234,50", "1234.50", "EUR"),
        ("1 234,50 €", "1234.50", "EUR"),
        ("$1 234", "1234", "USD"),
        ("USD 10 000 000.00", "10000000.00", "USD"),
        ("£12 345.6", "12345.6", "GBP"),
        ("123 456 789,01 CHF", "123456789.01", "CHF"),
    ],
)
def test_spaced_amount_includes_all_groups_and_cents(
    space: str, written: str, value: str, code: str
) -> None:
    amount = written.replace(" ", space)
    text = f"The customer pays {amount} per month."
    found = analyse(text)
    (mention,) = found.mentions
    (term,) = found.terms
    assert text[mention.start : mention.end] == amount
    assert mention.quantity is not None
    assert mention.quantity.value == Decimal(value)
    assert mention.currency == code
    assert term.term.evaluate().value == Decimal(value)


@pytest.mark.parametrize(
    ("text", "amounts"),
    [
        ("$5 500 shares", ["$5"]),
        ("£10 250 days", ["£10"]),
        ("€5 120 bps", ["€5", "120 bps"]),
        ("USD 10 100%", ["USD 10", "100%"]),
        ("€1 234/kg", ["€1 234"]),
        ("£5 010s 6d.", ["£5 010s 6d."]),
        ("$5 001/365", ["$5 001/365"]),
        ("$5 1/2", ["$5 1/2"]),
        ("$5\t500", ["$5"]),
        ("$5\n500", ["$5", "500"]),  # two separate rows
    ],
)
def test_thousands_and_nearby_counts(text: str, amounts: list[str]) -> None:
    assert [text[m.start : m.end] for m in analyse(text).mentions] == amounts


@pytest.mark.parametrize(
    ("text", "value", "currency"),
    [
        ("$1,234.50", "1234.5", "USD"),
        ("US$1.2 billion", "1200000000", "USD"),
        ("£3k", "3000", "GBP"),
        ("$5MM", "5000000", "USD"),
        ("C$10 million", "10000000", "CAD"),
        ("MXN $1,000,000", "1000000", "MXN"),
        ("CHF 1'250'000", "1250000", "CHF"),
        ("EUR 1.234.567,89", "1234567.89", "EUR"),
        ("10 000 €", "10000", "EUR"),
        ("3,5 Mio. EUR", "3500000", "EUR"),
        ("Rs. 5,00,00,000", "50000000", "INR"),
        ("Rs. 2.5 crore", "25000000", "INR"),
        ("Dhs. 1,000", "1000", "AED"),
        ("¥500,000", "500000", "JPY"),
        ("RMB 30 million", "30000000", "CNY"),
        ("25 cents", "0.25", "USD"),
        ("28.5p per kWh, not £1", "0.285", "GBP"),
        ("two and a half million dollars", "2500000", "USD"),
        ("one hundred dollars and eighty-nine cents", "100.89", "USD"),
        ("fifteen thousand and 00/100 Dollars ($15,000.00)", "15000", "USD"),
        ("five million (5,000,000) US Dollars", "5000000", "USD"),
        ("Two Thousand Five Hundred ($2,500.00)", "2500", "USD"),
    ],
)
def test_money(text: str, value: str, currency: str) -> None:
    mention = analyse(f"The price is {text}.").mentions[0]
    assert mention.quantity is not None
    assert (mention.quantity.value, mention.quantity.currency) == (Decimal(value), currency)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("5%", "5"),
        ("0,2%", "0.2"),
        ("325 basis points", "3.25"),
        ("one and one-half percent (1.5%)", "1.5"),
        ("one-half of one percent", "0.5"),
        ("3.15 per cent", "3.15"),
        ("thirty percent (3016)", "30"),  # how scanners read "(30%)"
    ],
)
def test_percentages(text: str, value: str) -> None:
    mention = only(f"The rate is {text} today.")
    assert mention.quantity is not None
    assert mention.quantity.percent == Decimal(value)
    assert not mention.issues


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("Two Hundred Thousand Dollars ($250,000)", "words_and_figures_differ"),
        ("$25,000 (twenty thousand dollars)", "words_and_figures_differ"),
        ("1.5 percent (15%)", "words_and_figures_differ"),
        ("US$10 (Ten Hong Kong Dollars)", "currencies_differ"),
        ("€1.500", "point_read_as_thousands"),
        (" -$500", "minus_sign_before"),
    ],
)
def test_doubts_are_reported(text: str, issue: str) -> None:
    assert only(f"The fee is {text}.").issues == (issue,)


def test_the_other_reading_is_kept() -> None:
    mention = only("The fee is €1.500.")
    assert [q.value for q in mention.alternatives] == [Decimal("1.500")]


def test_a_document_can_say_what_its_dollar_is() -> None:
    found = analyse("All references to $ are to Canadian dollars. The fee is $5.")
    assert found.mentions[-1].currency == "CAD"
    assert found.mentions[-1].currency_basis == "document"
    assert analyse("The fee is $5.", dollar="AUD").mentions[0].currency == "AUD"


@pytest.mark.parametrize(
    ("text", "low", "high"),
    [
        ("$1.5 to $2 million", 1_500_000, 2_000_000),
        ("$5-7 million", 5_000_000, 7_000_000),
        ("between £2m and £4m", 2_000_000, 4_000_000),
    ],
)
def test_ranges(text: str, low: int, high: int) -> None:
    a, b = analyse(f"The fee is {text}.").mentions
    assert (a.range_end, b.range_end) == ("low", "high")
    assert a.quantity is not None
    assert b.quantity is not None
    assert (a.quantity.value, b.quantity.value) == (low, high)


@pytest.mark.parametrize(
    "text",
    [
        "As set out in clause 12.3 and Schedule 4, paragraph 2.1.",
        "This agreement is dated 14 March 2025.",
        "Call the helpdesk on 020 7946 0958.",
        "The goods weigh 500 pounds.",
        "If one of the parties is in breach, the other may serve one notice.",
        "Mix the powder 5 b) and stir.",
    ],
)
def test_other_numbers_are_left_alone(text: str) -> None:
    assert not analyse(text).mentions


def test_separate_amounts_stay_separate() -> None:
    found = analyse("The fee is $5,000 to €6,000, or $5 500 shares under section 4 - 5%.")
    values = [str(m.quantity) for m in found.mentions]
    assert values == ["USD 5,000", "EUR 6,000", "USD 5", "5%"]


def test_blanks_are_found_without_a_value() -> None:
    (mention,) = analyse("The fee is $[***].").mentions
    assert mention.quantity is None
    assert mention.currency == "USD"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("The fee is $250,000,00.", "250000.00"),
        ("It remits _1_% of the Fees.", "0.01"),
        ("A levy of Two Thousand Pounds (L2,000) is due.", "2000"),
        ("The rent is two thousand pounds a year.", "2000"),
        ("It pays $0.07 CND a copy.", "0.07"),
    ],
)
def test_odd_spellings(text: str, value: str) -> None:
    (found,) = analyse(text).mentions
    assert found.quantity is not None
    assert found.quantity.value == Decimal(value)


@pytest.mark.parametrize(
    "text",
    [
        "The width of each half of the marking is fixed.",
        "The file is a £ list with 1080p video.",
        "Results are rounded to the nearest 1/100th of a share.",
        "The load weighs two thousand pounds.",
    ],
)
def test_not_amounts(text: str) -> None:
    assert not analyse(text).mentions


def test_a_fraction_of_a_percent_in_a_rounding_rule() -> None:
    (found,) = analyse("The rate is rounded to the nearest 1/100 of 1%.").mentions
    assert found.quantity is not None
    assert found.quantity.value == Decimal("0.0001")


@pytest.mark.parametrize(
    ("text", "shown", "value", "currency"),
    [
        ("The grant is £71 .8 million now.", "£71 .8 million", "71800000", "GBP"),
        ("The fee is $30 ,000 now.", "$30 ,000", "30000", "USD"),
        ("A fee of $100 US.", "$100 US", "100", "USD"),
        ("A fee of $900 USD\n\n16. The parties agree.", "$900 USD", "900", "USD"),
        ("A rent of £3 10s. 6d. falls due.", "£3 10s. 6d.", "3.525", "GBP"),
        (
            "Pay Eighty Thousand Dollars and No/100's ($80,000.00) now.",
            "Eighty Thousand Dollars and No/100's ($80,000.00)",
            "80000",
            "USD",
        ),
        (
            "Pay Two Thousand Pounds (L2,000) now.",
            "Two Thousand Pounds (L2,000)",
            "2000",
            "GBP",
        ),
    ],
)
def test_the_whole_amount_is_covered(text: str, shown: str, value: str, currency: str) -> None:
    found = only(text)
    assert text[found.start : found.end] == shown
    assert found.quantity is not None
    assert (found.quantity.value, found.quantity.currency) == (Decimal(value), currency)


@pytest.mark.parametrize("text", ["The $ - the lawful currency - is used.", "In USD\n\n8 days."])
def test_a_sign_without_a_figure(text: str) -> None:
    assert not analyse(text).mentions
