"""Tables where the currency or the scale stands away from the figures. All are invented."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.extractors.money.read import Reader


def money(text: str) -> list[tuple[str, str | None]]:
    return [
        (f"{m.quantity.value:f}", m.currency)
        for m in Reader(text).mentions()
        if m.form == "money" and m.quantity
    ]


FIRST_ROW_HAS_THE_SIGN = """Minimum Deposits
Taxable year Income Proceeds Total
2027 to 2029 $3,150 1 $2,400 $5,550
2030 to 2032 2,900 2 1,500 4,400
2033 3,000 350 3,350
Total 13,300
"""


def test_the_first_row_has_the_sign() -> None:
    expected = "3150 2400 5550 2900 1500 4400 3000 350 3350 13300"
    assert " ".join(v for v, _ in money(FIRST_ROW_HAS_THE_SIGN)) == expected


@pytest.mark.parametrize("label", ["B", "M", "K", "MM"])
def test_next_row_or_column_cannot_supply_a_scale(label: str) -> None:
    table = f"Item | Amount ($)\nA | $1,234\n{label} | 2,000"
    assert money(table) == [("1234", "USD"), ("2000", "USD")]
    assert money(f"Item\tAmount\tBand\nA\t£100\t{label}") == [("100", "GBP")]
    assert money("The fee is $1.2\nmillion.") == [("1200000.0", "USD")]


def test_a_repeated_figure_in_the_next_cell_is_separate() -> None:
    for gap in ("\t", "\n", "\n\n"):
        text = f"£500{gap}(£500)"
        assert [text[m.start : m.end] for m in Reader(text).mentions()] == ["£500", "£500"]
    assert money("Five hundred pounds\n(£500).") == [("500", "GBP")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Item\tPrice ($)\n3\t$ 42", ["$ 42"]),
        ("Item\tPrice (£)\n3\tGBP -100", ["GBP -100"]),
        ("3\t$ 79\tEUR 6", ["$ 79", "EUR 6"]),
        ("3 $ 12 per day", ["$ 12"]),
        ("See section 12\nGBP 12.50", ["GBP 12.50"]),
        ("12\nGBP 12.50", ["12", "GBP 12.50"]),  # two amounts in one column
        ("5 USD 20", ["USD 20"]),
        ("5 USD 10 EUR 20 GBP", ["5 USD", "10 EUR", "20 GBP"]),
        ("1 234\nEUR", ["1 234\nEUR"]),
        ("$1,000 USD 15 days later", ["$1,000 USD"]),
        ("10 USD 5% tax", ["10 USD", "5%"]),
    ],
)
def test_the_currency_belongs_to_the_price_not_the_count(text: str, expected: list[str]) -> None:
    assert [text[m.start : m.end] for m in Reader(text).mentions()] == expected


@pytest.mark.parametrize(
    ("heading", "row", "expected"),
    [
        ("Item Quantity Unit price (£) Total (£)", "Chairs 12 45.00 540.00", ["45.00", "540.00"]),
        ("Year Fee (US$)", "2027 12,000", ["12000"]),
        ("Budget (in thousands of dollars)", "Staff 1,250", ["1250000"]),
        ("Budget ($ millions)", "Staff 12.5", ["12500000"]),
        ("Costs £'000", "Staff 125", ["125000"]),
    ],
)
def test_the_heading_has_the_currency(heading: str, row: str, expected: list[str]) -> None:
    found = [Decimal(v) for v, _ in money(f"{heading}\n{row}\nOther {row.split(' ', 1)[1]}\n")]
    assert found == [Decimal(v) for v in expected] * 2


def test_a_scale_in_the_caption_reaches_signed_figures() -> None:
    text = "(in thousands)\nRevenue $ 1,200 $ 1,400\nCosts 500 600\nProfit $ 700 $ 800\n"
    expected = "1200000 1400000 500000 600000 700000 800000"
    assert " ".join(v for v, _ in money(text)) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Schedule 1\nPhase 1 10,000 units\nPhase 2 12,000 units\n",
        "Milestone Share\nSigning 10%\nDelivery 90%\n",
        "Tenant pays the rent (in dollars) to the Landlord.\nSuite 1,200\nSuite 1,400\n",
        "Page 12\nPage 13\n",
        "Year Quantity\n2027 12,000\n2028 14,000\n",
    ],
)
def test_other_numbers_are_left_alone(text: str) -> None:
    assert money(text) == []


def test_columns_that_are_not_money_stay_out() -> None:
    text = "Hours Rate Total\nDesign 1,200 $90 $108,000\nTesting 1,000 80 80,000\n"
    assert [v for v, _ in money(text)] == ["90", "108000", "80", "80000"]


def test_a_year_heading_is_not_an_amount() -> None:
    assert [v for v, _ in money("Year 1\nSigning $250,000\nLaunch $145,833\nYear 2\n")] == [
        "250000",
        "145833",
    ]


def test_short_lines_split_a_table_into_groups() -> None:
    text = "Number | Fee | Unit cost\n\n5 | £ 96.80 | £19.36\n\n6-9\n\n10 | 155.25 | 15.48\n"
    assert [v for v, _ in money(text)] == ["96.80", "19.36", "155.25", "15.48"]


def test_a_unit_on_a_line_of_its_own_and_gaps_in_a_row() -> None:
    text = "£m\nResource Capital Total\nA B C\n25.481 N/A 28.431\n"
    assert [Decimal(v) for v, _ in money(text)] == [Decimal(25481000), Decimal(28431000)]


def test_percent_columns() -> None:
    text = (
        "Date Minimum Target\n(% of Arrears) (% of Arrears)\nFirst payment\n"
        "30 July 2024 6.7074 Not applicable\n30 May 2025 5.1596 23.218\n"
    )
    found = [m.quantity.percent for m in Reader(text).mentions() if m.quantity]
    assert found == [Decimal("6.7074"), Decimal("5.1596"), Decimal("23.218")]


def test_a_figure_that_starts_with_its_point() -> None:
    text = "Current price | $3.38\nAdd adjustment | + .29\nNew price | $3.67\n"
    assert [Decimal(v) for v, _ in money(text)] == [Decimal(v) for v in ("3.38", ".29", "3.67")]


def test_figures_grouped_with_spaces_between_bars() -> None:
    text = "State | Funds (EUR)\nAlder | 127 197 491\nBirch | 8 613 472\n"
    assert money(text) == [("127197491", "EUR"), ("8613472", "EUR")]


COLUMNS = [
    ("Room | Price (£) | Basis\nHall | 45.00 | per hour\nYard | 9 | per day\n", "45.00 9"),
    ("Item\tPrice ($)\tCount\tTotal ($)\nLamp\t45.00\t10\t450.00\n", "45.00 450.00"),
    ("| Item | Fee | Due |\n|---|---|---|\n| A | £40 | now |\n| B | 15 | later |\n", "40 15"),
    ("All prices are in US dollars.\n\nItem | Price\nLamp | 45.00\nDesk | 1,120\n", "45.00 1120"),
    ("Year | Grant £m | Note\n2031 | 12.5 | paid\n2032 | 13 | due\n", "12500000 13000000"),
    ("Year | Fee in pounds sterling\n2031 | 25000\n2032 | 26000\n", "25000 26000"),
]


@pytest.mark.parametrize(("text", "expected"), COLUMNS)
def test_each_marked_column_is_judged_on_its_own(text: str, expected: str) -> None:
    assert [Decimal(v) for v, _ in money(text)] == [Decimal(v) for v in expected.split()]


@pytest.mark.parametrize(
    "text",
    [
        "Item | Price\nLamp | 45.00\nDesk | 1,120\n",  # no currency anywhere
        "Item | Quantity\nLamp | 45\nDesk | 1,120\n",
        "All prices are in US dollars.\n\nItem | Hours\nLamp | 45\nDesk | 12\n",
        "Team | Share (%)\nNorth | 45 | x\n",
        "1.\tThe Supplier shall deliver.\n2.\tThe Customer shall pay.\n",
    ],
)
def test_columns_that_are_not_money(text: str) -> None:
    assert money(text) == []


def test_a_sign_belongs_to_the_figure_after_it() -> None:
    assert money("Price\n\n$[**]\n\n$ 500\n\n$ -\n\n$ 25\n") == [
        ("500", "USD"),
        ("0", "USD"),
        ("25", "USD"),
    ]
