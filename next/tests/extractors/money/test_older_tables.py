"""Tables with one caption, two currencies or older currencies. All are invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.money.read import Reader


def read(text: str) -> list[tuple[str, str]]:
    return [
        (f"{m.quantity.value.normalize():f}", m.currency or "")
        for m in Reader(text).mentions()
        if m.form == "money" and m.quantity
    ]


def cells(*words: str) -> str:
    return "\n\n".join(words) + "\n\n"


def test_one_caption_over_years() -> None:
    table = cells(
        *("The grant is £9 million.", "Table 1", "(£ million)", "2031-32", "2032-33", "Total"),
        *("Northmoor", "2.5", "0.5", "3.0", "Eastmoor", "4.0", "-", "4.0"),
    )
    values = [value for value, _ in read(table)]
    assert values == ["9000000", "2500000", "500000", "3000000", "4000000", "4000000"]


def test_two_currencies_with_footnotes() -> None:
    table = (
        "Date Amount (USD)1 Amount (GBP)2\n\n"
        "20 May 2031 7,052.29 4,887.01\n\n30 May 2032 1,014,755.57 401,824.57\n\nNotes follow."
    )
    assert read(table) == [
        ("7052.29", "USD"),
        ("4887.01", "GBP"),
        ("1014755.57", "USD"),
        ("401824.57", "GBP"),
    ]


def test_negative_entries_under_adjacent_currency_headings() -> None:
    for separator in ("\n", "\r\n", "\r"):
        table = separator.join(
            (
                "Date Amount (USD)[1] Amount (GBP)2",
                "",
                "20 May 2031 (7,052.29) -4,887.01",
                "30 May 2032 1,014,755.57 401,824.57",
                "Notes follow.",
                "30 May 2033 2,000.00 5,000.00",
            )
        )
        assert read(table) == [
            ("-7052.29", "USD"),
            ("-4887.01", "GBP"),
            ("1014755.57", "USD"),
            ("401824.57", "GBP"),
        ]


def test_cents_are_about_one_column() -> None:
    table = cells(
        *("The bond is $500.", "Column 1", "Column 2", "Tons a year", "Rate expressed in cents"),
        *("150,000", "11.75", "300,000", "5.70", "450,000", "4.95", "600,000", "3.80"),
    )
    assert [value for value, _ in read(table)] == ["500", "0.1175", "0.057", "0.0495", "0.038"]


def test_slashes_between_cells() -> None:
    row = "(ECU) // 1985 // 1986 // // // // // // // - staff // 1 150 // 24 002 // 23 900 // - //"
    assert read(row) == [("1150", "XEU"), ("24002", "XEU"), ("23900", "XEU")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a payment of £NZ 41,900", ("41900", "NZP")),
        ("a payment of £A4,660", ("4660", "AUP")),
        ("a grant of 200 000 ECU", ("200000", "XEU")),
        ("a payment of Can $16,800", ("16800", "CAD")),
    ],
)
def test_older_currencies(text: str, expected: tuple[str, str]) -> None:
    assert read(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "The fee is £500.\n\n1 High Street\n\nLondon SW1P 9ZZ\n\n",
        "In the matter of Oakmere Ltd, MUR 7123.",
    ],
)
def test_not_money(text: str) -> None:
    assert read(text) in ([], [("500", "GBP")])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a rent of two shillings per acre", [("0.1", "GBP")]),
        ("a rent of two shillings and sixpence per acre", [("0.125", "GBP")]),
        ("a rent of three pounds, ten shillings and six pence", [("3.525", "GBP")]),
        ("a fee of five hundred shillings under the law of Kenya", [("500", "KES")]),
        ("cover of five (5) million pounds", [("5000000", "GBP")]),
        ("Track 504,000\n£ 10,726,000 in all", [("10726000", "GBP")]),
        ("Item and cost £\n1. Track laying", []),
    ],
)
def test_written_amounts(text: str, expected: list[tuple[str, str]]) -> None:
    assert read(text) == expected


@pytest.mark.parametrize(
    ("words", "value"),
    [
        ("three pounds sterling and fifty pence", "3.5"),
        ("one British pound and one penny", "1.01"),
        ("three pounds and twenty five pence", "3.25"),
        ("three pounds, 50 pence", "3.5"),
        ("three pounds and sixpence", "3.025"),
        ("three pounds, six shillings and three pence", "3.3125"),
    ],
)
def test_the_units_decide_whether_pence_are_decimal(words: str, value: str) -> None:
    assert read(f"The fee is {words}.") == [(value, "GBP")]


def test_pence_do_not_make_a_weight_elsewhere_in_the_text_money() -> None:
    assert read("The parcel weighs ten pounds. Postage is two pounds and 50 pence.") == [
        ("2.5", "GBP")
    ]


def test_a_figure_printed_in_full_under_millions() -> None:
    table = (
        "Table 1          2031-32         Total\n($m)\n"
        "Budget       $13,902,600*   $13,902,600\nGrant         $4,925,600    $4,925,600\n"
    )
    assert {value for value, _ in read(table)} == {"13902600", "4925600"}


def test_a_year_does_not_take_the_sign_below_it() -> None:
    table = "October 2031\n\n $ 15,173,000\n\nNovember 2031\n\n $ 14,609,000\n\n2032\n\n $ 900\n"
    assert [value for value, _ in read(table)] == ["15173000", "14609000", "900"]
