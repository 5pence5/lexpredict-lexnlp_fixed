"""The sign and unit of a price can come from its cell and column."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, Inexact, Rounded, localcontext

import pytest

from lexnext import MoneyValue, extract
from lexnext.compare import compare
from lexnext.readers.html import read_html
from lexnext.readers.word import read_versions
from tests.readers.word.build import docx, inserted, para, run, table

PRICE = "Name\tAmount (CAD)\nA\t{}\nB\t$671"


@pytest.mark.parametrize(
    ("before", "after", "shown"),
    [
        ("500", "(600)", "-CAD 600"),
        ("$500", "($500)", "-CAD 500"),
        ("500", "-500", "-CAD 500"),
        ("$500", "\u2212$500", "-CAD 500"),
        ("500", "CAD (500)", "-CAD 500"),
        ("500", "(500 CAD)", "-CAD 500"),
        ("500", "$-500", "-CAD 500"),
        ("500", "negative 500", "-CAD 500"),
        ("+500", "(500)", "-CAD 500"),
        ("$+500", "-$600", "-CAD 600"),
        ("500", "( $1,234.57 )", "-CAD 1,234.57"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_an_accounting_loss_is_a_decrease_even_when_the_digits_increase(
    before: str, after: str, shown: str, reverse: bool
) -> None:
    sides = ((after, shown), (before, "CAD 500"))
    (old, a), (new, b) = sides if reverse else sides[::-1]
    [change] = compare(PRICE.format(old), PRICE.format(new)).substantive
    assert change.kind == "amount"
    assert change.direction == ("increased" if reverse else "decreased")
    assert (change.old_text, change.new_text) == (old, new)
    assert (change.old_value, change.new_value) == (a, b)


@pytest.mark.parametrize(
    ("table_text", "expected"),
    [
        ("Item\tQuantity\tPrice (USD)\nA\t25\t{}\nB\t63\t90", "-US$60"),
        ("Amount (USD)\tItem\n{}\tApples\n80\tOranges", "-US$60"),
        ("| Item | Fee (£) |\r\n| --- | --- |\r\n| 1 | {} |\r\n| 2 | 90 |", "-£60"),
        ("Name\tPrice (EUR)\nOne\t{}\nTwo\t50", "-€60"),
        ("Name\tPrice (EUR)\n\nA\t{}*\n\nB\t50", "-€60"),
        ("Name\tRate (%)\nA\t{}\u2020\nB\t8", "-60%"),
        ("Name\tRate (%)\nA\t{}\nB\t5", "-60%"),
        ("Name\tRate %\nA\t{}", "-60%"),
        ("Name\tDelta\nA\t{}\nB\t$50", "-$60"),
        ("Amount (USD)\nAlpha\t{}\nBeta\t400", "-US$60"),
        ("Fees (GBP)\t{}\t40\nExpenses (USD)\t35\t29", "-£60"),
        ("Name\tCost (GBP)\tNote\nA\t{}\t\nB\t90\t", "-£60"),
        ("\tName\tCost (GBP)\n\tA\t{}\n\tB\t90", "-£60"),
    ],
)
def test_complete_figures_in_their_own_columns(table_text: str, expected: str) -> None:
    [change] = compare(table_text.format("50"), table_text.format("(60)")).substantive
    assert change.kind == ("percent" if "%" in expected else "amount")
    assert change.direction == "decreased"
    assert change.new_value == expected
    assert change.new_text == "(60)"


def test_adjacent_tables_do_not_share_units() -> None:
    rows = "Item\tPrice (GBP)\nA\t60\nItem\tPrice (CAD)\nB\t{}\nC\t42"
    [change] = compare(rows.format("50"), rows.format("(60)")).substantive
    assert (change.old_value, change.new_value) == ("CAD 50", "-CAD 60")


def test_a_sign_change_does_not_join_the_first_price_to_its_heading() -> None:
    rows = "Rate (%)\tService\n{}\tAccounting\n820.00\tOffice"
    [change] = compare(
        rows.format("-379\u202f262.10%"), rows.format("758\u202f525.20%")
    ).substantive
    assert (change.kind, change.direction) == ("percent", "increased")


def test_a_new_column_unit_can_change_the_meaning_of_the_same_digits() -> None:
    rows = "Name\t{}\nA\t5\nB\t6"
    changes = compare(rows.format("Rate (%)"), rows.format("Amount (CAD)")).substantive
    assert [(c.old_value, c.new_value) for c in changes if c.kind == "unit"] == [
        ("5%", "CAD 5"),
        ("6%", "CAD 6"),
    ]


def test_a_quantity_column_does_not_inherit_the_unit_of_a_previous_table() -> None:
    rows = "Item\tPrice (GBP)\nA\t60\nName\tQuantity\nB\t{}\nC\t42"
    result = compare(rows.format("50"), rows.format("(60)"))
    assert not any(c.kind in ("amount", "percent") for c in result.substantive)


def test_a_scaled_price_keeps_the_last_digit_with_callers_precision() -> None:
    rows = "Item\tPrice (USD thousands)\nA\t{}\nB\t120"
    with localcontext(prec=2) as ctx:
        ctx.traps[Inexact] = ctx.traps[Rounded] = True
        [change] = compare(rows.format("(1,250.3001)"), rows.format("(1,250.3002)")).substantive
    assert change.direction == "decreased"
    assert (change.old_value, change.new_value) == ("-US$1,250,300.1", "-US$1,250,300.2")


def test_a_change_of_currency_is_not_a_rise_in_price() -> None:
    [change] = compare(PRICE.format("500"), PRICE.format("(USD 600)")).substantive
    assert change.direction == "changed"
    assert (change.old_value, change.new_value) == ("CAD 500", "-US$600")


def test_supplied_values_keep_their_units_and_an_enclosing_sign() -> None:
    old, new = PRICE.format("500"), PRICE.format("(600)")
    original = extract(old, kinds={"money"}, locale="en")[0]
    before = replace(original, value=MoneyValue(Decimal("500"), "AUD"))
    position = new.index("600")
    after = replace(
        before,
        text="600",
        start=position,
        end=position + 3,
        value=MoneyValue(Decimal("600"), "AUD"),
    )
    [change] = compare(old, new, old_facts=[before], new_facts=[after]).substantive
    assert (change.old_value, change.new_value) == ("AUD 500", "-AUD 600")
    assert change.new_text == "(600)"


def test_a_supplied_fragment_cannot_mask_a_change_elsewhere_in_the_cell() -> None:
    old, new = PRICE.format("($500)"), PRICE.format("($550)")
    [fact] = extract("$5", kinds={"money"}, locale="en")
    at = old.index("$5")
    partial = replace(fact, start=at, end=at + 2)
    [change] = compare(old, new, old_facts=[partial], new_facts=[partial]).substantive
    assert (change.old_value, change.new_value) == ("-CAD 500", "-CAD 550")


def test_a_rising_price_column_is_not_a_contents_list() -> None:
    rows = "Item\tCost (GBP)\n" + "\n".join(f"Item {i}\t{i * 2}" for i in range(1, 18))
    [change] = compare(rows, rows.replace("Item 7\t14", "Item 7\t15")).substantive
    assert (change.old_value, change.new_value) == ("£14", "£15")


@pytest.mark.parametrize("wrapper", ["()", "-"])
def test_a_word_redline_can_change_only_the_sign(wrapper: str) -> None:
    cell = inserted(run(wrapper[0])) + run("500")
    if wrapper == "()":
        cell += inserted(run(")"))
    change = docx(table(["Item", "Amount (CAD)"], ["A", para(cell)], ["B", "90"]))
    versions = read_versions(change, limits=None)
    [found] = compare(versions.old, versions.new, same=versions.same).substantive
    assert found.direction == "decreased"
    assert found.new_value == "-CAD 500"
    assert found.new_text == wrapper[:1] + "500" + wrapper[1:]


def test_an_html_table_preserves_price_signs_after_a_quantity() -> None:
    rows = (
        "<table><tr><th>Item</th><th>Count</th><th>Price (GBP)</th></tr>"
        "<tr><td>A</td><td>5</td><td>{}</td></tr>"
        "<tr><td>B</td><td>15</td><td>500</td></tr></table>"
    )
    old, new = (read_html(rows.format(amt).encode()) for amt in ("£150", "-£150"))
    [change] = compare(old, new).substantive
    assert (change.old_text, change.new_text) == ("£150", "-£150")
    assert change.direction == "decreased"


@pytest.mark.parametrize(
    ("line", "printed"),
    [
        ("Pay {} on delivery.", "$500"),
        ("Fee is {} per unit.", "12%"),
        ("1.\tThe fee is {}.\n2.\tThe penalty is $50.", "$500"),
        ("1.\tPrice\n\t{}\n2.\tScope", "$500"),
        ("1.\tThe price is\n2.\t{}\n3.\tSee above.", "$500"),
    ],
)
def test_parentheses_in_prose_are_not_accounting(line: str, printed: str) -> None:
    assert not compare(line.format(printed), line.format(f"({printed})")).substantive


@pytest.mark.parametrize(
    "line",
    [
        "Section {}\tThe charge is $50.\nSection (2)\tThe charge is $90.",
        "Section\tCost (USD)\n{}\t500\n(2)\t90",
        "Item\tNote\tPrice (CAD)\nA\t{}\t500\nB\t2\t600",
        "Section\tRate (%)\n{}\t35\n(2)\t40",
    ],
)
def test_parenthesised_references_in_other_columns_are_not_losses(line: str) -> None:
    result = compare(line.format("1"), line.format("(1)"))
    assert not any(c.kind in ("amount", "percent") for c in result.substantive)


@pytest.mark.parametrize("price", ["$500", "5%", "500 euros"])
def test_negative_written_outside_a_table(price: str) -> None:
    before, after = f"The adjustment is {price}.", f"The adjustment is negative {price}."
    [change] = compare(before, after).substantive
    assert change.direction == "decreased"
    assert change.new_text == f"negative {price}"
    assert not compare(after, f"The adjustment is -{price}.").substantive


@pytest.mark.parametrize("figure", ["0", "$0.00", "€0"])
def test_zero_is_the_same_on_either_side_of_a_ledger(figure: str) -> None:
    assert not compare(PRICE.format(figure), PRICE.format(f"({figure})")).substantive
