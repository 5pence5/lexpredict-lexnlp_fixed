"""Contract figures can look like numbering, spelling or page furniture."""

from __future__ import annotations

from decimal import Inexact, Rounded, localcontext

import pytest

from lexnext import extract
from lexnext.compare import compare


@pytest.mark.parametrize(
    ("kind", "line"),
    [
        ("amount", "The Buyer shall pay £{} annually in advance."),
        ("percent", "The commission is {}% of net revenue."),
        ("duration", "Deliver the goods within {} days after receipt."),
        ("number", "The Buyer shall make {} deliveries."),
    ],
)
@pytest.mark.parametrize("reverse", [True, False])
def test_a_changed_value_is_not_the_unchanged_value_in_a_nearby_clause(
    kind: str, line: str, reverse: bool
) -> None:
    def version(first: int) -> str:
        return "\n\n".join(f"{i + 1}. {line.format(first + i)}" for i in range(6))

    before, after = (11, 10) if reverse else (10, 11)
    result = compare(version(before), version(after))
    assert len(result.substantive) == 6
    for i, change in enumerate(result.substantive):
        assert change.kind == kind
        assert change.direction == ("decreased" if reverse else "increased")
        assert change.old_clause
        assert change.new_clause
        assert change.old_clause.label == change.new_clause.label == str(i + 1)
        assert str(before + i) in change.old_text
        assert str(after + i) in change.new_text


@pytest.mark.parametrize("price", ["£20", "20%", "20 days", "20"])
def test_transferring_a_price_or_term_between_clauses_is_not_renumbering(price: str) -> None:
    def version(a: str, b: str) -> str:
        return (
            f"1. Premium. The Buyer shall pay {a}for the first year.\n\n"
            f"2. Deductible. The Buyer shall pay {b}for the first year."
        )

    result = compare(version(price + " ", ""), version("", price + " "))
    assert {(c.old_text, c.new_text) for c in result.substantive} == {(price, ""), ("", price)}


@pytest.mark.parametrize(
    ("old", "new"), [("111111", "1111111"), ("123456", "1233456"), ("10.01", "1001")]
)
def test_a_decimal_point_or_an_extra_digit_is_not_a_spelling_correction(old: str, new: str) -> None:
    line = "The site can have {} page views."
    [change] = compare(line.format(old), line.format(new)).substantive
    assert change.kind == "number"
    assert change.direction == "increased"


@pytest.mark.parametrize(
    ("line", "old", "new"),
    [
        ("The terms are as follows: {}. The Buyer shall pay.", "1", "2"),
        ("The claim is that the Seller: {}) failed to pay.", "1", "2"),
        ("The Buyer shall pay. {} Delivery. The Buyer must collect.", "2.2", "3.3"),
        ('The Buyer shall pay. {} "Goods" means the machinery.', "1.2", "2.3"),
    ],
)
def test_a_renumbered_item_on_the_same_line_remains_layout(line: str, old: str, new: str) -> None:
    assert not compare(line.format(old), line.format(new)).substantive


@pytest.mark.parametrize(
    "line",
    [
        "Maximum: {} units.",
        "The limit is: {}.",
        "Weight: {} kg.",
        "Weight: {} Kilograms",
        "Maximum: {}. Extra amounts charged.",
        "Ratio: {} Agreed Units.",
    ],
)
def test_a_decimal_count_after_a_colon_is_not_an_inline_heading(line: str) -> None:
    [change] = compare(line.format("1.25"), line.format("2.55")).substantive
    assert change.kind == "number"


@pytest.mark.parametrize(
    "line",
    [
        "Effective Date: {}",
        "This Agreement is effective on {}.",
        "The Buyer shall pay on the effective date of {}.",
        "The Seller shall pay an updated amount on {}.",
        "The modified plan must be delivered by {}.",
        "Updated on {} the fee shall increase by 5%.",
        "Version two must be released on {}.",
    ],
)
def test_an_operative_date_near_the_start_is_not_a_version_stamp(line: str) -> None:
    old = line.format("March 1, 2026")
    new = line.format("April 3, 2027")
    [change] = compare(old, new).substantive
    assert change.kind == "date"
    assert change.old_text == "March 1, 2026"
    assert change.new_text == "April 3, 2027"


@pytest.mark.parametrize(
    "label", ["Last updated:", "Modified on", "Last revised", "Version dated", "Updated as of"]
)
def test_explicit_revision_stamps_are_still_layout(label: str) -> None:
    old = f"{label} 5 July 2025\n\n1. The Buyer shall pay £20."
    new = old.replace("5 July 2025", "1 August 2026")
    result = compare(old, new)
    assert not result.substantive
    assert [c.rule for c in result.neutral] == ["tidy.version"]


@pytest.mark.parametrize(
    ("kind", "line"),
    [
        ("amount", "The Buyer shall pay \u00a3{} in fees."),
        ("amount", "The cap is USD {} million."),
        ("percent", "The rate is {}% of revenue."),
        ("duration", "The Tenant shall pay within {} days."),
        ("duration", "The term is {} weeks."),
        ("number", "The site can have {} page views."),
    ],
)
@pytest.mark.parametrize("digits", [4, 28])
def test_the_decimal_context_cannot_hide_a_change_in_the_last_digit(
    kind: str, line: str, digits: int
) -> None:
    a, b = ("1" * digits + ending for ending in (".01", ".02"))
    with localcontext(prec=digits) as context:
        context.traps[Inexact] = context.traps[Rounded] = True
        [change] = compare(line.format(a), line.format(b)).substantive
        assert context.prec == digits
    assert change.kind == kind
    assert change.direction == "increased"
    assert a in change.old_text
    assert b in change.new_text
    assert change.old_value != change.new_value


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("$1234.5600", "$1,234.56"),
        ("\u00a31.234567 million", "\u00a31,234,567"),
        ("1234.560%", "1234.56%"),
        ("12345 weeks", "86415 days"),
        ("12345 years", "148140 months"),
    ],
)
def test_equivalent_figures_keep_the_same_key_at_low_precision(old: str, new: str) -> None:
    with localcontext(prec=3) as context:
        context.traps[Inexact] = context.traps[Rounded] = True
        assert not compare(f"The total is {old}.", f"The total is {new}.").substantive


@pytest.mark.parametrize(
    ("old", "new", "before", "after"),
    [
        ("-$200", "-$100", "-$200", "-$100"),
        ("$-200", "$-100", "-$200", "-$100"),
        ("\u2212£200", "£100", "-£200", "£100"),
        ("USD -200", "USD 100", "-US$200", "US$100"),
        ("-200 euros", "100 euros", "-€200", "€100"),
        ("-5%", "5%", "-5%", "5%"),
        ("\u22125.5 per cent", "-2.0 per cent", "-5.5%", "-2.0%"),
    ],
)
def test_sign_is_part_of_the_figure_and_changes_its_direction(
    old: str, new: str, before: str, after: str
) -> None:
    line = "The adjustment is {}."
    [change] = compare(line.format(old), line.format(new)).substantive
    assert change.kind == ("percent" if "%" in before else "amount")
    assert change.direction == "increased"
    assert (change.old_text, change.new_text) == (old, new)
    assert (change.old_value, change.new_value) == (before, after)


@pytest.mark.parametrize("kind", ["money", "percent"])
def test_a_minus_just_outside_an_extracted_value_still_counts(kind: str) -> None:
    value = "$100" if kind == "money" else "5%"
    a, b = f"The adjustment is -{value}.", f"The adjustment is {value}."
    old = extract(a, locale="en", kinds={kind})
    new = extract(b, locale="en", kinds={kind})
    assert old
    assert new
    [change] = compare(a, b, old_facts=old, new_facts=new).substantive
    assert change.direction == "increased"
    assert change.old_text == "-" + value


@pytest.mark.parametrize("line", ["$10-${}", "£10 -£{}", "10%-{}%", "25-{} euros", "25-{}%"])
def test_a_range_separator_does_not_negate_the_second_value(line: str) -> None:
    old, new = (f"The allowed range is {line.format(n)}." for n in (30, 40))
    [change] = compare(old, new).substantive
    assert change.direction == "increased"
    assert "-" not in change.new_text


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("€1.234,56", "€1,234.56"),
        ("€1.234.567,50", "€1,234,567.50"),
        ("$1 000", "$1,000"),
        ("$1\u00a0000.00", "$1,000"),
        ("2\u202f500,75 EUR", "2,500.75 EUR"),
        ("1 001 dollars", "$1,001"),
    ],
)
def test_separators_in_an_amount_do_not_split_it_into_two_values(old: str, new: str) -> None:
    assert not compare(f"The fee is {old}.", f"The fee is {new}.").substantive


def test_a_price_change_after_a_thousands_separator_keeps_its_cents() -> None:
    [change] = compare("The fee is €1.234,56.", "The fee is €1.234,57.").substantive
    assert change.kind == "amount"
    assert change.direction == "increased"
    assert (change.old_value, change.new_value) == ("€1,234.56", "€1,234.57")
    assert (change.old_text, change.new_text) == ("€1.234,56", "€1.234,57")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Total: -$20", "Total: $20"),
        ("It costs \u2212€50.", "It costs €50."),
        ("Rent: £150", "Rent: €150"),
        ("Rate: -5%", "Rate: 5%"),
        ("Maximum: <10", "Maximum: >10"),
        ("Retainer: 5%", "Retainer: $5"),
    ],
)
def test_a_heading_can_differ_only_by_an_operative_sign(old: str, new: str) -> None:
    assert compare(old, new).substantive


def test_heading_punctuation_alone_still_does_not_change_the_deal() -> None:
    assert not compare("COST OF GOODS", "Cost of Goods.").changes
    assert not compare("Total: €100", "Total: €100.").substantive


@pytest.mark.parametrize(
    ("before", "after"), [("5%", "$5"), ("20", "20%"), ("£30", "30"), ("30 days", "30%")]
)
def test_changing_the_unit_does_not_say_that_the_amount_went_up_or_down(
    before: str, after: str
) -> None:
    template = "The retainer is {}."
    [change] = compare(template.format(before), template.format(after)).substantive
    assert change.kind == "unit"
    assert change.direction == "changed"
    assert change.rule == "value.unit"
    assert change.explained
    assert not change.effects
    assert (change.old_text, change.new_text) == (before, after)
    assert (change.old_value, change.new_value) == (before, after)
    assert before in change.summary
    assert after in change.summary
