"""Contract figures can look like numbering, spelling or page furniture."""

from __future__ import annotations

from decimal import Inexact, Rounded, localcontext

import pytest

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
