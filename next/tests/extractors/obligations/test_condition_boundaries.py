# SPDX-License-Identifier: MIT
"""The terms governing each action need their full source spans."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("introducer", ["if", "unless"])
@pytest.mark.parametrize(
    "alternative",
    [
        "within 60 days",
        "by 1 May 2027",
        "May 3, 2027",
        "by Friday, May 7, 2027 at 5:00 pm",
        "such longer period, not to exceed 60 days, so long as repairs continue",
    ],
)
def test_an_alternative_period_is_part_of_the_condition(introducer: str, alternative: str) -> None:
    condition = (
        f"{introducer} the Tenant pays within 30 days or, "
        f"if the delay is unavoidable, {alternative}"
    )
    text = f"The Lender may terminate the Lease {condition}."
    (right,) = extract(text).norms
    assert right.action.text == "terminate the Lease"
    expected = right.conditions if introducer == "if" else right.exceptions
    assert [p.text for p in expected] == [condition]
    assert not right.timing
    assert text[expected[0].start : expected[0].end] == condition


def test_an_exception_can_still_follow_the_alternative() -> None:
    condition = (
        "if the Tenant fails to pay within 14 days or, if the Tenant is abroad, within 30 days"
    )
    text = f"The Lender may terminate {condition}, unless the Court orders otherwise."
    (right,) = extract(text).norms
    assert [p.text for p in right.conditions] == [condition]
    assert [p.text for p in right.exceptions] == ["unless the Court orders otherwise"]
    assert not right.timing


def test_a_second_modal_starts_its_own_conditional_duty() -> None:
    text = (
        "The Lender may terminate if the Tenant defaults or, if the delay is unavoidable, "
        "shall give 10 days' notice."
    )
    right, duty = extract(text).norms
    assert (right.kind, right.action.text) == ("right", "terminate")
    assert [p.text for p in right.conditions] == ["if the Tenant defaults"]
    assert duty.kind == "obligation"
    assert [p.text for p in duty.conditions] == ["if the delay is unavoidable"]


@pytest.mark.parametrize(("a", "b"), [("(A)", "(B)"), ("(i)", "(ii)"), ("(a)", "(b)")])
def test_an_uppercase_label_cannot_end_a_condition(a: str, b: str) -> None:
    condition = f"Upon the later of {a} receipt of the Notice or {b} the approval of the Court"
    text = f"{condition}, the Buyer shall pay the Price."
    (duty,) = extract(text).norms
    assert [p.text for p in duty.conditions] == [condition]
    assert duty.action.text == "pay the Price"


@pytest.mark.parametrize(
    "object_words", ["all of its insurance", "the Equipment", "its distribution licences"]
)
def test_an_inserted_condition_does_not_take_the_object_and_deadline(object_words: str) -> None:
    condition = "subject to the Budget and the Cap"
    action = f"maintain, {condition}, {object_words}"
    text = f"The Buyer shall {action} until Closing."
    (duty,) = extract(text).norms
    assert [p.text for p in duty.conditions] == [condition]
    assert [p.text for p in duty.timing] == ["until Closing"]
    assert duty.action.text == action


def test_a_list_in_a_trailing_condition_remains_intact() -> None:
    text = "The Buyer shall maintain insurance subject to the Budget, the Cap and the Policy."
    (duty,) = extract(text).norms
    assert duty.action.text == "maintain insurance"
    assert [p.text for p in duty.conditions] == ["subject to the Budget, the Cap and the Policy"]


def test_the_year_stays_in_each_branch_of_the_condition() -> None:
    condition = (
        "if the payment is unpaid by January 1, 2027 or, "
        "if the due date is extended, by March 1, 2027"
    )
    (right,) = extract(f"The Seller may terminate {condition}.").norms
    assert right.action.text == "terminate"
    assert [p.text for p in right.conditions] == [condition]


def test_serial_limits_inside_an_inserted_condition() -> None:
    condition = "subject to the Budget, the Policy and the Plan"
    action = f"maintain, {condition}, sufficient insurance"
    (duty,) = extract(f"The Buyer shall {action} until Closing.").norms
    assert duty.action.text == action
    assert [p.text for p in duty.conditions] == [condition]
    assert [p.text for p in duty.timing] == ["until Closing"]


@pytest.mark.parametrize(
    "when",
    [
        "At the close of each calendar quarter",
        "Within thirty days of receipt",
        "After March 31, 2027",
        "On Monday at 5:00 p.m.",
    ],
)
def test_the_deadline_after_a_colon_goes_with_the_second_action(when: str) -> None:
    text = (
        "If requested, Orla shall pay a fee computed as follows:\n\n"
        f"{when}, the Seller will calculate the balance."
    )
    payment, calculation = extract(text).norms
    assert [p.text for p in payment.conditions] == ["If requested"]
    assert not payment.timing
    assert payment.action.text == "pay a fee computed as follows"
    assert not calculation.conditions
    (deadline,) = calculation.timing
    assert deadline.text == text[deadline.start : deadline.end] == when
    assert calculation.span.start == deadline.start
    assert calculation.action.text == "calculate the balance"


def test_a_colon_can_introduce_an_exception_to_a_separate_ban() -> None:
    text = (
        "The Seller shall protect the data as follows: Except as required by law, "
        "the Buyer shall not copy the records."
    )
    duty, ban = extract(text).norms
    assert not duty.exceptions
    assert ban.kind == "prohibition"
    assert [p.text for p in ban.exceptions] == ["Except as required by law"]


def test_a_date_before_a_join_stays_with_the_first_clause() -> None:
    text = (
        "Orla shall pay the fee by March 1, 2027, "
        "and the Buyer shall ship parcels on March 3, 2027."
    )
    payment, shipment = extract(text).norms
    assert [p.text for p in payment.timing] == ["by March 1, 2027"]
    assert [p.text for p in shipment.timing] == ["on March 3, 2027"]
