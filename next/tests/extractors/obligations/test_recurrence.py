# SPDX-License-Identifier: MIT
"""Distinguish a limit on frequency, a ban on the act, and a monetary rate."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "limit",
    [
        "not more than once per year",
        "not less than twice each calendar quarter",
        "no more frequently than once in any 12-month period",
        "at least once in every period of six months",
        "not more than three (3) times a month",
        "at least quarterly",
        "monthly",
        "every other week",
        "on at least a monthly basis",
        "each year",
    ],
)
@pytest.mark.parametrize(
    "clause",
    ["shall {} inspect the Goods", "shall inspect the Goods {}", "shall, {}, inspect the Goods"],
)
def test_frequency_limit_leaves_the_duty_intact(limit: str, clause: str) -> None:
    text = f"The Buyer {clause.format(limit)}."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.trigger.text == "shall"
    assert duty.verb.text == "inspect"
    assert duty.action.text == "inspect the Goods"
    assert [p.text for p in duty.timing] == [limit]
    assert not duty.conditions


def test_limit_on_a_right_precedes_the_actor() -> None:
    text = "Not more often than twice a year, the Buyer may inspect the Goods."
    (right,) = extract(text).norms
    assert right.bearer is not None
    assert right.bearer.text == "the Buyer"
    assert right.kind == "right"
    assert right.action.text == "inspect the Goods"
    assert [p.text for p in right.timing] == ["Not more often than twice a year"]


@pytest.mark.parametrize("limit", ["more than once", "more than once every six months"])
def test_negative_on_the_verb_is_still_a_ban(limit: str) -> None:
    (ban,) = extract(f"The Buyer shall not inspect the Goods {limit}.").norms
    assert ban.kind == "prohibition"
    assert ban.trigger.text == "shall not"
    assert ban.action.text == "inspect the Goods"
    assert [p.text for p in ban.timing] == [limit]


@pytest.mark.parametrize(
    "object_",
    [
        "no more than 500 USD per year",
        "at least $500 per month",
        "a late charge of one percent (1%) per annum",
        "three times the Fee",
        "a monthly service charge",
    ],
)
def test_a_frequency_in_a_price_stays_in_the_action(object_: str) -> None:
    (duty,) = extract(f"The Buyer shall pay {object_}.").norms
    assert duty.action.text == f"pay {object_}"
    assert not duty.timing


@pytest.mark.parametrize(
    "event", ["a claim is received", "a year has passed", "the calendar year ends"]
)
def test_once_can_introduce_a_condition(event: str) -> None:
    (duty,) = extract(f"The Buyer shall pay the Fee once {event}.").norms
    assert duty.action.text == "pay the Fee"
    assert [p.text for p in duty.conditions] == [f"once {event}"]
    assert not duty.timing


def test_two_rates_keep_their_counts() -> None:
    text = "The Supplier shall provide support 24 hours per day, seven (7) days per week."
    (duty,) = extract(text).norms
    assert duty.action.text == "provide support"
    assert [p.text for p in duty.timing] == ["24 hours per day", "seven (7) days per week"]


def test_a_concurrent_limit_keeps_its_qualifier() -> None:
    text = "The Buyer may admit up to five guests at any one time."
    (right,) = extract(text).norms
    assert right.action.text == "admit up to five guests"
    assert [p.text for p in right.timing] == ["at any one time"]


def test_anchored_recurrence_stops_before_the_verb() -> None:
    text = "The Buyer shall every six months from the Effective Date pay the Fee."
    (duty,) = extract(text).norms
    assert duty.action.text == "pay the Fee"
    assert [p.text for p in duty.timing] == ["every six months from the Effective Date"]


def test_a_frequency_between_verb_and_object_does_not_cut_the_action_short() -> None:
    text = "The Buyer shall pay the Seller on a timely basis all sums owed."
    (duty,) = extract(text).norms
    assert duty.action.text == "pay the Seller on a timely basis all sums owed"
    assert [p.text for p in duty.timing] == ["on a timely basis"]


@pytest.mark.parametrize(
    ("schedule", "frequency"),
    [
        ("monthly in arrears", "monthly"),
        ("on the first day of each month (in arrears)", "on the first day of each month"),
    ],
)
def test_payments_in_arrears_keep_their_frequency(schedule: str, frequency: str) -> None:
    (duty,) = extract(f"The Buyer shall pay the Fee {schedule}.").norms
    assert duty.action.text == "pay the Fee"
    assert [p.text for p in duty.timing] == [frequency, "in arrears"]


def test_an_overdue_amount_stays_in_the_action() -> None:
    (duty,) = extract("The Buyer shall pay all sums in arrears.").norms
    assert duty.action.text == "pay all sums in arrears"
    assert not duty.timing
