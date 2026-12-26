# SPDX-License-Identifier: MIT
"""Telling a party to give notice is different from setting a time for giving it."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "action",
    [
        "give at least 30 days' prior written notice",
        "give no less than thirty (30) days\u2019 notice of cancellation",
        "give not less than one month\u2019s written notice",
        "give the Buyer no fewer than ten business days advance notice",
        "provide for at least fifteen (15) days' written notice",
        "provide at least two weeks written notice of termination",
        "pay not less than one month's rent",
        "sell the Goods for at least $500 per month",
        "sell the Goods for a minimum of 500 USD per year",
        "sell the Goods for not less than 200 shares",
        "supply tools for up to 20 workers",
    ],
)
def test_a_limit_on_the_thing_supplied_stays_with_the_verb(action: str) -> None:
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action
    assert not duty.timing


@pytest.mark.parametrize(
    "when",
    [
        "at least thirty (30) days before the Agreement ends",
        "no less than 90 days prior to renewal",
        "within [***] business days after Closing",
        "within the period specified in Section 1.2",
    ],
)
def test_a_deadline_for_giving_notice_is_still_timing(when: str) -> None:
    (duty,) = extract(f"The Seller shall provide written notice {when}.").norms
    assert duty.action.text == "provide written notice"
    assert [t.text for t in duty.timing] == [when]


def test_the_amount_of_notice_can_have_a_separate_deadline() -> None:
    text = (
        "The Seller shall give at least 30 days' written notice to Buyer within 90 days of Closing."
    )
    (duty,) = extract(text).norms
    assert duty.action.text == "give at least 30 days' written notice to Buyer"
    assert [t.text for t in duty.timing] == ["within 90 days of Closing"]


@pytest.mark.parametrize(
    "when",
    [
        "on ten days' notice",
        "on not less than one month's written notice",
        "upon at least thirty (30) calendar days\u2019 prior written notice",
        "by no less than 30 days' written notice to Buyer",
        "on giving 14 days\u2019 notice",
        "by giving the Buyer 14 days written notice",
        "by giving at least three business days' prior written notice to the Lender",
        "immediately upon giving 30 days' written notice",
        "immediately on the giving of not less than 14 days written notice",
    ],
)
def test_notice_can_be_the_time_limit_for_exercising_a_right(when: str) -> None:
    (right,) = extract(f"The Seller may terminate the Lease {when}.").norms
    assert right.kind == "right"
    assert right.action.text == "terminate the Lease"
    assert [t.text for t in right.timing] == [when]
    assert not right.conditions


def test_a_fronted_notice_period_keeps_its_exact_words():
    when = "On giving thirty days' notice"
    text = f"{when}, the Supplier may withdraw."
    (right,) = extract(text).norms
    assert right.action.text == "withdraw"
    (notice,) = right.timing
    assert (notice.start, notice.end, notice.text) == (0, len(when), when)


def test_a_notice_period_ends_before_an_exception():
    when = "immediately on giving 14 days' written notice"
    text = f"The Buyer may terminate {when} unless the Tenant pays."
    (right,) = extract(text).norms
    assert right.action.text == "terminate"
    assert [p.text for p in right.timing] == [when]
    assert [p.text for p in right.exceptions] == ["unless the Tenant pays"]


@pytest.mark.parametrize("tail", ["on giving the order", "on the giving of a certificate"])
def test_an_ordinary_object_of_giving_is_not_a_notice_period(tail):
    action = f"confirm the transaction {tail}"
    (duty,) = extract(f"The Seller must {action}.").norms
    assert duty.action.text == action
    assert not duty.timing


def test_a_duration_does_not_turn_a_place_into_a_deadline() -> None:
    text = "The Seller shall supply products within the Territory for at least 5 years."
    (duty,) = extract(text).norms
    assert duty.action.text == "supply products within the Territory"
    assert [t.text for t in duty.timing] == ["for at least 5 years"]


def test_a_duration_can_limit_a_ban() -> None:
    text = "The Buyer shall not use the Equipment for more than sixty (60) days from delivery."
    (ban,) = extract(text).norms
    assert ban.kind == "prohibition"
    assert ban.action.text == "use the Equipment"
    assert [t.text for t in ban.timing] == ["for more than sixty (60) days from delivery"]


def test_a_duration_does_not_hide_the_means_or_the_deadline() -> None:
    text = (
        "The Seller may extend the Lease for up to three years by written agreement "
        "before the Expiration Date."
    )
    (right,) = extract(text).norms
    assert right.action.text == "extend the Lease for up to three years by written agreement"
    assert [t.text for t in right.timing] == ["for up to three years", "before the Expiration Date"]
