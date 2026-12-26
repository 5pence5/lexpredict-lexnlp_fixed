# SPDX-License-Identifier: MIT
"""Separate a payment deadline from the payer and the words that impose the duty."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "timing",
    [
        "not later than 30 days after Closing",
        "no later than 1 May 2026",
        "by no later than May 1, 2026",
        "not earlier than the Closing Date",
        "no sooner than 7 May",
        "no more than 15 business days from receipt",
        "not less than one month before Closing",
        "no fewer than five (5) days prior to the Renewal Date",
    ],
)
@pytest.mark.parametrize("frame", [" {} ", " {}, ", ", {}, "])
def test_a_time_limit_between_shall_and_the_verb(timing: str, frame: str) -> None:
    text = f"The Buyer shall{frame.format(timing)}pay the Fee."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.trigger.text == "shall"
    assert duty.action.text == "pay the Fee"
    assert [p.text for p in duty.timing] == [timing]


@pytest.mark.parametrize(
    "date",
    ["March 2, 2026", "7 May", "May 7", "2026-05-07", "12/31/2026", "the Closing Date"],
)
@pytest.mark.parametrize(
    ("clause", "actor"),
    [
        ("shall be paid by {}", None),
        ("shall by {} be paid by the Buyer", "the Buyer"),
        ("shall be paid by the Seller by {}", "the Seller"),
        ("shall be paid by {} by the Tenant", "the Tenant"),
    ],
)
def test_a_month_cannot_owe_money(date: str, clause: str, actor: str | None) -> None:
    (duty,) = extract(f"The Fee {clause.format(date)}.").norms
    assert duty.kind == "obligation"
    assert (duty.bearer.text if duty.bearer else None) == actor
    assert [p.text for p in duty.timing] == [f"by {date}"]


@pytest.mark.parametrize(
    ("sentence", "kind", "timing"),
    [
        ("The Buyer shall not before 1 May 2026 pay the Fee.", "prohibition", "before 1 May 2026"),
        ("The Buyer shall not pay the Fee until Closing.", "prohibition", "until Closing"),
        ("The Buyer may, no later than 1 May, demand payment.", "right", "no later than 1 May"),
        ("The Buyer shall notify the Seller within 1 second.", "obligation", "within 1 second"),
    ],
)
def test_a_time_limit_can_also_apply_to_a_ban_or_a_right(
    sentence: str, kind: str, timing: str
) -> None:
    (rule,) = extract(sentence).norms
    assert rule.kind == kind
    assert [p.text for p in rule.timing] == [timing]


@pytest.mark.parametrize(
    "amount",
    ["not more than $500 per month", "no more than 500 USD per month", "no less than $500 a month"],
)
def test_a_monthly_price_limit_stays_in_the_action(amount: str) -> None:
    (rule,) = extract(f"The Buyer shall pay {amount}.").norms
    assert rule.action.text == f"pay {amount}"
    assert not rule.timing


def test_a_recurrence_can_have_a_separate_start() -> None:
    text = "Each month after the commencement of Work, Contractor shall make a request."
    (rule,) = extract(text).norms
    assert [p.text for p in rule.timing] == ["Each month", "after the commencement of Work"]


def test_a_count_before_an_annual_rate_is_no_time_limit() -> None:
    (rule,) = extract("The Buyer shall supply tools for 100 workers per year.").norms
    assert [p.text for p in rule.timing] == ["per year"]
    assert "for 100 workers" in rule.action.text
