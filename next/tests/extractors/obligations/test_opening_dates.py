# SPDX-License-Identifier: MIT
"""Read a complete date before the actor, even without a comma."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "date",
    [
        "After that date",
        "Before that day",
        "On such date",
        "From this date",
        "By that deadline",
        "After the due date",
        "As of that date",
        "On or after that date",
        "No later than that date",
        "Until 2 April 2029",
        "Prior to the Closing Date",
    ],
)
def test_a_short_name_after_a_date_keeps_its_permission(date: str) -> None:
    text = f"{date} Orla may increase them twice a year."
    (right,) = extract(text).norms
    assert right.kind == "right"
    assert right.bearer is not None
    assert right.bearer.text == text[right.bearer.start : right.bearer.end] == "Orla"
    assert right.action.text == "increase them"
    assert [p.text for p in right.timing] == [date, "twice a year"]


def test_the_limit_and_condition_stay_with_the_permission() -> None:
    text = (
        "After that date Buyer may raise the charge once each year by 4% "
        "if it gives the Dealer thirty days' notice."
    )
    (right,) = extract(text).norms
    assert right.bearer is not None
    assert right.bearer.text == "Buyer"
    assert right.action.text == "raise the charge once each year by 4%"
    assert [p.text for p in right.conditions] == ["if it gives the Dealer thirty days' notice"]
    assert [p.text for p in right.timing] == ["After that date", "once each year"]


def test_a_date_can_also_start_a_ban_on_a_group() -> None:
    (ban,) = extract("From 1 May 2027 contractors can no longer claim expenses.").norms
    assert ban.kind == "prohibition"
    assert ban.bearer is not None
    assert ban.bearer.text == "contractors"
    assert ban.action.text == "claim expenses"
    assert [p.text for p in ban.timing] == ["From 1 May 2027"]


@pytest.mark.parametrize(
    "forecast",
    ["Demand may rise", "Risk may increase by 5%", "the fees may increase", "Supply may drop"],
)
def test_a_forecast_does_not_grant_a_right(forecast: str) -> None:
    assert not extract(f"After that date {forecast}.").norms


def test_a_date_identifying_rules_stays_with_the_object() -> None:
    (duty,) = extract("The Broker shall follow the rules in force as on that date.").norms
    assert duty.action.text == "follow the rules in force as on that date"
    assert not duty.timing
