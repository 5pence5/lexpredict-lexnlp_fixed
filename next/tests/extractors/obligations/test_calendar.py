# SPDX-License-Identifier: MIT
"""Keep dates and clock times with their actions, including lists and passive clauses."""

import pytest

from lexnext.extractors.obligations import Span, extract
from lexnext.extractors.obligations.engine import ActionFinisher


@pytest.mark.parametrize(
    "when",
    [
        "by Friday, May 1, 2026",
        "on or after 1st May 2026",
        "on 2026-05-01",
        "on 1st of May",
        "before Jan. 5, 2027",
        "by 5:00 p.m. Eastern Time on 1 May",
        "at 11.30 am on Wednesday, May 5, 2027",
        "by 4.00p.m. on the Closing Date",
        "not later than 17:00 UTC+01:00 on 1 May",
        "by \u0661\u0667:\u0663\u0660 UTC on \u0661 May \u0662\u0660\u0662\u0667",
        "by the last business day of every month",
        "at 5:00 p.m. every Friday",
        "at 11:00 GMT-07:00 on the third Wednesday of each month",
    ],
)
@pytest.mark.parametrize(
    "clause", ["shall {} pay the Fee", "shall, {}, pay the Fee", "shall pay the Fee {}"]
)
def test_complete_calendar_time_stops_at_the_action(when: str, clause: str) -> None:
    text = f"The Buyer {clause.format(when)}."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.trigger.text == "shall"
    assert duty.action.text == "pay the Fee"
    start = text.index(when)
    assert duty.timing == (Span(start, start + len(when), when),)


@pytest.mark.parametrize(
    ("clause", "actor", "when"),
    [
        ("by Friday at 5pm by the Buyer", "the Buyer", "by Friday at 5pm"),
        ("by 17:00 by the Tenant", "the Tenant", "by 17:00"),
        ("by the Seller on 1 May", "the Seller", "on 1 May"),
        ("by the close of business on Friday", None, "by the close of business on Friday"),
    ],
)
def test_the_clock_does_not_pay_the_bill(clause: str, actor: str | None, when: str) -> None:
    (duty,) = extract(f"The Fee shall be paid {clause}.").norms
    assert (duty.bearer.text if duty.bearer else None) == actor
    assert [p.text for p in duty.timing] == [when]


@pytest.mark.parametrize(
    "when",
    [
        "between the hours of 9:00 a.m. and 5:00 p.m.",
        "from 9:00am-5:00pm each working day",
        "at 9:00, 10:00 and 11:00 each day",
        "on March 1, 2027, July 1, 2027, and December 1, 2027",
        "from December 31, 2026, to January 1, 2027",
        "by 5:00 p.m. (New York City time) on the date immediately preceding the Commencement Date",
        "within 30 days from the Closing Date",
        "by the date agreed by the parties",
    ],
)
def test_a_schedule_or_an_anchor_stays_whole(when: str) -> None:
    (duty,) = extract(f"The Buyer shall process requests {when}.").norms
    assert duty.action.text == "process requests"
    assert [p.text for p in duty.timing] == [when]


def test_a_due_date_can_repeat() -> None:
    (duty,) = extract("The Fee is due June 1 for each Contract Year.").norms
    assert duty.action.text == "due"
    assert [p.text for p in duty.timing] == ["June 1 for each Contract Year"]


def test_a_date_between_a_verb_and_its_object_keeps_both() -> None:
    (duty,) = extract("The Buyer shall deliver by May 5 all Goods.").norms
    assert duty.action.text == "deliver by May 5 all Goods"
    assert [p.text for p in duty.timing] == ["by May 5"]


def test_a_clock_does_not_open_a_list_or_hide_the_next_sentence() -> None:
    text = "The Buyer shall pay the Fee by 5:00 p.m. The Seller shall ship the Goods."
    first, second = extract(text).norms
    assert first.action.text == "pay the Fee"
    assert [p.text for p in first.timing] == ["by 5:00 p.m."]
    assert second.bearer is not None
    assert second.bearer.text == "The Seller"
    assert second.action.text == "ship the Goods"
    assert not second.timing


def test_a_clock_in_each_list_item() -> None:
    text = "The Buyer shall: (a) pay the Fee by 5:00 p.m.; (b) deliver the Goods by 6:00 p.m."
    first, second = extract(text).norms
    assert first.action.text == "pay the Fee"
    assert [p.text for p in first.timing] == ["by 5:00 p.m."]
    assert second.action.text == "deliver the Goods"
    assert [p.text for p in second.timing] == ["by 6:00 p.m."]


def test_clock_before_a_short_model_action_keeps_the_offsets() -> None:
    text = "The Buyer shall, by 17:00, pay the Fee by Friday. The Seller shall ship."
    start = text.index("pay")
    action = Span(start, start + len("pay the"), "pay the")
    finished = ActionFinisher(text).finish(start, action)
    assert finished == Span(start, start + len("pay the Fee"), "pay the Fee")


@pytest.mark.parametrize(
    "words",
    [
        "at 1:10 scale",
        "at a ratio of 1:10",
        "under Section 5:00",
        "under Section 11.30",
        "at 11.30",
        "at 5.5 pm",
        "at 13.30 pm",
        "at EUR 11.30",
        "at $5.00",
        "by Friday Holdings",
        "on Monday.com",
        "by mail",
        "at 5:60",
    ],
)
def test_names_references_and_amounts_stay_in_the_action(words: str) -> None:
    (duty,) = extract(f"The Buyer shall order the Goods {words}.").norms
    assert duty.action.text == f"order the Goods {words}"
    assert not duty.timing
