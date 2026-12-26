# SPDX-License-Identifier: MIT
"""An alternative performance period is separate from the action and its conditions."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("join", ["either", "either:", "either\u2014", "either -"])
@pytest.mark.parametrize("marks", [("(a)", "(b)"), ("(i)", "(ii)")])
def test_only_the_fallback_time_depends_on_the_second_condition(
    join: str, marks: tuple[str, str]
) -> None:
    first = "within any time limit specified in the request"
    second = "within four weeks of the request"
    text = (
        f"The Seller must send copies to the Buyer when requested {join} "
        f"{marks[0]} {first}; or {marks[1]} if no time is specified, {second}."
    )
    (duty,) = extract(text).norms
    assert duty.action.text == "send copies to the Buyer"
    assert [p.text for p in duty.counterparties] == ["the Buyer"]
    assert [p.text for p in duty.conditions] == ["when requested", "if no time is specified"]
    assert [p.text for p in duty.timing] == [first, second]
    for part in (*duty.timing, *duty.conditions, duty.action):
        assert text[part.start : part.end] == part.text


def test_a_reference_ends_before_the_list_of_deadlines() -> None:
    action = "provide the records in accordance with paragraph (2) above"
    text = (
        f"The Seller shall {action} either (a) within ten days of the request "
        "or (b) if delayed, by May 2, 2027."
    )
    (duty,) = extract(text).norms
    assert duty.action.text == action
    assert [p.text for p in duty.timing] == ["within ten days of the request", "by May 2, 2027"]
    assert [p.text for p in duty.conditions] == ["if delayed"]


@pytest.mark.parametrize("either", ["", "either "])
def test_labels_do_not_belong_to_the_first_time_or_the_action(either: str) -> None:
    text = (
        f"The Seller shall supply the goods {either}(i) within 10 days of signing "
        "or (ii) within 30 days of approval."
    )
    (duty,) = extract(text).norms
    assert duty.action.text == "supply the goods"
    assert [p.text for p in duty.timing] == [
        "within 10 days of signing",
        "within 30 days of approval",
    ]


@pytest.mark.parametrize("punctuation", ["", ","])
def test_a_choice_between_trigger_events_stays_inside_its_period(punctuation: str) -> None:
    first = f"after five years from filing or{punctuation} if earlier, the date when Orla agrees"
    second = "after a longer period agreed by both parties"
    (right,) = extract(f"Pike may publish the data either (a) {first}; or (b) {second}.").norms
    assert right.action.text == "publish the data"
    assert [p.text for p in right.timing] == [first, second]
    assert not right.conditions


def test_a_single_offset_can_have_two_labelled_trigger_events() -> None:
    when = "within 30 days of either (a) delivery or (b) acceptance"
    (duty,) = extract(f"The Buyer must pay the invoice {when}.").norms
    assert duty.action.text == "pay the invoice"
    assert [p.text for p in duty.timing] == [when]


def test_instalment_amounts_do_not_disappear_with_the_second_time() -> None:
    text = "Orla shall pay (a) $10 within 10 days; and (b) $12 within 15 days."
    (duty,) = extract(text).norms
    assert duty.action.text == "pay (a) $10 within 10 days; and (b) $12"
    assert [p.text for p in duty.timing] == ["within 10 days", "within 15 days"]
