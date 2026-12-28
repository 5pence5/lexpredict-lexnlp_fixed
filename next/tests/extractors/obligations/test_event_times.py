# SPDX-License-Identifier: MIT
"""Keep a day or a stated time limit with the action it qualifies."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "when",
    [
        "on the day of payment",
        "on the day payment is made",
        "on the day when the order expires",
        "on the business day following delivery",
        "on the same day",
        "on the same day as receipt",
        "on each payment date",
        "at each annual review point",
        "at the final Project Review Date",
        "at the outset of the project",
        "within a reasonable time",
        "within the time to be agreed by the Buyer",
        "within the agreed time frame",
        "within the timetable agreed with the Buyer",
        "within any time limit specified in the request",
        "within the deadline set by the Buyer",
    ],
)
@pytest.mark.parametrize(
    "clause",
    [
        "{}, the Supplier shall send the report",
        "The Supplier shall {} send the report",
        "The Supplier shall send the report {}",
    ],
)
def test_a_time_can_stand_before_or_after_the_verb(when: str, clause: str) -> None:
    text = clause.format(when) + "."
    (duty,) = extract(text).norms
    assert duty.bearer is not None
    assert duty.bearer.text.lower() == "the supplier"
    assert duty.action.text == "send the report"
    assert not duty.conditions
    (timing,) = duty.timing
    assert timing.text == when
    assert text[timing.start : timing.end] == when


def test_only_keeps_its_restriction_in_the_action() -> None:
    action = "enter the Premises only on the day designated for inspection"
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action
    assert [t.text for t in duty.timing] == ["on the day designated for inspection"]


def test_only_may_limit_the_object_or_introduce_a_condition() -> None:
    text = "The Buyer shall pay only the Fee on the day of delivery, only if the goods conform."
    (duty,) = extract(text).norms
    assert duty.action.text == "pay only the Fee"
    assert [t.text for t in duty.timing] == ["on the day of delivery"]
    assert [p.text for p in duty.conditions] == ["only if the goods conform"]


@pytest.mark.parametrize("limit", ["a reasonable time", "15 working days", "the agreed deadline"])
def test_a_recipient_after_the_time_is_still_part_of_the_action(limit: str) -> None:
    action = f"send written notice within {limit} to the Buyer"
    (duty,) = extract(f"The Supplier shall {action}.").norms
    assert [t.text for t in duty.timing] == [f"within {limit}"]
    assert duty.action.text == action
    assert [p.text for p in duty.counterparties] == ["the Buyer"]


def test_a_reference_and_a_time_limit_can_qualify_the_same_payment() -> None:
    action = "pay the Fee in accordance with this Agreement"
    when = "within the timeline permitted by law"
    (duty,) = extract(f"The Buyer shall {action} and {when}.").norms
    assert duty.action.text == action
    assert [t.text for t in duty.timing] == [when]


@pytest.mark.parametrize("join", [" ", " and "])
@pytest.mark.parametrize(
    ("reference", "limit"),
    [
        ("pursuant to Section 3.2", "in a timely manner"),
        ("pursuant to Section 2(b)", "within 10 days of delivery"),
        ("in accordance with paragraph (3) above", "no later than 5 days before launch"),
        ("as set forth in Exhibit B", "by July 1, 2027"),
        ("pursuant to article IV", "on or before June 30, 2027"),
        ("in accordance with the Contract", "by the Closing Date"),
        ("pursuant to this Agreement", "no fewer than 30 days prior to delivery"),
        ("as set forth in Clause (c)", "as soon as practicable"),
    ],
)
def test_a_citation_ends_before_the_limit(reference: str, join: str, limit: str) -> None:
    action = f"send written notice {reference}"
    text = f"The Seller must {action}{join}{limit}."
    (duty,) = extract(text).norms
    assert duty.action.text == action
    (when,) = duty.timing
    assert when.text == text[when.start : when.end] == limit


def test_a_recipient_can_follow_the_citation() -> None:
    action = "submit evidence in accordance with the foregoing sentence to the Buyer"
    limit = "no later than ten business days before the Meeting"
    (duty,) = extract(f"The Seller shall {action} {limit}.").norms
    assert duty.action.text == action
    assert [p.text for p in duty.counterparties] == ["the Buyer"]
    assert [p.text for p in duty.timing] == [limit]


def test_an_invoice_can_be_conditional_on_shipment_after_a_reference() -> None:
    action = "issue invoices to the Buyer pursuant to this Agreement"
    event = "upon shipment of the Products"
    (duty,) = extract(f"The Seller shall {action} {event}.").norms
    assert duty.action.text == action
    assert [p.text for p in duty.conditions] == [event]
    assert [p.text for p in duty.counterparties] == ["the Buyer"]


@pytest.mark.parametrize(
    "event",
    ["upon delivery of the 30-day notice", "upon completion of a ten day inspection"],
)
def test_an_interval_inside_the_event_is_not_a_notice_period(event: str) -> None:
    (duty,) = extract(f"The Buyer must pay {event}.").norms
    assert not duty.timing
    assert [p.text for p in duty.conditions] == [event]


@pytest.mark.parametrize(
    "words",
    [
        "pursuant to authorization granted by the Board",
        "in accordance with regulations issued after June 30, 2027",
        "in accordance with the procedures in effect during the Term",
        "pursuant to the requirements within Section 22",
        "pursuant to the agreement promptly signed by the Buyer",
        "pursuant to Section 2 if requested within 10 days of delivery",
    ],
)
def test_words_describing_the_reference_do_not_time_the_duty(words: str) -> None:
    (duty,) = extract(f"The Buyer shall provide the records {words}.").norms
    assert not duty.timing


@pytest.mark.parametrize(
    ("when", "action"),
    [
        ("within the time limit set out in Section 3", "pay the Fee"),
        ("within the period set by the Court", "file the papers"),
        ("within a reasonable time", "set the Price"),
        ("within a reasonable time", "set out its plan"),
        ("within the agreed deadline", "set out in writing its objections"),
    ],
)
def test_set_can_qualify_the_period_or_name_the_action(when: str, action: str) -> None:
    (duty,) = extract(f"The Supplier shall {when} {action}.").norms
    assert duty.action.text == action
    assert [p.text for p in duty.timing] == [when]


@pytest.mark.parametrize(
    "action",
    [
        "provide information on the day care programme",
        "assign staff on the same day shift",
        "work within the agreed time zone",
        "work within the agreed deadline policy",
        "issue guidance on each payment date policy",
        "review each payment statement",
        "supply tools at each delivery point",
    ],
)
def test_a_word_referring_to_time_can_also_modify_the_object(action: str) -> None:
    (duty,) = extract(f"The Supplier shall {action}.").norms
    assert duty.action.text == action
    assert not duty.timing
