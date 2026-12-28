# SPDX-License-Identifier: MIT
"""A promptness requirement qualifies one act, sometimes by reference to another event."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.engine import ActionFinisher
from lexnext.extractors.obligations.model import Span


@pytest.mark.parametrize(
    "when",
    [
        "at the earliest opportunity",
        "in a timely fashion",
        "with reasonable dispatch",
        "with all reasonable despatch",
        "without unreasonable delay",
        "as expeditiously as practicable",
        "as quickly as possible",
        "on a timely basis after receipt",
        "in a timely manner prior to the meeting",
        "without unnecessary delay upon receipt",
        "promptly after receipt",
    ],
)
@pytest.mark.parametrize(
    "clause",
    [
        "{}, the Seller shall dispatch all orders",
        "The Seller shall {} dispatch all orders",
        "The Seller shall dispatch all orders {}",
    ],
)
def test_the_verb_and_its_time_are_separate(when: str, clause: str) -> None:
    text = clause.format(when) + "."
    (duty,) = extract(text).norms
    assert duty.bearer is not None
    assert duty.bearer.text.lower() == "the seller"
    assert duty.verb.text == "dispatch"
    assert duty.action.text == "dispatch all orders"
    (timing,) = duty.timing
    assert timing.text == text[timing.start : timing.end] == when


@pytest.mark.parametrize(
    ("action", "when"),
    [
        ("fulfill with reasonable dispatch all orders", "with reasonable dispatch"),
        ("remove, without unreasonable delay, any debris", "without unreasonable delay"),
        ("send the report in a timely manner to the Buyer", "in a timely manner"),
    ],
)
def test_the_object_after_the_limit_is_not_lost(action: str, when: str) -> None:
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action
    assert [t.text for t in duty.timing] == [when]


def test_dispatch_can_qualify_a_verb_missing_from_the_list() -> None:
    (duty,) = extract("The Seller shall with reasonable dispatch fulfill all orders.").norms
    assert duty.action.text == "fulfill all orders"
    assert [t.text for t in duty.timing] == ["with reasonable dispatch"]


@pytest.mark.parametrize(
    "action",
    [
        "despatch a copy of the order",
        "charge the Buyer a price with reasonable dispatch fees",
        "deliver the goods with reasonable care",
        "provide an opportunity to inspect the goods",
        "value the assets at the earliest opportunity cost",
    ],
)
def test_a_dispatch_fee_or_an_opportunity_cost_is_not_a_time(action: str) -> None:
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action
    assert not duty.timing


def test_only_the_first_party_must_act_promptly() -> None:
    text = (
        "The Seller shall issue the notice in a timely manner "
        "and the Buyer shall pay by July 1, 2027."
    )
    first, second = extract(text).norms
    assert [t.text for t in first.timing] == ["in a timely manner"]
    assert [t.text for t in second.timing] == ["by July 1, 2027"]


@pytest.mark.parametrize(
    ("action", "recipient", "quality"),
    [
        ("give the Buyer prompt written notice of changes", "the Buyer", "prompt"),
        ("give Joint Venture Company prompt written notice", "Joint Venture Company", "prompt"),
        ("give the disclosing Party prompt notice", "the disclosing Party", "prompt"),
        ("send a timely notification to the Buyer", "the Buyer", "timely"),
        ("provide immediate oral notice to Orla", "Orla", "immediate"),
    ],
)
def test_a_notice_modifier_preserves_the_action_and_recipient(
    action: str, recipient: str, quality: str
) -> None:
    text = f"The Seller shall {action}."
    (duty,) = extract(text).norms
    assert duty.action.text == action
    assert [p.text for p in duty.counterparties] == [recipient]
    (timing,) = duty.timing
    assert timing.text == text[timing.start : timing.end] == quality


@pytest.mark.parametrize(
    "action",
    [
        "review the prompt written notice",
        "give the Buyer a prompt payment discount",
        "explain the prompt notice policy",
        "provide the prompt written notice requirements",
        "provide timely notice forms",
        "send the Buyer a prompt",
        "send a notice of immediate termination",
        "provide notice if the Buyer gives prompt written notice of any change",
    ],
)
def test_a_mention_of_promptness_is_not_a_notice_deadline(action: str) -> None:
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert not duty.timing


def test_a_notice_can_be_a_condition_of_the_right_to_terminate() -> None:
    (right,) = extract("Orla may terminate upon giving prompt notice to Pike.").norms
    assert not right.timing
    assert [condition.text for condition in right.conditions] == [
        "upon giving prompt notice to Pike"
    ]


def test_only_the_notice_giver_must_act_immediately() -> None:
    text = "Orla must give immediate written notice and Pike must respond within thirty days."
    send, respond = extract(text).norms
    assert send.action.text == "give immediate written notice"
    assert [t.text for t in send.timing] == ["immediate"]
    assert [t.text for t in respond.timing] == ["within thirty days"]


def test_the_action_finisher_stops_at_the_time() -> None:
    text = "The Seller shall dispatch the order in a timely fashion."
    start = text.index("dispatch")
    action = Span(start, start + len("dispatch the"), "dispatch the")
    assert ActionFinisher(text).finish(start, action).text == "dispatch the order"
