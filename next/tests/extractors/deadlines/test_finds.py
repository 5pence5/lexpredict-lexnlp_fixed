"""Time limits marked by a model, read by the rules."""

from decimal import Decimal

import pytest

from lexnext.extractors.deadlines.finds import FindRelation, TimeFind, read_finds
from lexnext.extractors.deadlines.plugin import DeadlineRule, EventPeriod


def _find(text: str, at: str, relation: FindRelation, event: str | None = None) -> TimeFind:
    start = text.index(at)
    where = None
    if event:
        begin = text.index(event, start)
        where = (begin, begin + len(event))
    return TimeFind(start, start + len(at), relation, where, 0.9)


@pytest.mark.parametrize(
    ("text", "at", "relation", "event", "expected"),
    [
        (
            "Payment is due in advance of the hire.",
            "in advance of the hire",
            "before",
            "the hire",
            ("before", "prompt", None),
        ),
        (
            "The Seller shall reply immediately.",
            "immediately",
            "within",
            None,
            ("after", "prompt", None),
        ),
        (
            "The Buyer shall pay within 30 days of receiving the Goods.",
            "within 30 days of receiving the Goods",
            "within",
            "receiving the Goods",
            ("after", "max", 30),
        ),
        (
            "Give us 14 days' prior written notice.",
            "14 days' prior written notice",
            "at_least_before",
            None,
            ("notice", "exact", 14),
        ),
        (
            "Pay by the due date for performance.",
            "by the due date for performance",
            "by",
            "the due date for performance",
            ("by", "max", None),
        ),
    ],
)
def test_deadline(
    text: str,
    at: str,
    relation: FindRelation,
    event: str | None,
    expected: tuple[str, str, int | None],
) -> None:
    (found,) = read_finds(text, [_find(text, at, relation, event)])
    assert found.kind == "deadline"
    assert isinstance(found.value, DeadlineRule)
    offset = found.value.offset
    assert (found.value.relation, found.value.limit) == expected[:2]
    assert (offset and offset.count) == (expected[2] and Decimal(expected[2]))
    assert found.raw_score == 0.9
    if event:
        assert [text[p.start : p.end] for p in found.parts if p.role == "trigger"] == [event]


def test_the_model_decides_where_the_event_ends() -> None:
    text = "within 5 days after receipt of the final claim the difference between the sums is due"
    find = _find(
        text,
        "within 5 days after receipt of the final claim",
        "within",
        "receipt of the final claim",
    )
    (found,) = read_finds(text, [find])
    trigger = next(p for p in found.parts if p.role == "trigger")
    assert text[trigger.start : trigger.end] == "receipt of the final claim"
    assert text[found.start : found.end] == "5 days after receipt of the final claim"


def test_the_amount_belongs_to_the_mark_and_not_its_event() -> None:
    text = "Pay within 7 days of the 30 days of testing. Reply 5 days after delivery."
    payment = _find(
        text, "within 7 days of the 30 days of testing", "within", "the 30 days of testing"
    )
    reply = _find(text, "5 days after delivery", "after", "delivery")
    found = read_finds(text, iter([reply, payment]))
    assert [f.value.offset.count for f in found] == [5, 7]


@pytest.mark.parametrize(
    ("at", "relation", "event", "expected"),
    [
        ("during the hire", "during", "the hire", "during"),
        ("until the keys are back", "until", "the keys are back", "until"),
        ("at the time of booking", "on", "booking", "upon"),
        ("after the visit", "after", "the visit", "after"),
    ],
)
def test_event_without_an_amount(
    at: str, relation: FindRelation, event: str, expected: str
) -> None:
    text = f"You must keep the form {at}."
    (found,) = read_finds(text, [_find(text, at, relation, event)])
    assert found.kind == "period.event"
    assert isinstance(found.value, EventPeriod)
    assert found.value.relation == expected


@pytest.mark.parametrize(
    ("at", "relation"),
    [("by 1 May 2020", "by"), ("monthly", "within"), ("every week", "during")],
)
def test_what_other_results_already_say(at: str, relation: FindRelation) -> None:
    text = f"The Tenant shall pay the rent {at}."
    assert read_finds(text, [_find(text, at, relation)]) == []


@pytest.mark.parametrize(
    ("text", "at", "relation", "event"),
    [
        (
            "Pay the fee after suitable evidence has been provided by the Licensor.",
            "after",
            "after",
            "suitable evidence has been provided by the Licensor",
        ),
        (
            "Read these terms before you accept the Contract.",
            "before",
            "before",
            "you accept the Contract",
        ),
        ("Get approval prior to incurring costs; and", "prior to", "before", "incurring costs"),
        ("Approve no split prior to the issuance date, or", "prior", "before", "the issuance date"),
        ("The fee is due on that anniversary date.", "on", "on", "that anniversary date"),
        ("Pay the royalties due on the record date.", "on the", "on", "the record date"),
    ],
)
def test_an_opening_word_is_completed(
    text: str, at: str, relation: FindRelation, event: str
) -> None:
    (found,) = read_finds(text, [_find(text, at, relation)])
    trigger = next(p for p in found.parts if p.role == "trigger")
    assert text[trigger.start : trigger.end] == event


def test_a_whole_find_is_left_alone() -> None:
    text = "The deposit is returned after the visit by the inspector on Monday."
    (found,) = read_finds(text, [_find(text, "after the visit", "after", "the visit")])
    assert text[found.start : found.end] == "after the visit"
