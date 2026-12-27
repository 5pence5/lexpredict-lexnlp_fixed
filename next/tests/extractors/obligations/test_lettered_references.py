# SPDX-License-Identifier: MIT
"""Read Annex A as a reference without taking an article from the next phrase."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "document",
    [
        "Annex A",
        "Schedule A",
        "Appendix A",
        "Exhibit A",
        "Attachment A",
        "Amendment A",
        "Addendum A",
        "Part A",
        "Annex B",
        "Annex A to this Agreement",
        "Annex A and Schedule B",
    ],
)
@pytest.mark.parametrize("front", [True, False])
def test_signed_attachment_stays_in_the_condition(document: str, front: bool) -> None:
    condition = f"if the Client signs {document}"
    command = "the Operator may grant access"
    text = f"{condition}, {command}." if front else f"{command} {condition}."
    text = text[0].upper() + text[1:]
    (duty,) = extract(text).norms
    assert duty.bearer.text.lower() == "the operator"
    assert duty.action.text == "grant access"
    (trigger,) = duty.conditions
    assert trigger.text.lower() == condition.lower()
    assert text[trigger.start : trigger.end] == trigger.text


@pytest.mark.parametrize(
    ("opening", "action"),
    [
        ("Upon receipt of Annex A", "submit a report"),
        ("Subject to Clause A", "grant access"),
        ("Subject to Article A", "grant access"),
    ],
)
def test_the_reference_finishes_before_the_actor(opening: str, action: str) -> None:
    (duty,) = extract(f"{opening}, the Operator shall {action}.").norms
    (trigger,) = duty.conditions
    assert trigger.text == opening
    assert duty.action.text == action
    assert duty.bearer.text == "the Operator"


def test_exceptions_and_deadlines_retain_the_same_identifier() -> None:
    (right,) = extract("Unless the Client signs Annex A, the Operator may refuse access.").norms
    (exception,) = right.exceptions
    assert exception.text == "Unless the Client signs Annex A"
    (duty,) = extract(
        "The Operator must deliver a report within seven days of receiving Annex A."
    ).norms
    (timing,) = duty.timing
    assert timing.text == "within seven days of receiving Annex A"
    assert duty.action.text == "deliver a report"


@pytest.mark.parametrize(
    ("condition", "item"),
    [
        ("upon receipt of the Schedule", "a report"),
        ("upon receipt of Annex", "a receipt"),
        ("upon receipt of Annex", "A revised invoice"),
        ("upon termination of the Agreement", "all copies"),
    ],
)
def test_article_starting_the_object_remains_outside_the_condition(
    condition: str, item: str
) -> None:
    (duty,) = extract(f"The Operator shall deliver, {condition} {item}.").norms
    (trigger,) = duty.conditions
    assert trigger.text == condition
    assert duty.action.text.endswith(item)
