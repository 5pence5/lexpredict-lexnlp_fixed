# SPDX-License-Identifier: MIT
"""Read Annex A as a reference without taking an article from the next phrase."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.tokens import blocks, tokenize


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


@pytest.mark.parametrize("gap", [" ", "\n", "\n\n"])
@pytest.mark.parametrize("number", ["1.4", "2.", "Section 2.1"])
@pytest.mark.parametrize("reference", ["Annex B", "Schedule A", "Attachment C"])
def test_a_reference_can_end_the_sentence_before_a_numbered_condition(
    gap: str, number: str, reference: str
) -> None:
    text = (
        f"1.3 Hazel must sign {reference}.{gap}"
        f"{number} If Hazel fails to sign Annex D, Selene may suspend service."
    )
    signing, right = extract(text).norms
    assert signing.action.text == f"sign {reference}"
    assert not signing.conditions
    assert signing.span.end <= text.index(gap + number)
    assert right.action.text == "suspend service"
    assert right.bearer.text == "Selene"
    assert [c.text for c in right.conditions] == ["If Hazel fails to sign Annex D"]


@pytest.mark.parametrize("opening", ["Selene", "The Agent"])
def test_new_numbered_actor_after_a_reference(opening: str) -> None:
    text = f"3.2 Hazel must sign Schedule A. 3.3 {opening} must deliver the report."
    signing, delivery = extract(text).norms
    assert signing.action.text == "sign Schedule A"
    assert delivery.bearer.text == opening
    assert delivery.action.text == "deliver the report"


@pytest.mark.parametrize(
    "action",
    [
        "pay the amount in clause A.1.4",
        "send a copy to J. R. Jones",
        "send a copy to the U.S. Agency",
    ],
)
def test_numbers_and_initials_are_preserved_inside_an_action(action: str) -> None:
    (duty,) = extract(f"Hazel must {action}.").norms
    assert duty.action.text == action


def test_a_decimal_quantity_after_a_letter_is_not_a_numbered_clause() -> None:
    text = "Selene must apply the rate in Annex B. 1.2 percent applies for renewals."
    assert len(blocks(tokenize(text, rules=True), rules=True)) == 1


def test_model_token_windows_do_not_move_for_rule_boundaries() -> None:
    text = "3.2 Hazel must sign Annex A. 3.3 If Hazel fails to sign, Selene may suspend service."
    assert len(blocks(tokenize(text))) == 1
    assert len(blocks(tokenize(text, rules=True), rules=True)) == 2
