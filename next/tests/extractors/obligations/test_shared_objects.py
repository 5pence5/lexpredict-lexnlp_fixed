# SPDX-License-Identifier: MIT
"""The first verb still has an object when that object introduces another duty."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("modal", ["shall", "must", "will"])
@pytest.mark.parametrize(
    "actor",
    ["an officer", "a competent auditor", "a third arbitrator", "an inspector", "an assessor"],
)
def test_appointment_and_duty_share_a_person(actor: str, modal: str) -> None:
    text = f"📜 The Company must appoint {actor} who {modal} file the report within five days."
    first, second = extract(text).norms
    assert first.action.text == "appoint " + actor
    assert first.bearer.text == "The Company"
    assert not first.timing
    assert second.bearer.text == actor
    assert second.bearer.end == first.action.end
    assert second.action.text == "file the report"
    assert [part.text for part in second.timing] == ["within five days"]
    for item in (first, second):
        for part in (item.span, item.bearer, item.action, item.verb, item.trigger, *item.timing):
            assert item.span.start <= part.start < part.end <= item.span.end
            assert text[part.start : part.end] == part.text


def test_a_ban_belongs_to_the_nominee() -> None:
    text = "The Board shall appoint a nominee who shall not disclose the report."
    first, second = extract(text).norms
    assert first.kind == "obligation"
    assert first.action.text == "appoint a nominee"
    assert second.bearer.text == "a nominee"
    assert second.kind == "prohibition"
    assert second.action.text == "disclose the report"


def test_only_the_appointed_person_has_both_following_actions() -> None:
    text = "The Board must appoint a nominee who shall pay a fee and file the report."
    first, second, third = extract(text).norms
    assert first.action.text == "appoint a nominee"
    assert second.bearer == third.bearer
    assert second.bearer.text == "a nominee"
    assert (second.action.text, third.action.text) == ("pay a fee", "file the report")


@pytest.mark.parametrize("item", ["a report", "an invoice", "the records"])
def test_passive_review_keeps_the_document_and_reviewer_separate(item: str) -> None:
    text = f"The Agent must provide {item} which shall be reviewed by the Buyer."
    first, second = extract(text).norms
    assert first.action.text == "provide " + item
    assert second.bearer.text == "the Buyer"
    assert second.action.text == "be reviewed by the Buyer"


def test_the_price_remains_with_the_payer() -> None:
    text = (
        "The Company will pay the Consultant $500 per month commencing on June 8, 2023, "
        "and payable on the last day of each month, together with any such increments "
        "as the Board may determine."
    )
    (duty,) = extract(text).norms
    assert duty.action.text == "pay the Consultant $500 per month"
    assert duty.timing[0].text == "commencing on June 8, 2023"


@pytest.mark.parametrize(
    "action",
    [
        "ask the Agent who will sign the forms",
        "tell the auditor who must pay the balance",
        "notify the Buyer who shall receive payment",
        "hire an inspector who can work on the project",
        "appoint a director who has a licence",
        "appoint an officer who may have access to the building",
        "supply such information as the Lender may require",
        "supply the Buyer with copies as the Buyer may require",
        "provide such evidence as the Buyer or the Broker may require",
        "deliver such goods as Orla or Pike may request",
        "provide such equipment as the Buyer and the Broker may require",
        "decide whether the Broker shall pay or the Buyer must supply an invoice",
    ],
)
def test_a_description_or_reported_question_is_not_a_new_duty(action: str) -> None:
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action
    assert duty.bearer.text == "The Seller"


@pytest.mark.parametrize("verb", ["pay", "notify"])
@pytest.mark.parametrize("recipient", ["Nile", "the Agent", "the Secretary of State"])
def test_recipient_is_not_part_of_the_following_actor(verb: str, recipient: str) -> None:
    text = f"The Buyer must {verb} {recipient} or the Seller shall sign the forms."
    first, second = extract(text).norms
    assert first.action.text == f"{verb} {recipient}"
    assert second.bearer.text == "the Seller"
    assert second.action.text == "sign the forms"


@pytest.mark.parametrize("join", ["and", "or"])
def test_an_actual_group_at_the_beginning_of_the_sentence_is_unchanged(join: str) -> None:
    actor = "The Seller " + join + " the Buyer"
    (duty,) = extract(f"{actor} shall sign the forms.").norms
    assert duty.bearer.text == actor


def test_a_legal_effect_does_not_extend_the_first_action() -> None:
    (duty,) = extract("The Supplier must act and the sale will be deemed void.").norms
    assert duty.action.text == "act"


@pytest.mark.parametrize("mark", ["■", "✓", "☐", "📜"])
@pytest.mark.parametrize("stop", [".", ";"])
def test_line_marker_stays_with_the_quote_and_outside_the_named_role(mark: str, stop: str) -> None:
    text = f"The Buyer shall approve{stop}\r\n{mark} The Seller shall arrange delivery."
    first, second = extract(text).norms
    assert first.bearer.text == "The Buyer"
    assert first.action.text == "approve"
    assert second.bearer.text == "The Seller"
    assert second.action.text == "arrange delivery"
    assert second.span.text.startswith(mark)
    for part in (second.span, second.bearer, second.action):
        assert part.text == text[part.start : part.end]


def test_a_role_followed_by_a_relative_clause_keeps_its_qualifier() -> None:
    text = "The Client must hire a qualified inspector who shall, if asked, check the equipment."
    first, second = extract(text).norms
    assert first.action.text == "hire a qualified inspector"
    assert not first.conditions
    assert second.bearer.text == "a qualified inspector"
    assert [q.text for q in second.conditions] == ["if asked"]
