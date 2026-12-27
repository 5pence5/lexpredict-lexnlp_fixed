# SPDX-License-Identifier: MIT
"""Distinguish a duty to refer from the forum, method or name of a claim."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("modal", ["shall", "must", "will"])
@pytest.mark.parametrize(
    ("issue", "destination"),
    [
        ("The unresolved complaint", "an independent expert"),
        ("All disputes", "arbitration"),
        ("A matter arising out of the lease", "a mediator"),
        ("Any claim concerning charges", "and finally resolved by arbitration"),
        ("The controversy", "a tribunal"),
        ("Any complaint which requires review by a professional body", "that body"),
    ],
)
def test_the_recipient_is_not_the_referrer(issue: str, modal: str, destination: str) -> None:
    text = f"{issue} {modal} be referred to {destination} within 15 days."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.subject is not None
    assert duty.subject.text == issue
    assert duty.action.text == f"be referred to {destination}"
    assert duty.bearer is duty.bearer_resolved is None
    assert [span.text for span in duty.timing] == ["within 15 days"]


@pytest.mark.parametrize("condition", ["If the price is not agreed", "When an account is disputed"])
@pytest.mark.parametrize("comma", ["", ","])
def test_the_price_condition_precedes_the_matter(condition: str, comma: str) -> None:
    text = f"{condition}{comma} the matter shall be referred to an expert."
    (duty,) = extract(text).norms
    assert duty.subject is not None
    assert duty.subject.text == "the matter"
    assert [p.text for p in duty.conditions] == [condition]


@pytest.mark.parametrize("citation", ["under clause 6", "pursuant to Section 17.2", "under § 10"])
@pytest.mark.parametrize("modifier", ["", " again", " as necessary", " again as necessary"])
def test_a_permitted_route_under_a_named_section(citation: str, modifier: str) -> None:
    text = f"The dispute may be referred to an expert{modifier} {citation}."
    (option,) = extract(text).norms
    assert option.kind == "right"
    assert option.bearer is None
    assert option.action.text == f"be referred to an expert{modifier} {citation}"


@pytest.mark.parametrize("agent", ["the Seller", "Orla"])
@pytest.mark.parametrize("position", ["by {} to an expert", "to an expert by {}"])
@pytest.mark.parametrize(("modal", "kind"), [("shall", "obligation"), ("may", "right")])
def test_a_direct_by_phrase_names_the_agent(
    agent: str, position: str, modal: str, kind: str
) -> None:
    text = f"The matter {modal} be referred {position.format(agent)}."
    (rule,) = extract(text).norms
    assert rule.kind == kind
    assert rule.bearer is not None
    assert rule.bearer.text == text[rule.bearer.start : rule.bearer.end] == agent


@pytest.mark.parametrize(
    "phrase",
    [
        "arbitration by a panel",
        "an expert appointed by Orla",
        "an expert by courier",
        "a tribunal by 15 January 2029",
    ],
)
def test_a_method_appointer_or_date_does_not_assign_the_duty(phrase: str) -> None:
    (duty,) = extract(f"The complaint shall be referred to {phrase}.").norms
    assert duty.bearer is None


def test_a_negative_subject_prohibits_referral() -> None:
    (rule,) = extract("No complaint may be referred to a court.").norms
    assert rule.kind == "prohibition"
    assert rule.bearer is None


def test_a_hypothetical_referral_is_only_a_condition() -> None:
    (option,) = extract(
        "If Orla insists that the dispute shall be referred to court, the Seller may decline."
    ).norms
    assert option.kind == "right"
    assert option.action.text == "decline"
    assert [p.text for p in option.conditions] == [
        "If Orla insists that the dispute shall be referred to court"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The complaint shall be referred to as the Claim.",
        "The Buyer shall be referred to as the Agent.",
        "The dispute shall be referred to in clause 4.",
        "The claim shall be referred to Arbitration Law.",
        "The claim shall be referred to Court Practice Note 7.",
        "The dispute may be referred to an expert.",
        "The dispute may be referred to an expert pursuant to informal advice.",
        "The dispute may be referred to an expert appointed under clause 3.",
        "The dispute may be referred to court if damages are granted under clause 7.",
        "The dispute may be referred to an expert under clause law.",
        "The dispute may be referred to an expert by January.",
        "The dispute that the parties agree shall be referred to court is described here.",
        "The dispute over whether the agent will be referred to arbitration remains open.",
        "The parties acknowledge that the complaint will be referred to a tribunal.",
        '"Any dispute shall be referred to arbitration" appears in clause 4.',
        "All disputes shall be referred to arbitration?",
    ],
)
def test_names_citations_reports_and_predictions_are_not_rules(text: str) -> None:
    assert not extract(text).norms
