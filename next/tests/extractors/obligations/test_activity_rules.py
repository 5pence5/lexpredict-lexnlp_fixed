# SPDX-License-Identifier: MIT
"""An activity can be allowed or prohibited without a person being named."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("subject", "action"),
    [
        ("Smoking", "Smoking"),
        ("Any distribution of copies", "distribution of copies"),
        ("The sale of tickets", "sale of tickets"),
        ("Entering the building", "Entering the building"),
        ("Parking in the courtyard", "Parking in the courtyard"),
    ],
)
@pytest.mark.parametrize(
    ("predicate", "kind"),
    [
        ("is prohibited", "prohibition"),
        ("is strictly forbidden", "prohibition"),
        ("is not permitted", "prohibition"),
        ("will not be allowed", "prohibition"),
        ("shall be prohibited", "prohibition"),
        ("must not be permitted", "prohibition"),
        ("is permitted", "right"),
        ("is expressly allowed", "right"),
    ],
)
def test_activity_and_trigger_use_separate_source_offsets(subject, action, predicate, kind):
    quote = f"{subject} {predicate} unless the Owner consents"
    text = f"Section 3.1 {quote}."
    (rule,) = extract(text).norms
    assert rule.kind == kind
    assert rule.bearer is None
    assert rule.subject
    assert rule.subject.text == subject
    assert rule.span.text == quote
    assert rule.trigger.text == predicate
    assert rule.action.text == action
    assert rule.verb.text == action.split()[0]
    assert [e.text for e in rule.exceptions] == ["unless the Owner consents"]
    for part in (rule.trigger, rule.action, rule.subject, rule.verb, *rule.exceptions):
        assert rule.span.start <= part.start < part.end <= rule.span.end
        assert text[part.start : part.end] == part.text


@pytest.mark.parametrize("label", ["1.", "A.", "2.1.1.", "(b)", "•", "SAFETY AND USE:"])
def test_numbered_rules_and_their_locations(label):
    text = f"{label} Parking is prohibited in the yard. 2. Smoking is forbidden."
    first, second = extract(text).norms
    assert first.action.text == "Parking"
    assert first.span.text == "Parking is prohibited in the yard"
    assert second.span.text == "Smoking is forbidden"


@pytest.mark.parametrize(
    "sentence",
    [
        "Smoking is not prohibited.",
        "Smoking is not expressly permitted.",
        "Copying the records is not absolutely forbidden.",
        "Parking may be prohibited.",
        "Disclosure of names can be forbidden.",
        "The sale of tickets shall not be prohibited.",
        "Parking passes are permitted.",
        "The sale of stock is complete.",
        "The question is whether smoking is prohibited.",
        "No smoking is prohibited.",
    ],
)
def test_no_rule_from_possibility_double_negation_or_unrelated_noun(sentence):
    assert not extract(sentence).norms


def test_no_before_an_activity_negates_permission():
    (ban,) = extract("No smoking is allowed.").norms
    assert ban.kind == "prohibition"
    assert ban.span.text == "No smoking is allowed"
    assert ban.action.text == "smoking"


def test_reported_and_conditional_words_are_not_separate_rules():
    text = (
        "The Tenant must check whether smoking is prohibited. "
        "If parking is banned, the Tenant must remove the car."
    )
    check, remove = extract(text).norms
    assert check.action.text == "check whether smoking is prohibited"
    assert remove.action.text == "remove the car"
    assert [part.text for part in remove.conditions] == ["If parking is banned"]


def test_actor_in_a_neighbouring_clause_is_not_subject_to_the_general_ban():
    text = (
        "The Tenant is prohibited from smoking. "
        "Recording is forbidden without written consent. "
        "The Owner must keep a register."
    )
    smoking, recording, register = extract(text).norms
    assert smoking.bearer
    assert smoking.bearer.text == "The Tenant"
    assert recording.action.text == "Recording"
    assert recording.bearer is None
    assert [part.text for part in recording.exceptions] == ["without written consent"]
    assert register.bearer
    assert register.bearer.text == "The Owner"


@pytest.mark.parametrize(("negative", "kind"), [("", "obligation"), ("not ", "prohibition")])
def test_is_to_incur_a_cost(negative, kind):
    (rule,) = extract(f"The Customer is {negative}to incur the cost of repairs.").norms
    assert rule.bearer
    assert rule.bearer.text == "The Customer"
    assert rule.kind == kind
    assert rule.action.text == "incur the cost of repairs"


@pytest.mark.parametrize("join", [" and ", ", but ", ", while ", ", whereas ", " yet "])
def test_opposite_rules_in_one_sentence_keep_distinct_quotes(join):
    text = f"Smoking is prohibited{join}vaping is permitted."
    ban, permission = extract(text).norms
    assert ban.kind == "prohibition"
    assert ban.span.text == "Smoking is prohibited"
    assert permission.kind == "right"
    assert permission.span.text == "vaping is permitted"


def test_the_predicate_of_an_exception_is_not_a_permission():
    (rule,) = extract("Smoking is prohibited unless filming is allowed.").norms
    assert rule.kind == "prohibition"
    assert [p.text for p in rule.exceptions] == ["unless filming is allowed"]


@pytest.mark.parametrize("prefix", ["EXAMPLE", "HYPOTHETICAL", "SCENARIO", "QUESTION"])
def test_an_example_is_not_a_rule(prefix):
    assert not extract(f"{prefix}: Parking is prohibited.").norms
