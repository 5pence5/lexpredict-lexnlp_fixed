# SPDX-License-Identifier: MIT
"""An express exclusion can describe the act without naming a party."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("activity", "predicate"),
    [
        ("A newsletter announcement", "is not a breach"),
        ("Any disclosure made in good faith", "does not constitute a breach"),
        ("Sending a reminder", "shall not constitute a breach"),
        ("Failure to reply", "will not constitute a breach"),
        ("A delay", "does not amount to a breach"),
        ("A public invitation", "shall not be deemed to be a breach"),
        ("An accidental publication", "is not considered a breach"),
        ("The posting of a vacancy", "will not be treated as a breach"),
        ("All such disclosures", "are not a breach"),
    ],
)
def test_the_event_is_a_condition_and_has_no_invented_actor(activity: str, predicate: str) -> None:
    text = f"2.4 {activity} {predicate} of the covenant."
    result = extract(text)
    (rule,) = result.norms
    assert rule.kind == "exemption"
    assert rule.bearer is None
    assert rule.subject is not None
    assert rule.subject.text == activity
    assert rule.conditions == (rule.subject,)
    assert rule.trigger.text == predicate
    action = rule.action
    assert action.text == text[action.start : action.end] == f"{predicate} of the covenant"
    assert not result.consequences


def test_the_event_does_not_qualify_the_next_permission() -> None:
    text = "A delay is not a breach of this clause and the Buyer may cancel the order."
    exclusion, right = extract(text).norms
    assert [p.text for p in exclusion.conditions] == ["A delay"]
    assert exclusion.action.text == "is not a breach of this clause"
    assert right.kind == "right"
    assert right.bearer is not None
    assert right.bearer.text == "the Buyer"
    assert not right.conditions


def test_a_separate_exception_qualifies_the_exclusion() -> None:
    text = "A public notice is not a breach unless the Agency objects."
    (rule,) = extract(text).norms
    assert rule.action.text == "is not a breach"
    assert [p.text for p in rule.exceptions] == ["unless the Agency objects"]


@pytest.mark.parametrize(
    "text",
    [
        "A delay may not be a breach of contract.",
        "A publication is not a material breach of this clause.",
        "A reminder is not a breach notice.",
        "A public invitation is not a breach?",
        "The Buyer says an invitation is not a breach.",
        "A court found the delay is not a breach.",
        "The parties dispute whether a disclosure is not a breach.",
        "If a notice is not a breach, the Seller may publish it.",
        "Failure to reply will constitute a breach.",
        "An omission does not breach the peace.",
        "The Seller is not in breach of contract.",
    ],
)
def test_other_meanings_of_breach_are_distinct(text: str) -> None:
    assert not any(n.kind == "exemption" for n in extract(text).norms)
