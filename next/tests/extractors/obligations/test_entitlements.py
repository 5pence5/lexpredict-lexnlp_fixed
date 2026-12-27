# SPDX-License-Identifier: MIT
"""The grantee, the event and the words granting a right occupy different spans."""

import pytest

import lexnext
from lexnext.extractors.obligations import extract


def test_a_named_body_holds_the_right_even_with_an_inserted_phrase():
    subject = "A late payment"
    actor = "North Harbour"
    action = "cancel the Lease"
    timing = "immediately on the giving of not less than 30 days\u2019 written notice"
    text = f"4. {subject} will entitle {actor} (without liability) to {action} {timing}."
    (right,) = extract(text).norms
    assert right.kind == "right"
    assert not right.counterparties
    assert not right.conditions
    assert right.subject
    assert right.bearer
    (when,) = right.timing
    for part, quote in [
        (right.span, text[3:-1]),
        (right.trigger, "will entitle"),
        (right.verb, "cancel"),
        (right.action, action),
        (right.subject, subject),
        (right.bearer, actor),
        (when, timing),
    ]:
        start = text.index(quote)
        assert (part.start, part.end, part.text) == (start, start + len(quote), quote)

    result = lexnext.extract(text, locale="en", kinds=["permission", "obligation"])
    assert not result.issues
    (item,) = result
    assert item.kind == "permission"
    assert {p.role: text[p.start : p.end] for p in item.parts} == {
        "actor": actor,
        "subject": subject,
        "trigger": "will entitle",
        "action": action,
        "timing": timing,
    }


@pytest.mark.parametrize("modal", ["shall", "will"])
@pytest.mark.parametrize("actor", ["Orla", "the Buyer", "Grove Holdings", "either party"])
def test_one_trigger_confers_one_right_on_the_grantee(modal, actor):
    text = f"Any failure to deliver {modal} entitle {actor} to suspend performance."
    (right,) = extract(text).norms
    assert (right.kind, right.trigger.text) == ("right", f"{modal} entitle")
    assert right.bearer
    assert right.bearer.text == actor
    assert right.action.text == "suspend performance"


def test_a_denial_is_not_retried_as_a_grant_and_does_not_swallow_another_clause():
    subject = "Neither this clause nor any related provision"
    action = "raise a claim against the Seller"
    text = (
        f"{subject} shall entitle the Buyer to {action} "
        "nor prevent the Seller from recovering costs."
    )
    (ban,) = extract(text).norms
    assert ban.bearer
    assert ban.subject
    assert (ban.kind, ban.trigger.text, ban.bearer.text) == (
        "prohibition",
        "shall entitle",
        "the Buyer",
    )
    assert ban.subject.text == subject
    assert ban.action.text == action
    assert ban.span.end == text.index(" nor prevent")


def test_an_alternative_inside_an_action_is_not_a_separate_negative_subject():
    action = "cancel the lease (or prevent the Seller from returning the goods)"
    (ban,) = extract(f"No breach shall entitle the Buyer to {action}.").norms
    assert ban.kind == "prohibition"
    assert ban.action.text == action


@pytest.mark.parametrize(
    ("opening", "trigger"),
    [
        ("No breach shall entitle", "shall entitle"),
        ("A breach will not entitle", "will not entitle"),
        ("A delay shall never entitle", "shall never entitle"),
        ("A default will no longer entitle", "will no longer entitle"),
        ("In no event shall a delay entitle", "In no event shall a delay entitle"),
        ("Nothing in this clause shall entitle", "shall entitle"),
    ],
)
def test_a_denial_keeps_its_own_polarity_and_actor(opening, trigger):
    (ban,) = extract(f"{opening} the Buyer to terminate the Lease.").norms
    assert ban.kind == "prohibition"
    assert ban.trigger.text == trigger
    assert ban.bearer
    assert ban.bearer.text == "the Buyer"
    assert ban.action.text == "terminate the Lease"


def test_an_inserted_condition_and_the_next_duty_remain_separate():
    text = (
        "Any delay shall entitle the Buyer (subject to clause 4) to terminate the sale, "
        "and the Seller shall return the deposit."
    )
    right, duty = extract(text).norms
    assert right.action.text == "terminate the sale"
    assert [p.text for p in right.conditions] == ["subject to clause 4"]
    assert duty.bearer
    assert (duty.kind, duty.bearer.text, duty.action.text) == (
        "obligation",
        "the Seller",
        "return the deposit",
    )
    assert not duty.conditions


@pytest.mark.parametrize(
    "text",
    [
        "A breach may entitle the Buyer to suspend deliveries.",
        "A breach might entitle the Buyer to suspend deliveries.",
        "A breach may, in certain cases, entitle the Buyer to terminate.",
        "A breach could (if not cured) entitle the Buyer to terminate.",
        "A breach would, if not cured, entitle the Buyer to terminate.",
        "A delay would automatically entitle the Buyer to terminate.",
        "Will a delay entitle the Buyer to terminate?",
        "A breach that will entitle the Buyer to terminate has occurred.",
        "The policy will entitle the Buyer to a credit.",
        "The policy shall entitle the Buyer to payment.",
        "The policy shall entitle the Buyer to use of the hall.",
        "The default will entitle the Facility to terminate.",
        "The default will entitle neither party to terminate.",
        "The default will entitle the Buyer (or not) to terminate.",
        "The default will entitle the Buyer (without consent to terminate.",
        "The default will entitle the Buyer to.",
        "No delay shall not entitle Buyer to terminate.",
    ],
)
def test_an_uncertain_event_or_nonverbal_object_does_not_supply_a_new_grant(text):
    assert not extract(text).norms


def test_entitlement_inside_a_condition_is_not_a_standalone_right():
    text = "If a delay will entitle the Buyer to terminate, the Seller must explain the delay."
    (duty,) = extract(text).norms
    assert (duty.kind, duty.action.text) == ("obligation", "explain the delay")
    assert [p.text for p in duty.conditions] == ["If a delay will entitle the Buyer to terminate"]
