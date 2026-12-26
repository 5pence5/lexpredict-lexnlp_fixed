# SPDX-License-Identifier: MIT
"""Read the closing mark when a field is the last part of an action."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "action",
    [
        "pay US$[  ]",
        "pay USD [ ]",
        "pay £[  ]",
        "pay €[]",
        "pay US$[***]",
        "pay US$[redacted]",
        "pay USD [ *** ]",
        "pay the amount in Schedule [A]",
        "file a [signed copy]",
        "deliver the [first] copy to [the address]",
    ],
)
def test_a_template_field_is_complete_at_the_end_of_an_action(action):
    text = f"The Buyer shall {action}."
    (duty,) = extract(text).norms
    assert duty.span.text == text[:-1]
    assert duty.action.text == action
    assert text[duty.action.start : duty.action.end] == action
    assert duty.action.end == duty.span.end


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[The Buyer shall pay the Fee].", "pay the Fee"),
        ("The Buyer shall pay the Fee].", "pay the Fee"),
        ("The Buyer shall pay £20 [ ].", "pay £20"),
        ("The Buyer shall pay £20.\n[ ] Send receipt.", "pay £20"),
        ("The Buyer shall pay [the fee]. [ ] Send receipt.", "pay [the fee]"),
        ("The Buyer shall pay [the fee] ].", "pay [the fee]"),
        ("The Buyer shall pay US$[***]. The Agent shall file.", "pay US$[***]"),
    ],
)
def test_a_field_does_not_swallow_a_choice_or_another_action(text, expected):
    first = extract(text).norms[0]
    assert first.action.text == expected


@pytest.mark.parametrize(
    ("text", "quote", "actor"),
    [
        ("[Buyer] shall pay.", "[Buyer] shall pay", "Buyer"),
        (" [ Vendor ] must deliver.", "[ Vendor ] must deliver", "Vendor"),
        (
            "[Buyer] and [Seller] shall sign.",
            "[Buyer] and [Seller] shall sign",
            "[Buyer] and [Seller]",
        ),
        ("Clause [1]. [Buyer] shall pay [the Fee].", "[Buyer] shall pay [the Fee]", "Buyer"),
        ("[The Buyer shall pay [the Fee]].", "The Buyer shall pay [the Fee]", "The Buyer"),
        ("[The Buyer shall pay the Fee].", "The Buyer shall pay the Fee", "The Buyer"),
        ("[The Buyer shall pay.", "The Buyer shall pay", "The Buyer"),
    ],
)
def test_a_leading_field_is_complete_without_decorating_a_single_name(text, quote, actor):
    (duty,) = extract(text).norms
    assert duty.span.text == quote
    assert duty.bearer.text == actor
    assert text[duty.span.start : duty.span.end] == quote
    assert text[duty.bearer.start : duty.bearer.end] == actor
