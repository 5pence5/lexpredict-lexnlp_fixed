# SPDX-License-Identifier: MIT
"""Where a negative sits can reverse a duty, a permission or the act itself."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("words", "kind"),
    [
        ("is never permitted to", "prohibition"),
        ("is never required to", "exemption"),
        ("is expressly not authorized to", "prohibition"),
        ("shall at no time", "prohibition"),
        ("will under no circumstances", "prohibition"),
        ("may on no account", "prohibition"),
        ("shall, without consent, never", "prohibition"),
        ("shall no longer be obliged to", "exemption"),
        ("is no longer entitled to", "prohibition"),
        ("agrees to never", "prohibition"),
        ("agrees never to", "prohibition"),
        ("is required not to", "prohibition"),
        ("shall be required to not", "prohibition"),
        ("has a duty not to", "prohibition"),
        ("is under an obligation not to", "prohibition"),
        ("does not have the right to", "prohibition"),
        ("doesn\u2019t have any obligation to", "exemption"),
        ("has the right not to", "right"),
        ("reserves the right not to", "right"),
        ("is permitted to not", "right"),
        ("is not permitted not to", "obligation"),
        ("is not obliged to", "exemption"),
    ],
)
def test_the_trigger_keeps_the_words_that_carry_the_negative(words: str, kind: str) -> None:
    text = f"The Buyer {words} sell the Goods."
    (rule,) = extract(text).norms
    assert rule.kind == kind
    assert rule.trigger.text == words
    assert rule.bearer is not None
    assert rule.bearer.text == "The Buyer"
    assert rule.action.text == "sell the Goods"
    assert rule.verb.text == "sell"
    assert text[rule.trigger.start : rule.trigger.end] == words


def test_a_negative_between_commas_must_apply_to_the_action() -> None:
    (ban,) = extract("The Buyer shall, in no event, sell the Goods.").norms
    assert ban.kind == "prohibition"
    assert "in no event" in ban.trigger.text
    (duty,) = extract("The Buyer shall, unless the Goods are not usable, pay the Fee.").norms
    assert duty.kind == "obligation"
    assert duty.action.text == "pay the Fee"


def test_not_only_adds_a_second_task() -> None:
    (duty,) = extract("The Buyer must not only pay the Fee but also send a receipt.").norms
    assert duty.kind == "obligation"
    assert duty.action.text == "pay the Fee but also send a receipt"


def test_a_right_and_an_exemption_keep_their_own_verbs() -> None:
    text = "The Lender may from time to time go out of possession and shall not be liable to pay."
    right, relief = extract(text).norms
    assert (right.kind, right.action.text) == ("right", "go out of possession")
    assert [t.text for t in right.timing] == ["from time to time"]
    assert (relief.kind, relief.trigger.text) == ("exemption", "shall not be liable to")
    assert relief.verb.text == "pay"


@pytest.mark.parametrize(
    "text",
    [
        "If the Consultant should no longer be able to work, the term ends.",
        "The Buyer acknowledges that it does not have authority to sell the Goods.",
        "The Buyer has read the terms and has had an opportunity to consult legal advisers.",
    ],
)
def test_a_condition_or_a_statement_of_fact_is_no_new_duty(text: str) -> None:
    assert not extract(text).norms
