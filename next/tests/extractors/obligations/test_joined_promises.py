# SPDX-License-Identifier: MIT
"""Each infinitive in a promise must retain its own polarity and evidence."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("negative", ["not to", "never to", "to not", "to never"])
@pytest.mark.parametrize(
    ("first", "second"),
    [(" and ", " and "), (", ", ", and "), (", and ", ", but ")],
)
def test_a_ban_between_duties(negative: str, first: str, second: str) -> None:
    text = f"The Buyer agrees to pay the Fee{first}{negative} sell the Goods{second}to insure them."
    norms = extract(text).norms
    assert [(n.kind, n.trigger.text, n.action.text) for n in norms] == [
        ("obligation", "agrees to", "pay the Fee"),
        ("prohibition", negative, "sell the Goods"),
        ("obligation", "agrees to", "insure them"),
    ]
    assert [n.verb.text for n in norms] == ["pay", "sell", "insure"]
    for n in norms:
        assert n.bearer
        assert n.bearer.text == "The Buyer"
        for piece in (n.span, n.trigger, n.bearer, n.action, n.verb):
            assert text[piece.start : piece.end] == piece.text
            assert n.span.start <= piece.start < piece.end <= n.span.end


def test_an_opening_condition_applies_to_all_three_promises() -> None:
    text = (
        "The Buyer agrees, if asked, to pay the Fee and not to sell the Goods or to "
        "lease them without consent and to insure them within 30 days of Closing."
    )
    fee, ban, insurance = extract(text).norms
    for norm in (fee, ban, insurance):
        assert [p.text for p in norm.conditions] == ["if asked"]
    assert fee.action.text == "pay the Fee"
    assert ban.kind == "prohibition"
    assert ban.action.text == "sell the Goods or to lease them"
    assert insurance.kind == "obligation"
    assert insurance.action.text == "insure them"
    assert [p.text for p in ban.exceptions] == ["without consent"]
    assert [p.text for p in insurance.timing] == ["within 30 days of Closing"]
    assert not fee.exceptions
    assert not insurance.exceptions
    assert not fee.timing
    assert not ban.timing


@pytest.mark.parametrize(
    "action",
    [
        "allow the Seller to inspect and not to copy the files",
        "pay the Fee, not to exceed $500",
    ],
)
def test_a_nested_action_or_a_cap_is_not_a_separate_ban(action: str) -> None:
    (duty,) = extract(f"The Buyer agrees to {action}.").norms
    assert duty.kind == "obligation"
    assert duty.action.text == action
