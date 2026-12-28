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


@pytest.mark.parametrize(
    "series",
    [
        "to pay the Fee; not to sell the Goods; and to insure them",
        "to pay the Fee; and not to sell the Goods; and to insure them",
        "to pay the Fee; never to sell the Goods; but to insure them",
        "to pay the Fee, not to sell the Goods, and to insure them",
    ],
)
def test_promises_separated_by_punctuation(series: str) -> None:
    norms = extract(f"The Buyer undertakes {series}.").norms
    assert [(n.kind, n.action.text) for n in norms] == [
        ("obligation", "pay the Fee"),
        ("prohibition", "sell the Goods"),
        ("obligation", "insure them"),
    ]


@pytest.mark.parametrize(
    "series",
    [
        "to pay the Fee, to insure the Goods, and to notify the Seller",
        "to pay the Fee, to insure the Goods and to notify the Seller",
        "to pay the Fee; to insure the Goods; and to notify the Seller",
    ],
)
def test_promises_in_a_series_with_a_final_conjunction(series: str) -> None:
    norms = extract(f"The Buyer agrees {series}.").norms
    assert [n.action.text for n in norms] == [
        "pay the Fee",
        "insure the Goods",
        "notify the Seller",
    ]
    assert all(n.kind == "obligation" for n in norms)


@pytest.mark.parametrize("separator", [", ", "; "])
@pytest.mark.parametrize(("lead", "kind"), [("to", "obligation"), ("not to", "prohibition")])
def test_alternatives_do_not_turn_into_separate_duties(
    separator: str, lead: str, kind: str
) -> None:
    action = f"sell the Goods{separator}to lease them{separator}or to assign them"
    (rule,) = extract(f"The Buyer undertakes {lead} {action}.").norms
    assert rule.kind == kind
    assert rule.action.text == action


def test_a_listed_ban_keeps_all_alternatives_without_a_serial_comma() -> None:
    text = (
        "The Buyer agrees: (a) not to sell the Goods, to lease them or to assign them; "
        "(b) to insure them."
    )
    ban, duty = extract(text).norms
    assert ban.kind == "prohibition"
    assert ban.action.text == "sell the Goods, to lease them or to assign them"
    assert duty.kind == "obligation"
    assert duty.action.text == "insure them"


def test_a_semicolon_can_also_introduce_instructions_or_another_party() -> None:
    text = (
        "The Buyer agrees to pay the Fee; to obtain a receipt, contact the Seller. "
        "The Tenant undertakes to pay the rent; the Landlord agrees to insure the house."
    )
    assert [(n.bearer and n.bearer.text, n.action.text) for n in extract(text).norms] == [
        ("The Buyer", "pay the Fee"),
        ("The Tenant", "pay the rent"),
        ("the Landlord", "insure the house"),
    ]


def test_a_comma_can_also_introduce_a_purpose() -> None:
    (n,) = extract("The Buyer agrees to sign the form, to comply with local law.").norms
    assert n.action.text == "sign the form, to comply with local law"


@pytest.mark.parametrize("negative", ["Not to", "Never to"])
def test_a_nested_list_of_bans_does_not_reach_the_next_positive_promise(negative: str) -> None:
    text = (
        "The Buyer agrees to:\n1. To pay the Fee.\n"
        f"2. {negative}:\n(a) sell the Goods;\n(b) assign this Contract.\n"
        "3. To insure the Goods."
    )
    assert [(n.kind, n.label, n.action.text) for n in extract(text).norms] == [
        ("obligation", "1", "pay the Fee"),
        ("prohibition", "a", "sell the Goods"),
        ("prohibition", "b", "assign this Contract"),
        ("obligation", "3", "insure the Goods"),
    ]


@pytest.mark.parametrize("bullet", ["-", "(a)", "\u2022"])
def test_separate_bans_survive_repeated_bullets(bullet: str) -> None:
    text = (
        f"The Buyer agrees to:\n{bullet} pay the Fee;\n"
        f"{bullet} not to sell the Goods;\n{bullet} not to assign the Rights."
    )
    assert [(n.kind, n.action.text) for n in extract(text).norms] == [
        ("obligation", "pay the Fee"),
        ("prohibition", "sell the Goods"),
        ("prohibition", "assign the Rights"),
    ]


@pytest.mark.parametrize(
    ("middle", "condition", "exception", "time"),
    [
        ("and, if requested, to", "if requested", None, None),
        ("and if requested, to", "if requested", None, None),
        ("and, unless the Seller objects, to", None, "unless the Seller objects", None),
        ("and, within 30 days, to", None, None, "within 30 days"),
        ("and within 30 days to", None, None, "within 30 days"),
        ("and to promptly", None, None, "promptly"),
        ("and to not later than 1 May", None, None, "not later than 1 May"),
        ("and not later than 1 May to", None, None, "not later than 1 May"),
        ("and, by March 2, 2027, to", None, None, "by March 2, 2027"),
    ],
)
@pytest.mark.parametrize(
    "template",
    [
        "The Buyer agrees to pay the Fee {} insure the Goods.",
        "The Buyer agrees: (a) to pay the Fee {} insure the Goods.",
        "The Buyer agrees to:\n1. To pay the Fee {} insure the Goods.",
    ],
)
def test_a_qualifier_after_and_belongs_to_the_next_action(
    template: str,
    middle: str,
    condition: str | None,
    exception: str | None,
    time: str | None,
) -> None:
    text = template.format(middle)
    fee, insurance = extract(text).norms
    assert (fee.kind, fee.action.text) == ("obligation", "pay the Fee")
    assert (insurance.kind, insurance.action.text) == ("obligation", "insure the Goods")
    assert not fee.timing
    assert not fee.conditions
    assert not fee.exceptions
    for parts, expected in (
        (insurance.conditions, condition),
        (insurance.exceptions, exception),
        (insurance.timing, time),
    ):
        assert [p.text for p in parts] == ([expected] if expected else [])
        for p in parts:
            assert text[p.start : p.end] == p.text


def test_local_modifiers_do_not_move_between_duties() -> None:
    text = (
        "The Buyer agrees to promptly pay the Fee and, unless the Seller consents, "
        "not to sell the Goods and, upon delivery, to insure them."
    )
    fee, ban, insurance = extract(text).norms
    assert [p.text for p in fee.timing] == ["promptly"]
    assert not fee.exceptions
    assert not fee.conditions
    assert (ban.kind, ban.trigger.text, ban.action.text) == (
        "prohibition",
        "not to",
        "sell the Goods",
    )
    assert [p.text for p in ban.exceptions] == ["unless the Seller consents"]
    assert not ban.conditions
    assert not ban.timing
    assert (insurance.kind, insurance.action.text) == ("obligation", "insure them")
    assert [p.text for p in insurance.conditions] == ["upon delivery"]
    assert not insurance.exceptions
    assert not insurance.timing


def test_a_joined_ban_in_a_numbered_promise_keeps_its_label() -> None:
    text = (
        "The Buyer agrees to:\n1. To pay the Fee and not to sell the Goods and to insure them.\n"
        "2. Not to assign this Contract."
    )
    assert [(n.label, n.kind, n.action.text) for n in extract(text).norms] == [
        ("1", "obligation", "pay the Fee"),
        ("1", "prohibition", "sell the Goods"),
        ("1", "obligation", "insure them"),
        ("2", "prohibition", "assign this Contract"),
    ]


def test_repeated_bans_continue_past_a_semicolon_before_a_final_comma() -> None:
    text = (
        "The Tenant agrees not to waste water; not to use the equipment for other purposes, "
        "and not to place signs on the Premises without consent."
    )
    rules = extract(text).norms
    assert [n.action.text for n in rules] == [
        "waste water",
        "use the equipment for other purposes",
        "place signs on the Premises",
    ]
    assert all(n.kind == "prohibition" for n in rules)
    assert [p.text for p in rules[-1].exceptions] == ["without consent"]


def test_a_time_phrase_cannot_reach_across_another_join() -> None:
    text = (
        "The Tenant agrees to keep the Boat in good order and at all times securely "
        "moored and to pay the Fee."
    )
    keep, pay = extract(text).norms
    assert [p.text for p in keep.timing] == ["at all times"]
    assert keep.action.text.endswith("securely moored")
    assert pay.action.text == "pay the Fee"
    assert not pay.timing


@pytest.mark.parametrize(
    "action",
    [
        "provide a copy to Alice and not to Bob",
        "report to Finance and not to Support",
        "pay the Fee to the Bank and not to creditors",
        "permit the Seller not to inspect and to copy the files",
        "permit the Seller to never inspect and to copy the files",
    ],
)
def test_a_recipient_or_a_nested_verb_is_not_a_new_promise(action: str) -> None:
    (rule,) = extract(f"The Buyer agrees to {action}.").norms
    assert rule.action.text == action


def test_a_negative_can_be_followed_by_for() -> None:
    text = "The Buyer agrees to return the Goods and not to pay for delivery."
    delivery, ban = extract(text).norms
    assert (delivery.kind, delivery.action.text) == ("obligation", "return the Goods")
    assert (ban.kind, ban.action.text) == ("prohibition", "pay for delivery")
