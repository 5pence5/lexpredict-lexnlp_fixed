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


@pytest.mark.parametrize("negative", ["never", "not", "never to", "not to", "to never", "to not"])
def test_each_item_keeps_its_own_negative_and_time(negative: str) -> None:
    text = (
        "The Buyer shall: (a) pay the rent no later than Tuesday; "
        f"(b) {negative} sell the Goods; and (c) not later than 1 May send notice."
    )
    norms = extract(text).norms
    assert [(n.label, n.kind, n.action.text, [t.text for t in n.timing]) for n in norms] == [
        ("(a)", "obligation", "pay the rent", ["no later than Tuesday"]),
        ("(b)", "prohibition", "sell the Goods", []),
        ("(c)", "obligation", "send notice", ["not later than 1 May"]),
    ]
    assert all(n.bearer and n.bearer.text == "The Buyer" for n in norms)


@pytest.mark.parametrize("negative", ["never to", "not to", "to never", "to not"])
def test_a_ban_followed_by_a_positive_promise(negative: str) -> None:
    text = f"The Seller agrees {negative} sell the Goods and to insure them."
    ban, duty = extract(text).norms
    assert (ban.kind, ban.trigger.text, ban.action.text) == (
        "prohibition",
        f"agrees {negative}",
        "sell the Goods",
    )
    assert (duty.kind, duty.trigger.text, duty.action.text) == (
        "obligation",
        "agrees",
        "insure them",
    )


@pytest.mark.parametrize("negative", ["never to", "not to", "to never", "to not"])
def test_joined_actions_keep_the_same_label_and_no_duplicate(negative: str) -> None:
    norms = extract(
        f"The Buyer agrees: (a) to pay the Fee and {negative} disclose the Data; "
        "(b) to allow the Seller to inspect and to copy the records."
    ).norms
    assert [(n.label, n.kind, n.action.text) for n in norms] == [
        ("(a)", "obligation", "pay the Fee"),
        ("(a)", "prohibition", "disclose the Data"),
        ("(b)", "obligation", "allow the Seller to inspect and to copy the records"),
    ]


def test_a_list_ends_when_its_parent_section_changes() -> None:
    norms = extract(
        "The Tenant covenants with the Landlord:\n"
        "4.1 To pay the rent.\n4.2 Never to keep pets.\n4.3 To never sell or to lease the Land.\n"
        "5.1 Upon repayment in full of the First Charge unless the Tenant pays.\n"
        "5.2 To obtain a release, contact the Landlord."
    ).norms
    assert [(n.kind, n.label, n.action.text) for n in norms] == [
        ("obligation", "4.1", "pay the rent"),
        ("prohibition", "4.2", "keep pets"),
        ("prohibition", "4.3", "sell or to lease the Land"),
    ]
    assert all(n.bearer and n.bearer.text == "The Tenant" for n in norms)


def test_skipping_a_time_does_not_make_an_adjective_a_command() -> None:
    text = (
        "The Applicant shall:\n4.1 insure the Goods.\n4.2 pay the Fee.\n"
        "4.3 During this period, grant-funded assets remain under review."
    )
    assert [n.verb.text for n in extract(text).norms] == ["insure", "pay"]


def test_a_nested_ban_lasts_only_to_the_end_of_its_item() -> None:
    norms = extract(
        "The Tenant agrees to:\n1. Never to:\n(a) assign this Lease.\n"
        "(b) sell the Premises.\n2. To pay the rent."
    ).norms
    assert [(n.kind, n.action.text) for n in norms] == [
        ("prohibition", "assign this Lease"),
        ("prohibition", "sell the Premises"),
        ("obligation", "pay the rent"),
    ]


@pytest.mark.parametrize("tail", ["-", "\u2013", "(a)", "1. Never to:", "(a) to pay and not to"])
def test_a_list_may_end_mid_item(tail: str) -> None:
    text = f"The Buyer agrees:\n{tail}"
    expected = ["pay"] if "pay" in tail else []
    assert [n.verb.text for n in extract(text).norms] == expected
