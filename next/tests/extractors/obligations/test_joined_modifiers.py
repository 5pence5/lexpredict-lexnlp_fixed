# SPDX-License-Identifier: MIT
"""Separate a list's continuing promise from actors and qualifiers in parentheses."""

import pytest

from lexnext.extractors.obligations import extract

OPENING = "The Hirer covenants with the Owner:\n1.1 To keep the key.\n1.2 To "


@pytest.mark.parametrize(
    "first",
    [
        "maintain the pump (allowing the Inspector to inspect it)",
        "maintain the pump (allowing the Inspector to inspect it) and keep it dry",
        "inspect the tank (allowing the Agent to enter and check the seal)",
    ],
)
def test_return_to_the_promisor_after_parentheses(first: str) -> None:
    text = (
        f"{OPENING}{first} and will duly and punctually pay all costs within three days "
        "and will on demand produce the receipts to the Owner."
    )
    _, main, pay, show = extract(text).norms
    assert main.action.text == first
    assert not main.timing
    assert pay.verb.text == "pay"
    assert pay.action.text == "pay all costs"
    assert [p.text for p in pay.timing] == ["within three days"]
    assert not pay.conditions
    assert show.verb.text == "produce"
    assert not show.timing
    assert [p.text for p in show.conditions] == ["on demand"]
    assert [p.text for p in show.counterparties] == ["the Owner"]
    for duty in main, pay, show:
        assert duty.label == "1.2"
        assert duty.bearer
        assert duty.bearer.text == "The Hirer"
        assert duty.bearer.start == 0
        assert duty.subject == duty.bearer
        assert text[duty.span.start : duty.span.end] == duty.span.text


@pytest.mark.parametrize("force", ["will not", "must not", "shall not"])
def test_the_following_ban_keeps_its_own_force(force: str) -> None:
    text = (
        f"{OPENING}maintain the pump (allowing the Inspector to inspect it) "
        f"and {force} rent the shop."
    )
    _, _, ban = extract(text).norms
    assert ban.kind == "prohibition"
    assert ban.trigger.text == force
    assert ban.bearer
    assert ban.bearer.text == "The Hirer"


def test_a_modal_inside_the_parenthesis_keeps_its_own_actor() -> None:
    text = (
        f"{OPENING}maintain the roof (except the wing which the Agent owns and will repair) "
        "and will pay all costs."
    )
    _, maintain, repair, pay = extract(text).norms
    assert maintain.action.text == "maintain the roof"
    assert [p.text for p in maintain.exceptions] == [
        "except the wing which the Agent owns and will repair"
    ]
    assert repair.bearer
    assert repair.bearer.text == "the Agent"
    assert pay.bearer
    assert pay.bearer.text == "The Hirer"
    assert not pay.exceptions


@pytest.mark.parametrize(
    "content",
    [
        "maintain the roof (the Inspector may visit) and the Agent will pay the costs",
        "ensure that the Agent repairs the roof and will pay the costs",
    ],
)
def test_a_local_actor_outside_parentheses_keeps_the_duty(content: str) -> None:
    pay = extract(f"{OPENING}{content}.").norms[-1]
    assert pay.bearer
    assert pay.bearer.text == "the Agent"
    assert pay.action.text == "pay the costs"


@pytest.mark.parametrize("connector", ["and", "or"])
@pytest.mark.parametrize("comma", ["", ","])
def test_two_adverbs_do_not_replace_the_action(connector: str, comma: str) -> None:
    text = f"The Seller shall not directly {connector} indirectly{comma} market the goods."
    (ban,) = extract(text).norms
    assert ban.verb.text == "market"
    assert ban.action.text == "market the goods"
    assert ban.kind == "prohibition"


def test_a_timed_adverb_in_a_pair_is_still_timing() -> None:
    (duty,) = extract("The Dealer shall promptly and accurately submit the invoice.").norms
    assert [t.text for t in duty.timing] == ["promptly"]
    assert duty.action.text == "submit the invoice"


def test_a_negative_lead_and_consent_exception_apply_to_each_item() -> None:
    text = (
        "The Seller shall not, without the Buyer's consent, directly or indirectly "
        "(i) lease the property or (ii) sell the property."
    )
    lease, sell = extract(text).norms
    assert [n.verb.text for n in (lease, sell)] == ["lease", "sell"]
    for ban in lease, sell:
        assert ban.kind == "prohibition"
        assert [e.text for e in ban.exceptions] == ["without the Buyer's consent"]


def test_a_separate_promise_to_control_agents_survives_the_two_bans() -> None:
    text = (
        "During the season the Seller shall not, and shall cause its agents not to, "
        "directly or indirectly, in any manner: (a) share the list or (b) hire the staff."
    )
    share, hire, cause = extract(text).norms
    assert [n.kind for n in (share, hire, cause)] == ["prohibition", "prohibition", "obligation"]
    assert cause.verb.text == "cause"
    assert cause.action.text.startswith("cause its agents not to")
    assert [n.action.text for n in (share, hire)] == ["share the list", "hire the staff"]
    for n in share, hire, cause:
        assert n.bearer
        assert n.bearer.text == "the Seller"
        assert [t.text for t in n.timing] == ["During the season"]


def test_shared_liability_is_not_an_action_named_and() -> None:
    text = "The Buyer and the Seller are jointly and severally liable for the costs."
    (liability,) = extract(text).norms
    assert liability.trigger.text == "are jointly and severally liable for"
    assert liability.verb.text == "costs"
    assert liability.bearer
    assert liability.bearer.text == "The Buyer and the Seller"
