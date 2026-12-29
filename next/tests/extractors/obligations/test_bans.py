# SPDX-License-Identifier: MIT
"""Bans: what only sounds like one, whom it binds, and where it ends. All wording is invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.model import Norm


def ban(text: str) -> Norm:
    found = [n for n in extract(text).norms if n.kind == "prohibition"]
    assert len(found) == 1, found
    return found[0]


@pytest.mark.parametrize(
    "text",
    [
        # a case that a rule supposes
        "If the goods cannot be delivered on time, the Seller shall inform the Buyer.",
        "The Tenant may end this lease where the house cannot be used for more than 30 days.",
        "The Tenant must repair the roof when, due to storms, the house cannot be lived in.",
        "The Buyer may cancel upon any of these events:\n1. the seller cannot repair the engine;\n"
        "2. the engine catches fire.",
        "Case\tHelp\nTrain cannot run\tBus or taxi",
        # a fact or a risk
        "The exact date cannot be confirmed yet.",
        "You may not receive all of your money back.",
        "There is a risk that planning permission may not be granted.",
        # what words or events do
        "Omission to demand rent is no waiver, nor shall it discharge the Tenant.",
        "Titles are not to be used in interpreting this Lease.",
        "The day of delivery shall not be counted.",
        # what somebody states about signing
        "The signing of this Lease by the Tenant will not violate any law.",
        "The Bank confirms that the money was not and will not be derived from theft.",
    ],
)
def test_no_ban(text: str) -> None:
    assert [n for n in extract(text).norms if n.kind == "prohibition"] == []


@pytest.mark.parametrize(
    ("text", "kind", "bearer", "action"),
    [
        (
            "The Consultant shall not be restricted from working for others.",
            "right",
            "The Consultant",
            "working for others",
        ),
        (
            "No Tenant shall be prevented from putting up a flag.",
            "right",
            "Tenant",
            "putting up a flag",
        ),
        (
            "The Landlord may, at its option, not rebuild the barn.",
            "right",
            "The Landlord",
            "not rebuild the barn",
        ),
        (
            "Trainees shall not be expected to work at night.",
            "exemption",
            "Trainees",
            "work at night",
        ),
        (
            "Rent shall not be payable for the month of May.",
            "exemption",
            None,
            "be payable for the month of May",
        ),
    ],
)
def test_a_freedom_or_a_relief(text: str, kind: str, bearer: str | None, action: str) -> None:
    [norm] = extract(text).norms
    assert (norm.kind, norm.bearer and norm.bearer.text, norm.action.text) == (kind, bearer, action)


@pytest.mark.parametrize(
    ("text", "bearer"),
    [
        ("The deposit may not be used except by the Landlord.", None),
        ("The Tenant shall sweep the yard. It shall be forbidden to light fires there.", None),
        ("The Bank shall lend the Farmer Rs 9,000. It shall not carry interest.", None),
        ("PETS\nTenant shall not keep pets.", "Tenant"),
        ("The User, on behalf of its staff and visitors, shall not enter the plant.", "The User"),
    ],
)
def test_who_is_bound(text: str, bearer: str | None) -> None:
    norm = ban(text)
    assert (norm.bearer and norm.bearer.text) == bearer


def test_a_pronoun_does_not_mean_a_name_in_an_aside() -> None:
    norm = ban("The Buyer shall wait until the Bank has paid. It shall not move the van earlier.")
    assert norm.bearer_resolved is not None
    assert norm.bearer_resolved.text == "The Buyer"


def test_whose_promise_it_is() -> None:
    norm = ban("The School must obtain the Mayor's promise that he will not close the road.")
    assert norm.bearer_resolved is not None
    assert norm.bearer_resolved.text == "the Mayor"


@pytest.mark.parametrize(
    ("text", "action"),
    [
        (
            "The Owner shall not unreasonably withhold its consent.",
            "unreasonably withhold its consent",
        ),
        (
            "The Library shall not, either by itself or through its staff, printers or others, "
            "copy the films.",
            "copy the films",
        ),
        (
            "The Tenant shall not smoke in the flat\n7. Deposit\nThe rent is due.",
            "smoke in the flat",
        ),
        ("The Tenant shall not swim in the lake\nSchedule 2\nTools", "swim in the lake"),
        (
            "The Owner may build, with the consent of the City, which shall not be unreasonably "
            "withheld, a pier.",
            "be unreasonably withheld",
        ),
        (
            "The Employer shall not ask a Picker to sign a form in which the Picker gives up leave and "
            "undertakes to work nights.",
            "ask a Picker to sign a form in which the Picker gives up leave and undertakes to work "
            "nights",
        ),
    ],
)
def test_the_act(text: str, action: str) -> None:
    assert ban(text).action.text == action


@pytest.mark.parametrize(
    ("text", "exceptions"),
    [
        (
            "Visitors shall not bring pets; provided, however, small dogs are allowed.",
            ["provided, however, small dogs are allowed"],
        ),
        (
            "The Clerk shall not work elsewhere, except that: (a) the Clerk may teach; and (b) the "
            "Clerk may write.",
            ["except that: (a) the Clerk may teach; and (b) the Clerk may write"],
        ),
        (
            "The Tenant shall not paint the walls, it being agreed that the Tenant may paint the "
            "kitchen.",
            ["it being agreed that the Tenant may paint the kitchen"],
        ),
        (
            "A partner that leaves has no vote except under clause 5, and no refund shall be made "
            "except on closure.",
            ["except on closure"],
        ),
    ],
)
def test_exceptions(text: str, exceptions: list[str]) -> None:
    assert [e.text for e in ban(text).exceptions] == exceptions


def test_an_ending_shared_by_two_bans() -> None:
    found = extract("The van shall not be sold, nor shall it be lent without the Bank's consent.")
    assert [[e.text for e in n.exceptions] for n in found.norms] == [
        ["without the Bank's consent"],
        ["without the Bank's consent"],
    ]


def test_a_time_limit_goes_on_after_an_aside() -> None:
    norm = ban("The Tenant must not dig until the City has agreed, by letter, to move the pipes.")
    assert [t.text for t in norm.timing] == [
        "until the City has agreed, by letter, to move the pipes"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The price shall not exceed CHF 5,000.",
        "The Tenant shall not give bank details by phone.",
    ],
)
def test_no_other_side(text: str) -> None:
    assert ban(text).counterparties == ()
