# SPDX-License-Identifier: MIT
"""Who has to meet a standard for a proposal, report or service?"""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("subject", "actor", "requirement"),
    [
        ("All work performed by the Installer", "the Installer", "comply with the regulations"),
        ("Services provided by the Dealer", "the Dealer", "conform to the design"),
        ("Each task undertaken by the Agency", "the Agency", "meet the standard"),
        ("Any report prepared by the Seller", "the Seller", "include a summary"),
        ("A proposal by the Agent to renew the lease", "the Agent", "be consistent with the plan"),
        ("Each invoice issued by the Supplier", "the Supplier", "contain a reference"),
        ("Any application by the Tenant for renewal", "the Tenant", "conform to the rules"),
        ("Any notice given by the Tenant", "the Tenant", "be in writing"),
        ("All functions performed by the Buyer", "the Buyer", "be in accordance with the rules"),
    ],
)
def test_a_standard_applies_to_the_named_author_or_performer(
    subject: str, actor: str, requirement: str
) -> None:
    text = f"{subject} shall {requirement}."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.subject is not None
    assert duty.subject.text == subject
    assert duty.bearer is not None
    assert duty.bearer.text == text[duty.bearer.start : duty.bearer.end] == actor
    assert duty.action.text == requirement


@pytest.mark.parametrize(
    "clause",
    [
        "A report approved by the Agency shall include a summary.",
        "All work assigned by the Owner must meet the standards.",
        "The report prepared by the Tenant must be subject to approval.",
        "Any notice sent by mail shall be in writing.",
        "Any notice by the Courier shall be in writing.",
        "An invoice by Friday must include its date.",
        "All work must meet the standards.",
        "Any report by the Supplier must be reviewed.",
    ],
)
def test_approval_assignment_and_delivery_are_not_authorship(clause: str) -> None:
    (duty,) = extract(clause).norms
    assert duty.bearer is None


def test_the_reviewer_keeps_a_separate_duty() -> None:
    (duty,) = extract("An application by the Seller must be reviewed by the Agent.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == "the Agent"


@pytest.mark.parametrize("reference", ["paragraph I.D.", "article B.C.", "clause V.A.B."])
def test_a_citation_can_also_end_the_sentence(reference: str) -> None:
    text = (
        f"The Agent shall send the proposal to the Buyer under {reference} "
        "Any proposal by the Seller must be consistent with the plan."
    )
    delivery, standard = extract(text).norms
    assert delivery.action.text == f"send the proposal to the Buyer under {reference}"
    assert [p.text for p in delivery.counterparties] == ["the Buyer"]
    assert standard.subject is not None
    assert standard.subject.text == "Any proposal by the Seller"
    assert standard.bearer is not None
    assert standard.bearer.text == "the Seller"


@pytest.mark.parametrize(
    "action",
    [
        "send notices under paragraph A.B. to the Agent",
        "send notice to the U.S. Agency",
        "deliver the parcels to J.D. Brown",
    ],
)
def test_a_citation_or_name_can_continue_in_the_same_sentence(action: str) -> None:
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action
