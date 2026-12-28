# SPDX-License-Identifier: MIT
"""Assurances of quality, product conditions and limits on responsibility."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("actor", "lead", "assurance"),
    [
        ("The Vendor", "", "warrants that the filters will be free from defects"),
        ("The Dealers", "", "warrant the components are free of all defects"),
        ("The Sellers", "", "guarantee that the device is free of any material defect"),
        ("The Supplier", "hereby ", "guarantees the goods to be free from latent defects"),
        ("Orla", "", "warrants that the parts shall be free from manufacturing defects"),
        ("Alder & Vale BV", "", "warrants that all motors supplied will be free of defects"),
        ("The Dealer", "represents and ", "warrants that the goods must be free from defects"),
        ("The Dealer", "hereby represents and ", "warrants that all the parts are free of defects"),
    ],
)
def test_a_single_direct_warranty_has_an_actor_and_exact_evidence(
    actor: str, lead: str, assurance: str
) -> None:
    text = f"{actor} {lead}{assurance} for six months."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.bearer is not None
    assert duty.bearer.text == text[duty.bearer.start : duty.bearer.end] == actor
    assert duty.trigger.text == assurance.split(maxsplit=1)[0]
    assert duty.action.text == text[duty.action.start : duty.action.end] == assurance
    assert [p.text for p in duty.timing] == ["for six months"]


@pytest.mark.parametrize(
    "clause",
    [
        "The goods are free from defects.",
        "The parts will be free of defects.",
        "The Agency believes the Supplier warrants that the goods will be free of defects.",
        "The Supplier does not warrant that the goods will be free from defects.",
        "No party guarantees that the goods will be free of defects.",
        "The Supplier never warrants that the parts will be free from defects.",
        "The Dealer disclaims any warranty that the goods shall be free from defects.",
        "The Dealer guarantees that it is free of liability for defects.",
        "The Dealer warrants that the goods will be free of defect claims.",
        "The Dealer warrants that it believes the goods are free of defects.",
        "The Dealer warrants that the staff believe the parts will be free of defects.",
        "The Seller represents that the goods will be free of defects.",
        "Does the Dealer warrant that the goods shall be free from defects?",
        "THE DEALER DOES NOT WARRANT THAT THE PARTS SHALL BE FREE FROM DEFECTS.",
        "The goods shall not be free from defects.",
    ],
)
def test_a_description_denial_or_report_does_not_create_a_warranty(clause: str) -> None:
    assert not extract(clause).norms


@pytest.mark.parametrize(
    ("actor", "time", "subject"),
    [
        ("The Seller", "for two years", "the parts"),
        ("Orla", "during the warranty period", "the products"),
        ("The Vendor", "for a period of 18 months after delivery", "new devices"),
    ],
)
def test_shared_warrantor_time_and_subject_exception(actor: str, time: str, subject: str) -> None:
    text = (
        f"{actor} warrants that {time}, {subject}, except the seals, "
        "shall perform substantially in accordance with the manual "
        "and shall be free from all defects in manufacture."
    )
    first, second = extract(text).norms
    assert first.action.text == "perform substantially in accordance with the manual"
    assert second.action.text == "be free from all defects in manufacture"
    for duty in (first, second):
        assert duty.kind == "obligation"
        assert duty.bearer is not None
        assert duty.bearer.text == actor
        assert duty.subject is not None
        assert duty.subject.text == subject
        assert [p.text for p in duty.timing] == [time]
        assert [p.text for p in duty.exceptions] == ["except the seals"]


@pytest.mark.parametrize(
    "lead",
    [
        "The Agent may warrant",
        "The Dealer is not required to warrant",
        "The Seller has no duty to warrant",
        "The Seller does not guarantee",
        "The Buyer reports that the Seller warrants",
        "If the Supplier warrants",
        "No party warrants",
        "The Seller disclaims any warranty",
    ],
)
def test_an_intervening_time_does_not_turn_an_embedded_clause_into_a_duty(lead: str) -> None:
    text = (
        f"{lead} that for two years, the goods, except the seals, "
        "shall perform in accordance with the manual and shall be free of defects."
    )
    assert not [d for d in extract(text).norms if d.kind == "obligation"]


def test_subsequent_actor_does_not_inherit_a_product_exception() -> None:
    text = (
        "The parts, except the seals, shall perform in accordance with the manual "
        "and the Agent shall test the filters."
    )
    standard, test = extract(text).norms
    assert standard.bearer is None
    assert [p.text for p in standard.exceptions] == ["except the seals"]
    assert test.bearer is not None
    assert test.bearer.text == "the Agent"
    assert not test.exceptions


def test_a_product_standard_can_lack_a_named_warrantor() -> None:
    (standard,) = extract("The replacement components must be free of defects.").norms
    assert standard.kind == "obligation"
    assert standard.action.text == "be free of defects"
    assert standard.bearer is None


def test_a_warranty_can_be_a_condition_on_someone_elses_duty() -> None:
    condition = "If the Vendor warrants that the parts are free of defects"
    (duty,) = extract(f"{condition}, the Buyer shall accept the parts.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == "the Buyer"
    assert [p.text for p in duty.conditions] == [condition]


def test_permission_to_inspect_is_not_a_product_standard() -> None:
    (right,) = extract("The Dealer shall be free to inspect the Goods.").norms
    assert right.kind == "right"
    assert right.action.text == "inspect the Goods"
