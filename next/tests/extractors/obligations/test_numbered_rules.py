# SPDX-License-Identifier: MIT
"""Headings, numbered promises, and wrapped quantities in invented contracts."""

import pytest

from lexnext import extract as core_extract
from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.plugin import NormValue
from lexnext.extractors.obligations.tokens import blocks, tokenize


@pytest.mark.parametrize(
    "label",
    [
        "DELIVERY\n1.1",
        "Delivery and return\n1.1",
        "Delivery and Return\nSection 1.1",
        "DELIVERY AND RETURN\n1.1(a)(ii)",
        "ARTICLE I - DELIVERY AND RETURN\nSection 1.1",
        "1. DELIVERY AND RETURN 1.1",
        "Section 1234",
        "Clause 3(a)",
        "§ 1.2(b)(iii)",
        "7B. Rules on shipping important boxes\n\n(1)",
        "The requirements of the clause.\n\n(3)",
    ],
)
@pytest.mark.parametrize("actor", ["Orla", "The Supplier"])
def test_heading_and_label_are_outside_the_duty(label: str, actor: str) -> None:
    body = f"{actor} shall deliver the crates"
    text = f"{label} {body}."
    (norm,) = extract(text).norms
    assert norm.subject == norm.bearer
    assert norm.bearer is not None
    assert norm.bearer.text == text[norm.bearer.start : norm.bearer.end] == actor
    assert norm.span.text == text[norm.span.start : norm.span.end] == body


@pytest.mark.parametrize("form", ["1.{}", "{}.", "Section 1.{}"])
def test_consecutive_promises_can_lack_a_final_stop(form: str) -> None:
    labels = [form.format(i) for i in (1, 2, 3)]
    text = (
        f"{labels[0]} Orla shall deliver the Goods\n"
        f"{labels[1]} Pike shall inspect the Goods\n"
        f"{labels[2]} The Buyer may reject a shipment."
    )
    norms = extract(text).norms
    assert [(n.kind, n.bearer and n.bearer.text, n.action.text) for n in norms] == [
        ("obligation", "Orla", "deliver the Goods"),
        ("obligation", "Pike", "inspect the Goods"),
        ("right", "The Buyer", "reject a shipment"),
    ]


def test_passives_conditions_and_negation_survive_the_heading() -> None:
    text = (
        "RETURNS\n1.1 The Goods must be returned by Orla.\n"
        "PAYMENT\n2.1 If the invoice is valid, Pike must pay the fee.\n"
        "INSPECTION\n3.1 The Agent must not sell the parts.\n"
        "Delivery and return\n4.1 The Broker need not give notice."
    )
    passive, conditional, ban, exemption = extract(text).norms
    assert passive.subject is not None
    assert passive.subject.text == "The Goods"
    assert passive.bearer is not None
    assert passive.bearer.text == "Orla"
    assert [c.text for c in conditional.conditions] == ["If the invoice is valid"]
    assert conditional.bearer is not None
    assert conditional.bearer.text == "Pike"
    assert ban.kind == "prohibition"
    assert ban.bearer is not None
    assert ban.bearer.text == "The Agent"
    assert exemption.kind == "exemption"
    assert exemption.bearer is not None
    assert exemption.bearer.text == "The Broker"


@pytest.mark.parametrize(
    "action",
    [
        "pay\n1.2 Dollars",
        "pay\n1.2 USD",
        "pay\n1.2 Percent of the price",
        "provide\n1.2 Business Days of notice",
        "pay the amount in Section\n1.2 of this Agreement",
    ],
)
def test_a_wrapped_quantity_or_reference_stays_with_its_action(action: str) -> None:
    text = f"1.1 The Buyer shall {action} if the Seller will give notice."
    (norm,) = extract(text).norms
    assert norm.action.text == action
    assert [c.text for c in norm.conditions] == ["if the Seller will give notice"]


def test_a_repeated_count_is_not_a_subclause() -> None:
    text = "1.1 The Buyer shall pay within thirty\n(30) Business Days of receipt."
    (norm,) = extract(text).norms
    assert [p.text for p in norm.timing] == ["within thirty\n(30) Business Days of receipt"]


def test_an_internal_decimal_does_not_turn_a_company_suffix_into_the_actor() -> None:
    (norm,) = extract("1. PROJECT 1.1 PLC must pay the fee.").norms
    assert norm.bearer is not None
    assert norm.bearer.text == "PROJECT 1.1 PLC"


def test_rule_boundaries_do_not_move_the_model_windows() -> None:
    text = "DELIVERY\n1.1 Orla shall deliver crates."
    tokens = tokenize(text)
    assert blocks(tokens) == [(0, len(tokens))]
    assert blocks(tokens, rules=True) == [(0, 1), (1, len(tokens))]
    (actual,) = core_extract(text, locale="en", kinds={"obligation"})
    assert isinstance(actual.value, NormValue)
    assert actual.value.actor == "Orla"
    assert actual.text == "Orla shall deliver crates"
