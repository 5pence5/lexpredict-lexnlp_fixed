# SPDX-License-Identifier: MIT
"""Keep headings and opening criteria separate from the duty holder."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.tokens import after_number, blocks, tokenize


@pytest.mark.parametrize("heading", ["Duties of the Agent", "Rights and Duties", "Rules for Orla"])
@pytest.mark.parametrize("child", ["7.1", "7.3(a)", "7.4(1A)"])
def test_a_flattened_title_does_not_name_the_actor(heading: str, child: str) -> None:
    body = "The Seller shall deliver the goods"
    text = f"7. {heading} {child} {body}."
    (duty,) = extract(text).norms
    assert duty.bearer is not None
    assert duty.bearer.text == "The Seller"
    assert duty.span.text == text[duty.span.start : duty.span.end] == body


def test_a_named_actor_keeps_both_promises() -> None:
    text = (
        "4. Duties of the Buyer 4.1 Orla shall send a receipt "
        "and shall, at its own cost, collect the boxes."
    )
    first, second = extract(text).norms
    assert first.bearer is not None
    assert first.bearer.text == "Orla"
    assert second.bearer == first.bearer
    assert first.action.text == "send a receipt"
    assert second.action.text == "collect the boxes"


def test_a_heading_cannot_override_the_rule_or_its_condition() -> None:
    text = "3. Duties of Orla 3.2 If payment is late, the Agent may cancel."
    (option,) = extract(text).norms
    assert option.kind == "right"
    assert option.bearer is not None
    assert option.bearer.text == "the Agent"
    assert [p.text for p in option.conditions] == ["If payment is late"]
    (ban,) = extract("3. Duties of Orla 3.2 No Agent shall give notice.").norms
    assert ban.kind == "prohibition"


@pytest.mark.parametrize("label", ["(2A)", "(17B)", "Clause 8(2C)", "3.1(3A)(ii)"])
def test_an_inserted_subclause_has_its_own_party(label: str) -> None:
    (rule,) = extract(f"{label} The Agency must observe the code.").norms
    assert rule.bearer is not None
    assert rule.bearer.text == "The Agency"
    assert rule.action.text == "observe the code"


@pytest.mark.parametrize(
    "title",
    [
        "4. Duties of the Seller 5.1",
        "4. Duties of the Seller 4.1%",
        "4. Duties of the Seller 4.1.2.3.4",
        "(3 A)",
        "(3 AB)",
    ],
)
def test_an_unrelated_number_or_quantity_is_not_a_child_label(title: str) -> None:
    toks = tokenize(f"{title} The Seller must pay the fee.")
    assert after_number(toks, 0, len(toks)) == 0


@pytest.mark.parametrize("name", ["Lotus 1.1 Holdings Inc", "Project 1.1 PLC"])
def test_the_decimal_in_a_name_is_preserved(name: str) -> None:
    (duty,) = extract(f"1. {name} must pay the fee.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == name


@pytest.mark.parametrize(
    "criterion",
    ["the length of the lease", "a review of the application", "the cost of this service"],
)
@pytest.mark.parametrize("actor", ["the tenant(s)", "the lender", "the Buyer"])
@pytest.mark.parametrize("gap", [", ", " "])
def test_the_criterion_stays_with_the_duty(criterion: str, actor: str, gap: str) -> None:
    condition = f"Depending on {criterion}"
    text = f"{condition}{gap}{actor} must give notice."
    (duty,) = extract(text).norms
    assert duty.bearer is not None
    assert duty.bearer.text == actor
    assert duty.action.text == "give notice"
    assert [p.text for p in duty.conditions] == [condition]


def test_an_earlier_table_does_not_supply_a_period_or_condition() -> None:
    table = "One year or less\n\nNo more than two weeks written notice"
    condition = "Depending on the value of the contract"
    rule = f"{condition} the Buyer must give notice"
    text = f"{table}\n\n{rule}."
    (duty,) = extract(text).norms
    assert duty.span.text == rule
    assert [p.text for p in duty.conditions] == [condition]
    assert not duty.timing
    toks = tokenize(text)
    assert len(blocks(toks, rules=True)) == 2
    assert len(blocks(toks)) == 1


def test_a_modal_inside_the_criterion_is_not_a_separate_rule() -> None:
    condition = "Depending on whether the Seller must deliver the goods"
    (option,) = extract(f"{condition}, the Buyer may cancel.").norms
    assert option.kind == "right"
    assert option.bearer is not None
    assert option.bearer.text == "the Buyer"
    assert [p.text for p in option.conditions] == [condition]


def test_a_trailing_modifier_does_not_change_the_scope_of_the_action() -> None:
    action = "report income depending on the age of the equipment"
    (duty,) = extract(f"The Seller shall {action}.").norms
    assert duty.action.text == action


@pytest.mark.parametrize("preamble", ["", "Receipts for February 2027\n\n5.3 "])
def test_a_transition_is_neither_a_name_nor_a_deadline(preamble: str) -> None:
    (duty,) = extract(f"{preamble}As a result Orla will pay a rebate.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == "Orla"
    assert duty.action.text == "pay a rebate"
    assert not duty.timing
