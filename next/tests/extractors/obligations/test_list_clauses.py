# SPDX-License-Identifier: MIT
"""Separate two named actors in one item of a list opened by a modal."""

import pytest

from lexnext.extractors.obligations import extract


def _list(item: str) -> str:
    return f"The Buyer shall:\n(a) sign forms;\n(b) {item}; and\n(c) report any loss."


def test_each_item_can_introduce_another_actor() -> None:
    text = """The Buyer shall:
(a) sign forms and Orla must pay a fee;
(b) inspect goods but Pike may return them; and
(c) report any loss; the Agent must not destroy records."""
    norms = extract(text).norms
    assert [(n.label, n.bearer and n.bearer.text, n.kind, n.action.text) for n in norms] == [
        ("(a)", "The Buyer", "obligation", "sign forms"),
        ("(b)", "The Buyer", "obligation", "inspect goods"),
        ("(c)", "The Buyer", "obligation", "report any loss"),
        (None, "Orla", "obligation", "pay a fee"),
        (None, "Pike", "right", "return them"),
        (None, "the Agent", "prohibition", "destroy records"),
    ]


@pytest.mark.parametrize("join", [", and ", "; "])
def test_the_second_subject_can_be_joint(join: str) -> None:
    text = _list(f"inspect goods{join}Pike and Orla shall pay fees")
    _, inspect, _, pay = extract(text).norms
    assert inspect.action.text == "inspect goods"
    assert pay.bearer
    assert pay.bearer.text == "Pike and Orla"
    assert pay.action.text == "pay fees"


def test_a_payee_before_the_join_is_not_a_joint_subject() -> None:
    text = _list("pay the Seller and the Agent shall inspect the goods")
    _, pay, _, inspect = extract(text).norms
    assert pay.action.text == "pay the Seller"
    assert [p.text for p in pay.counterparties] == ["the Seller"]
    assert inspect.bearer
    assert inspect.bearer.text == "the Agent"
    assert inspect.action.text == "inspect the goods"


def test_terms_do_not_leak_in_either_direction() -> None:
    text = _list(
        "inspect goods within two days and the Seller shall pay $10 to the Agent "
        "within ten days unless goods are damaged"
    )
    _, inspect, _, pay = extract(text).norms
    assert inspect.action.text == "inspect goods"
    assert [p.text for p in inspect.timing] == ["within two days"]
    assert not inspect.counterparties
    assert not inspect.exceptions
    assert pay.action.text == "pay $10 to the Agent"
    assert [p.text for p in pay.counterparties] == ["the Agent"]
    assert [p.text for p in pay.timing] == ["within ten days"]
    assert [p.text for p in pay.exceptions] == ["unless goods are damaged"]


@pytest.mark.parametrize(("join", "condition"), [(" and, ", "if late"), ("; ", "upon receipt")])
def test_a_condition_can_open_the_second_clause(join: str, condition: str) -> None:
    text = _list(f"inspect goods{join}{condition}, the Seller shall pay fees")
    _, inspect, _, pay = extract(text).norms
    assert inspect.action.text == "inspect goods"
    assert not inspect.conditions
    assert [p.text for p in pay.conditions] == [condition]


@pytest.mark.parametrize("opening", ["after receipt", "upon receipt", "within two days"])
def test_a_qualifier_can_open_the_whole_item(opening: str) -> None:
    text = _list(f"{opening}, inspect goods and the Seller shall pay fees")
    _, inspect, _, pay = extract(text).norms
    assert inspect.action.text == "inspect goods"
    assert [p.text for p in inspect.conditions + inspect.timing] == [opening]
    assert pay.conditions == inspect.conditions
    assert pay.timing == inspect.timing


@pytest.mark.parametrize(
    "action",
    [
        "inspect goods and the labels",
        "inspect goods and report any defects",
        "inspect goods which the Seller may supply",
        "inspect goods and notify the Seller that the Agent must pay",
        "inspect goods that the Seller must seal and the Agent must return",
    ],
)
def test_a_noun_or_embedded_clause_does_not_end_the_action(action: str) -> None:
    _, inspect, _ = extract(_list(action)).norms
    assert inspect.action.text == action
