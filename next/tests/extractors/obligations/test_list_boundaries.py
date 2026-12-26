# SPDX-License-Identifier: MIT
"""A numbered paragraph after a list can have its own actor and deadline."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.tokens import items, tokenize

LIST = "Orla must:\n(a) inspect the goods; and\n(b) return the goods.\n\n"


@pytest.mark.parametrize("label", ["(2)", "3.2.1", "•"])
@pytest.mark.parametrize(
    ("intro", "actor"),
    [("", "The Seller"), ("", "Pike"), ("Upon receipt, ", "the Seller")],
)
def test_the_next_clause_has_its_own_actor_and_deadline(label: str, intro: str, actor: str) -> None:
    text = f"{LIST}{label} {intro}{actor} shall pay within ten days."
    inspect, send, pay = extract(text).norms
    assert [(n.label, n.action.text) for n in (inspect, send)] == [
        ("(a)", "inspect the goods"),
        ("(b)", "return the goods"),
    ]
    for duty in inspect, send:
        assert duty.bearer
        assert duty.bearer.text == "Orla"
        assert not duty.timing
        assert not duty.conditions
        assert duty.span.end < text.index(label)
    assert pay.bearer
    assert pay.bearer.text == actor
    assert [p.text for p in pay.timing] == ["within ten days"]
    assert [p.text for p in pay.conditions] == (["Upon receipt"] if intro else [])


def test_a_new_ban_does_not_end_the_last_item_with_an_exception() -> None:
    text = f"{LIST}(2) The Seller shall not resell the goods without consent."
    _, send, ban = extract(text).norms
    assert send.action.text == "return the goods"
    assert not send.exceptions
    assert ban.kind == "prohibition"
    assert [s.text for s in ban.exceptions] == ["without consent"]


def test_a_second_list_can_have_its_own_lead() -> None:
    text = f"{LIST}(2) The Seller must:\n(i) pay the fee; and\n(ii) send receipts."
    assert [(n.bearer and n.bearer.text, n.action.text) for n in extract(text).norms] == [
        ("Orla", "inspect the goods"),
        ("Orla", "return the goods"),
        ("The Seller", "pay the fee"),
        ("The Seller", "send receipts"),
    ]


def test_nested_objects_with_a_relative_clause_remain_inside_their_item() -> None:
    action = "replace the following:\n(1) Filters which the Seller may supply; and\n(2) worn belts"
    text = f"Orla shall:\n(a) inspect the goods; and\n(b) {action}."
    _, replace = extract(text).norms
    assert replace.action.text == action


def test_each_label_closes_its_predecessor_and_any_nested_items() -> None:
    text = "(a) inspect:\n(1) parts;\n(i) filters;\n(ii) belts;\n(2) seals;\n(b) finish."
    words = tokenize(text, rules=True)
    labels = items(words, 0, len(words))
    actual = [
        (words[x.start].text, x.group, x.depth, words[x.end].text if x.end < len(words) else None)
        for x in labels
    ]
    assert actual == [
        ("(a)", 1, 1, "(b)"),
        ("(1)", 2, 2, "(2)"),
        ("(i)", 3, 3, "(ii)"),
        ("(ii)", 3, 3, "(2)"),
        ("(2)", 2, 2, "(b)"),
        ("(b)", 1, 1, None),
    ]
