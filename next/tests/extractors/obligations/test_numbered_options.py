# SPDX-License-Identifier: MIT
"""Consecutive subclauses, their shared lead, and the local scope of a qualifier."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.tokens import tokenize


@pytest.mark.parametrize(
    "labels",
    [
        ("4.a.1", "4.a.2", "4.a.3"),
        ("12.B.1.", "12.B.2.", "12.B.3."),
        ("A.1", "A.2", "A.3"),
        ("3.1", "3.2", "3.3"),
        ("(a)", "(b)", "(c)"),
        ("•", "•", "•"),
    ],
)
@pytest.mark.parametrize("space", [" ", "\n\n", "\r\n"])
def test_options_belong_to_the_second_party(labels: tuple[str, ...], space: str) -> None:
    a, b, c = labels
    text = (
        "The Seller shall notify the Buyer and the Buyer may:"
        f"{space}{a} require repairs;{space}{b} If the goods are faulty, demand a refund;"
        f"{space}{c} keep the goods."
    )
    notice, repairs, refund, keep = extract(text).norms
    assert notice.kind == "obligation"
    assert notice.bearer.text == "The Seller"
    assert notice.action.text == "notify the Buyer"
    choices = (repairs, refund, keep)
    assert tuple(n.label for n in choices) == labels
    assert [n.action.text for n in choices] == [
        "require repairs",
        "demand a refund",
        "keep the goods",
    ]
    for n in choices:
        assert (n.kind, n.bearer.text, n.trigger.text) == ("right", "the Buyer", "may")
        for span in (n.verb, n.bearer, n.action, n.trigger, *n.conditions):
            assert text[span.start : span.end] == span.text
    assert [p.text for p in refund.conditions] == ["If the goods are faulty"]
    assert not any(n.conditions for n in (notice, repairs, keep))


def test_no_in_a_condition_does_not_reverse_the_action() -> None:
    text = (
        "The Seller shall:\n  5.1 sign the statement;\n"
        "  5.2 where no payments remain, issue a refund within seven days;\n"
        "  5.3 archive the statement."
    )
    first, refund, last = extract(text).norms
    assert (refund.kind, refund.verb.text, refund.action.text) == (
        "obligation",
        "issue",
        "issue a refund",
    )
    assert [p.text for p in refund.conditions] == ["where no payments remain"]
    assert [p.text for p in refund.timing] == ["within seven days"]
    for other in (first, last):
        assert not other.timing
        assert not other.conditions


def test_a_later_unfamiliar_verb_still_ends_the_previous_action() -> None:
    text = "The Seller shall: 4.1 sign the form; 4.2 return the file; 4.3 reorganise its stores."
    assert [n.action.text for n in extract(text).norms] == [
        "sign the form",
        "return the file",
        "reorganise its stores",
    ]


def test_a_condition_with_its_own_actor_does_not_duplicate_the_instruction() -> None:
    text = (
        "The Seller shall: (a) sign the form; (b) if late, the Agent shall refund the Buyer; "
        "(c) keep receipts."
    )
    norms = extract(text).norms
    assert len(norms) == 3
    assert {(n.action.text, n.bearer.text) for n in norms} == {
        ("sign the form", "The Seller"),
        ("keep receipts", "The Seller"),
        ("refund the Buyer", "the Agent"),
    }
    assert [(n.action.text, c.text) for n in norms for c in n.conditions] == [
        ("refund the Buyer", "if late")
    ]


def test_a_negated_item_and_a_local_exception_keep_their_scope() -> None:
    text = (
        "The Tenant shall: (a) keep the garage locked; "
        "(b) if the Owner objects, do not use the garden; "
        "(c) unless the Owner agrees, remove the signs."
    )
    first, ban, last = extract(text).norms
    assert first.kind == last.kind == "obligation"
    assert ban.kind == "prohibition"
    assert ban.action.text == "use the garden"
    assert [p.text for p in ban.conditions] == ["if the Owner objects"]
    assert [p.text for p in last.exceptions] == ["unless the Owner agrees"]
    assert not first.conditions
    assert not first.exceptions
    assert not ban.exceptions
    assert not last.conditions


@pytest.mark.parametrize(
    "text",
    [
        "Amounts: 1.1 million dollars; 1.2 million dollars.",
        "Rates:\n1.1 percent per year;\n1.2 percent per year.",
        "The Buyer shall refer to 1.a.1 deliver the parcel; 1.a.2 sign a receipt.",
        "See clauses: 2.a.1 return it; 2.b.2 deliver it.",
        "See clauses: 2.a.1 sign the form; 2.a.3 return the form.",
        "See clause: 2.a.1 sign the form.",
        "The Seller shall pay: 1.1 dollars per unit; 1.2 dollars per mile.",
    ],
)
def test_a_quantity_or_reference_is_not_a_list_of_actions(text: str) -> None:
    assert not any(t.label for t in tokenize(text, rules=True))


def test_the_models_token_boundaries_do_not_change() -> None:
    text = "The Buyer may: A.1 require repairs; A.2 demand a refund."
    assert not any(t.label for t in tokenize(text))
    assert [t.text for t in tokenize(text, rules=True) if t.label] == ["A.1", "A.2"]
