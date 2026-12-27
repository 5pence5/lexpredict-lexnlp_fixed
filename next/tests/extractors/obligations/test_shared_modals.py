# SPDX-License-Identifier: MIT
"""Separate conduct required by one modal without turning noun lists into new duties."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("modal", ["shall", "must", "will", "may"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("sign the form", "return it"),
        ("notify the Buyer", "issue a refund"),
        ("deliver the crates", "pay $500"),
        ("keep the invoices", "submit all records"),
    ],
)
def test_one_modal_two_verbs_with_their_own_objects(modal, first, second):
    text = f"The Seller {modal} {first} and {second}."
    rules = extract(text).norms
    assert [n.action.text for n in rules] == [first, second]
    for n in rules:
        assert n.kind == ("right" if modal == "may" else "obligation")
        assert n.bearer.text == "The Seller"
        assert n.trigger.text == modal
        assert n.verb.text == n.action.text.split()[0]
        for s in (n.span, n.trigger, n.action, n.verb, n.bearer):
            assert text[s.start : s.end] == s.text
            assert n.span.start <= s.start < s.end <= n.span.end


def test_keep_separate_recipients_and_clocks_under_one_condition():
    text = (
        "If requested, the Supplier shall notify the Buyer within 5 days "
        "and reimburse the Agent within 30 days."
    )
    first, second = extract(text).norms
    assert [n.action.text for n in (first, second)] == ["notify the Buyer", "reimburse the Agent"]
    for norm, who, when in [
        (first, "the Buyer", "within 5 days"),
        (second, "the Agent", "within 30 days"),
    ]:
        assert [p.text for p in norm.counterparties] == [who]
        assert [p.text for p in norm.conditions] == ["If requested"]
        assert [p.text for p in norm.timing] == [when]


@pytest.mark.parametrize("negative", ["not", "never"])
def test_an_express_local_negative_binds_only_the_second_act(negative):
    text = f"The Seller must inspect the files and {negative} disclose the results."
    duty, ban = extract(text).norms
    assert (duty.kind, duty.trigger.text, duty.action.text) == (
        "obligation",
        "must",
        "inspect the files",
    )
    assert (ban.kind, ban.trigger.text, ban.action.text) == (
        "prohibition",
        negative,
        "disclose the results",
    )
    assert ban.bearer == duty.bearer
    assert ban.span.text == text.rstrip(".")


@pytest.mark.parametrize("comma", ["", ","])
def test_an_enumeration_has_a_final_and(comma):
    text = f"The Supplier shall inspect the goods, record the defects{comma} and notify the Buyer."
    assert [n.action.text for n in extract(text).norms] == [
        "inspect the goods",
        "record the defects",
        "notify the Buyer",
    ]


@pytest.mark.parametrize(
    "clause",
    [
        "shall inspect and repair the equipment",
        "must pay fees and support costs",
        "shall keep copies and record books",
        "will provide maintenance and repair services",
        "shall ensure the painters clean the site and remove the debris",
        "shall allow the Buyer to inspect the goods and copy the files",
        "shall use reasonable efforts to supply the goods and obtain a receipt",
        "shall grant access if visitors show a pass and sign the register",
        "shall grant access to those who hold a pass and sign the register",
        "must notify the Buyer when the carriers arrive and deliver the crates",
        "shall deliver the crates or refund the price",
        "must either refund the price or replace the goods and repair the damage",
        "shall ship the goods, return them or pay the fee",
        "shall not sell the goods and disclose the results",
        "shall issue instructions for drivers to take the boxes and return the keys",
        "shall pay the Fee and not more than $100 in costs",
        "shall record the date and time of dispatch",
        "shall keep a log of delivery and return dates",
    ],
)
def test_shared_object_choices_conditions_and_delegation_stay_together(clause):
    (rule,) = extract(f"The Supplier {clause}.").norms
    assert rule.span.text == f"The Supplier {clause}"


@pytest.mark.parametrize(
    ("join", "timing", "condition", "exception"),
    [
        ("and promptly", ["promptly"], [], []),
        ("and within 5 days", ["within 5 days"], [], []),
        ("and, within 5 business days,", ["within 5 business days"], [], []),
        ("and, if requested,", [], ["if requested"], []),
        ("and, unless the Buyer objects,", [], [], ["unless the Buyer objects"]),
    ],
)
def test_a_local_qualifier_does_not_move_to_the_earlier_act(join, timing, condition, exception):
    first, second = extract(f"The Seller must inspect the goods {join} issue a report.").norms
    assert first.action.text == "inspect the goods"
    assert not first.timing
    assert not first.conditions
    assert not first.exceptions
    assert second.action.text == "issue a report"
    assert [s.text for s in second.timing] == timing
    assert [s.text for s in second.conditions] == condition
    assert [s.text for s in second.exceptions] == exception


def test_independent_recipients_can_be_named_directly():
    first, second = extract("Orla shall pay Pike $200 and notify Moss.").norms
    assert [p.text for p in first.counterparties] == ["Pike"]
    assert [p.text for p in second.counterparties] == ["Moss"]


def test_nested_actor_after_an_unknown_verb_is_not_the_promisor():
    (rule,) = extract(
        "The Seller must give the Buyer permission to photocopy the records and sign a receipt."
    ).norms
    assert rule.bearer.text == "The Seller"


def test_protect_a_shared_exception():
    (rule,) = extract(
        "The Seller may inspect the premises and take a copy unless the Buyer objects."
    ).norms
    assert [p.text for p in rule.exceptions] == ["unless the Buyer objects"]


def test_a_deadline_starting_with_not_is_not_a_ban():
    delivery, payment = extract(
        "The Seller shall deliver the Goods and not later than 31 May pay the Buyer."
    ).norms
    assert [delivery.kind, payment.kind] == ["obligation", "obligation"]
    assert not delivery.timing
    assert [s.text for s in payment.timing] == ["not later than 31 May"]
    assert payment.trigger.text == "shall"


def test_local_negative_keeps_its_condition_out_of_the_trigger():
    rent, ban = extract("The Buyer shall pay the rent and, if asked, not return the files.").norms
    assert (rent.kind, rent.action.text, rent.conditions) == ("obligation", "pay the rent", ())
    assert (ban.kind, ban.action.text, ban.trigger.text) == (
        "prohibition",
        "return the files",
        "not",
    )
    assert [s.text for s in ban.conditions] == ["if asked"]
