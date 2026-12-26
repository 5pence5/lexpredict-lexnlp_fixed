# SPDX-License-Identifier: MIT
"""Keep list citations and shared terms, even for a single-word action."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import FactPicker

KINDS = {"obligation", "prohibition", "permission", "exemption", "clause.numbered"}
HEADER = "1. SERVICES\n1.1 The Buyer shall:"
AFTER = "1.2 The Seller must inspect the vehicles."
PARTIES = 'This Agreement is between Orla Ltd (the "Buyer") and Pike Ltd (the "Seller").\n\n'


@pytest.mark.parametrize(
    ("marks", "citation"),
    [
        (("(a)", "(b)", "(c)"), "1.1(b)"),
        (("a.", "b.", "c."), "1.1(b)"),
        (("a)", "b)", "c)"), "1.1(b)"),
        (("(1)", "(2)", "(3)"), "1.1(2)"),
        (("(i)", "(ii)", "(iii)"), "1.1(ii)"),
        (("1.1.1", "1.1.2", "1.1.3"), "1.1.2"),
        (("•", "•", "•"), "1.1"),
        (("-", "-", "-"), "1.1"),
    ],
)
def test_short_actions_share_a_lead_but_have_their_own_citations(
    marks: tuple[str, str, str], citation: str
) -> None:
    a, b, c = marks
    block = f"{HEADER}\n{a} sign;\n{b} pay;\n{c} report."
    text = f"{block}\n{AFTER}"
    result = extract(text, locale="en", kinds=KINDS)
    for facts in (result.extractions, result.extractions[::-1]):
        picker = FactPicker(replace(result, extractions=facts))
        (all_duties,) = picker.choose("What must the Buyer do?")
        assert all_duties.clause == "1.1"
        assert all_duties.text == block
        (payment,) = picker.choose("What must the Buyer pay?")
        assert payment.clause == citation
        assert payment.text == text[payment.start : payment.end] == f"{b} pay;"
        assert payment.says == "duty of The Buyer"
        assert picker.choose("What must the Buyer report?")[0].text == f"{c} report."
        assert picker.choose("What must the Seller do?")[0].text == AFTER
        assert not picker.choose("What must the Seller pay?")


def test_a_shared_trigger_is_not_a_shared_prohibition() -> None:
    text = f"{HEADER}\n(a) sign;\n(b) not pay;\n(c) report.\n{AFTER}"
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    sign, report = picker.choose("What must the Buyer do?")
    assert (sign.text, report.text) == ("(a) sign;", "(c) report.")
    (ban,) = picker.choose("What must the Buyer not do?")
    assert ban.text == "(b) not pay;"
    assert ban.clause == "1.1(b)"
    assert ban.says == "ban on The Buyer"
    assert not picker.choose("What must the Buyer pay?")


def test_an_item_can_belong_to_someone_else() -> None:
    text = f"{HEADER}\n(a) sign;\n(b) the Seller shall pay fees; and\n(c) report.\n{AFTER}"
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    assert [p.text for p in picker.choose("What must the Buyer do?")] == [
        "(a) sign;",
        "(c) report.",
    ]
    assert not picker.choose("What must the Buyer pay?")
    assert picker.choose("What must the Seller pay?")[0].clause == "1.1(b)"


def test_two_duties_in_one_item_keep_their_own_actor_and_deadline() -> None:
    text = (
        f"{HEADER}\n(a) sign forms;\n"
        "(b) inspect goods within two days and the Seller shall pay fees within ten days; and\n"
        "(c) report any loss."
    )
    picker = FactPicker(extract(text, locale="en", kinds=KINDS | {"deadline", "duration"}))
    (inspect,) = picker.choose("What must the Buyer do within two days?")
    (pay,) = picker.choose("What must the Seller pay within ten days?")
    assert inspect.clause == pay.clause == "1.1(b)"
    assert inspect.text == "(b) inspect goods within two days"
    assert "the Seller shall pay fees within ten days" in pay.text
    assert "inspect" not in pay.text
    assert not picker.choose("What must the Buyer pay?")
    assert not picker.choose("What must the Seller do within two days?")


def test_each_item_keeps_its_own_payee_amount_and_deadline() -> None:
    text = (
        PARTIES
        + HEADER
        + """
(a) pay the Seller $20 within 2 days;
(b) pay the Bank $80 within five days;
(c) check receipts within 10 days.
"""
        + AFTER
    )
    picker = FactPicker(extract(text, locale="en"))
    for question in (
        "What must the Buyer pay Pike?",
        "What must the Buyer do within two days?",
        "What must Orla pay Pike within two days?",
    ):
        (pick,) = picker.choose(question)
        assert pick.clause == "1.1(a)"
        assert pick.text == "(a) pay the Seller $20 within 2 days;"
        assert "$20" in pick.says
        assert "$80" not in pick.says
        assert "five days" not in pick.says
    assert not picker.choose("What must the Buyer pay Pike within one day?")
    assert not picker.choose("What must the Buyer check within two days?")


@pytest.mark.parametrize(
    ("lead", "join"),
    [
        ("If a claim arises, ", "and"),
        ("Unless excused, ", "and"),
        ("By 1 July 2026, ", "and"),
        ("", "or"),
    ],
)
def test_a_selected_item_keeps_a_shared_qualifier_or_choice(lead: str, join: str) -> None:
    block = f"1. SERVICES\n1.1 {lead}the Buyer must:\n(a) sign; {join}\n(b) pay."
    picker = FactPicker(extract(f"{block}\n{AFTER}", locale="en", kinds=KINDS))
    (answer,) = picker.choose("What must the Buyer pay?")
    assert answer.clause == "1.1(b)"
    assert answer.text == block


def test_a_shared_final_exception_does_not_extend_to_the_next_duty() -> None:
    block = "1. SERVICES\n1.1 The Buyer must not: (a) sign or (b) pay without consent."
    picker = FactPicker(extract(f"{block}\n{AFTER}", locale="en", kinds=KINDS))
    for question in ["What must the Buyer not do?", "What must the Buyer not sign?"]:
        (answer,) = picker.choose(question)
        assert answer.text == block


def test_two_actions_under_one_label_keep_one_citation() -> None:
    text = """1. SERVICES
1.1 The Buyer covenants:
(a) to inspect goods and to pay fees;
(b) to sign and to report.
1.2 The Seller shall inspect the goods."""
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    (payment,) = picker.choose("What must the Buyer pay?")
    assert payment.clause == "1.1(a)"
    assert payment.text == "(a) to inspect goods and to pay fees;"


def test_a_nested_list_of_objects_stays_in_the_outer_item() -> None:
    windows = "(a) inspect:\n(i) doors;\n(ii) windows;"
    text = f"{HEADER}\n{windows}\n(b) sign forms; and\n(c) report.\n{AFTER}"
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    (pick,) = picker.choose("What must the Buyer inspect?")
    assert pick.clause == "1.1(a)"
    assert pick.text == windows


def test_an_older_overlapping_extraction_keeps_the_later_citation() -> None:
    text = f"{HEADER}\n(a) inspect the goods;\n(b) sign the forms.\n{AFTER}"
    result = extract(text, locale="en", kinds=KINDS)
    older = tuple(
        replace(f, end=len(text) - 1, text=text[f.start : -1])
        if getattr(f.value, "label", None) == "(b)"
        else f
        for f in result
    )
    picker = FactPicker(replace(result, extractions=older))
    (pick,) = picker.choose("What must the Seller do?")
    assert pick.clause == "1.2"
    assert pick.text == AFTER


def test_a_long_list_still_respects_the_number_of_results() -> None:
    items = [f"• inspect the numbered parcel {i} and sign the receipt;" for i in range(24)]
    text = "\n".join([HEADER, *items, AFTER])
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    picks = picker.choose("What must the Buyer do?", most=3)
    assert [pick.text for pick in picks] == items[:3]
    assert all(text[pick.start : pick.end] == pick.text for pick in picks)
