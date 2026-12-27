# SPDX-License-Identifier: MIT
"""Coordination with two clear objects and one explicit actor."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("trigger", ["shall", "will", "agrees to", "undertakes to", "commits to"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("comply with the regulations", "provide written confirmation"),
        ("keep a ledger", "cooperate with the Auditor"),
        ("submit documentary evidence", "revise the figures"),
        ("retain supporting documentation", "transmit a copy to the Dealer"),
        ("amend the schedule", "upload a new version"),
        ("download the file", "analyse the figures"),
        ("notify the Agency", "respond to all complaints"),
        ("report to the Inspector", "record the results"),
    ],
)
def test_separate_acts_of_the_same_person(trigger: str, first: str, second: str) -> None:
    text = f"The Supplier {trigger} {first} and {second}."
    one, two = extract(text).norms
    for duty, action in ((one, first), (two, second)):
        assert duty.kind == "obligation"
        assert duty.trigger.text == trigger
        assert duty.bearer is not None
        assert duty.bearer.text == "The Supplier"
        assert duty.verb.text == action.split(maxsplit=1)[0]
        assert duty.action.text == text[duty.action.start : duty.action.end] == action
        assert duty.span.start <= duty.trigger.start < duty.action.start < duty.span.end


@pytest.mark.parametrize("reference", ["section 4.2", "paragraph B.C."])
@pytest.mark.parametrize("extra", ["along with", "together with"])
def test_an_attachment_and_a_citation_title_are_part_of_their_own_action(
    reference: str, extra: str
) -> None:
    send = f"send the deed ({extra} its annexes) to the Tenant"
    follow = f"follow the procedure in {reference} (Transfers)"
    one, two = extract(f"The Agent shall also {send} and {follow}.").norms
    assert one.action.text == send
    assert [p.text for p in one.counterparties] == ["the Tenant"]
    assert two.action.text == follow
    assert not two.counterparties


def test_the_frequency_and_the_due_date_belong_to_different_actions() -> None:
    meeting, report = extract(
        "The Seller must meet with the Agent every quarter and submit a report within five days."
    ).norms
    assert meeting.action.text == "meet with the Agent"
    assert [p.text for p in meeting.timing] == ["every quarter"]
    assert [p.text for p in meeting.counterparties] == ["the Agent"]
    assert report.action.text == "submit a report"
    assert [p.text for p in report.timing] == ["within five days"]
    assert not report.counterparties


def test_the_second_act_can_have_a_local_condition() -> None:
    record, send = extract(
        "The Seller agrees to keep a register and, if asked, forward a copy to the Buyer."
    ).norms
    assert not record.conditions
    assert not record.counterparties
    assert send.trigger.text == "agrees to"
    assert [p.text for p in send.conditions] == ["if asked"]
    assert [p.text for p in send.counterparties] == ["the Buyer"]


def test_a_right_with_two_explicit_infinitives_grants_two_rights() -> None:
    first, second = extract(
        "The Agency has the right to inspect the log and to upload a scan."
    ).norms
    assert first.action.text == "inspect the log"
    assert second.action.text == "upload a scan"
    for right in (first, second):
        assert right.kind == "right"
        assert right.trigger.text == "has the right to"
        assert right.bearer is not None
        assert right.bearer.text == "The Agency"


@pytest.mark.parametrize(
    "clause",
    [
        "commits to inspect and repair the trucks",
        "commits to keep the invoices and support services",
        "agrees to permit the Dealer to maintain the branch and manage the lease",
        "agrees to send a file and download the confirmation unless the Dealer objects",
        "agrees to deliver a parcel (when ready) and issue a receipt",
        "agrees to send a file (At its discretion) and download the receipt",
        "shall use the app (including uploads) and submit a report",
        "shall either transmit the report or revise the schedule and sign the certificate",
        "shall provide an incentive to review the findings and upload a report",
        "has the right to install the program or to inspect the code and to select a licence",
        "has the right to allow the Dealer to inspect the premises and to copy the logs",
        "has the right to inspect the premises and to inform the Agent if a breach occurs",
        "has the right to inspect the premises and not to sign the log",
    ],
)
def test_shared_objects_choices_and_ambiguous_scope_stay_together(clause: str) -> None:
    (duty,) = extract(f"The Buyer {clause}.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == "The Buyer"
