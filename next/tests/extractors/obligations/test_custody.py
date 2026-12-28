# SPDX-License-Identifier: MIT
"""An express custodian, retention period or deletion condition can define a duty."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("modal", ["shall", "will", "must"])
@pytest.mark.parametrize("keeper", ["Orla", "the Agent", "Cedar Services AG"])
@pytest.mark.parametrize("subject", ["The files", "The Buyer's records", "Personal data"])
def test_the_named_record_keeper_has_the_duty(subject: str, modal: str, keeper: str) -> None:
    text = f"{subject} {modal} be held by {keeper} for two years."
    (duty,) = extract(text).norms
    assert duty.kind == "obligation"
    assert duty.subject is not None
    assert duty.subject.text == subject
    assert duty.bearer is not None
    assert duty.bearer.text == text[duty.bearer.start : duty.bearer.end] == keeper
    assert duty.action.text == f"be held by {keeper}"
    assert [p.text for p in duty.timing] == ["for two years"]


@pytest.mark.parametrize(
    ("what", "where"),
    [
        ("The proceeds", "in trust"),
        ("All insurance proceeds", "in an insured account"),
        ("The deposit", "in escrow"),
        ("The balance", "in a separate bank account"),
    ],
)
def test_a_custodian_can_hold_a_deposit(what: str, where: str) -> None:
    (duty,) = extract(f"{what} must be held by the Trustee {where}.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == "the Trustee"
    assert duty.action.text == f"be held by the Trustee {where}"


def test_a_heading_and_the_people_described_in_the_data_do_not_name_the_keeper() -> None:
    subject = "Contact information for warehouse managers and shift supervisors"
    (duty,) = extract(f"3. Staff\n\n{subject} will be held and used by the Inspector.").norms
    assert duty.subject is not None
    assert duty.subject.text == subject
    assert duty.bearer is not None
    assert duty.bearer.text == "the Inspector"


@pytest.mark.parametrize("reference", ["at which point", "at which time"])
@pytest.mark.parametrize("next_act", ["retention will be reviewed", "the files will be deleted"])
def test_a_following_review_or_deletion_has_its_own_time(reference: str, next_act: str) -> None:
    interval = "for three years after the date the goods are delivered"
    text = f"The records will be held by the Seller {interval}, {reference} {next_act}."
    storage, later = extract(text).norms
    assert storage.action.text == "be held by the Seller"
    assert [p.text for p in storage.timing] == [interval]
    assert later.bearer is None
    assert later.action.text == next_act.split("will ")[1]
    assert [p.text for p in later.timing] == [reference]


def test_the_following_party_gets_the_time_reference() -> None:
    initial, following = extract(
        "Files must be retained for three months, at which time the Owner shall collect them."
    ).norms
    assert [p.text for p in initial.timing] == ["for three months"]
    assert [p.text for p in following.timing] == ["at which time"]
    assert following.bearer is not None
    assert following.bearer.text == "the Owner"


@pytest.mark.parametrize(
    ("opening", "subject"),
    [
        ("If the records are no longer needed", "they"),
        ("When a file is obsolete", "it"),
        ("If the Buyer leaves", "the contact information"),
    ],
)
def test_deletion_does_not_make_the_records_an_actor(opening: str, subject: str) -> None:
    (duty,) = extract(f"{opening}, {subject} will be deleted.").norms
    assert duty.bearer is None
    assert duty.bearer_resolved is None
    assert duty.action.text == "be deleted"
    assert [p.text for p in duty.conditions] == [opening]


@pytest.mark.parametrize(
    "clause",
    [
        "The shares shall be held by the Owner.",
        "The meeting must be held by the Director.",
        "The agreement shall be held by the court to be unenforceable.",
        "All rights in the data will be held by the Seller.",
        "The data shall be held by the Panel to be invalid.",
        "The Buyer acknowledges that the data will be held by the Agent.",
        "The Dealer notes that the records will be deleted after two months.",
        "The data will be deleted.",
        "If a clause is invalid, it shall be deleted.",
        "Clause 5 shall be deleted in its entirety.",
        "The definition of records shall be deleted.",
        "Personal data shall be deleted and replaced with Customer Content.",
        "The files shall be deleted from section 5.",
    ],
)
def test_no_implicit_custody_in_ownership_findings_or_amendments(clause: str) -> None:
    assert not extract(clause).norms
