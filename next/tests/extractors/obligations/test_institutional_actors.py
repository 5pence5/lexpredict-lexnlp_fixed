# SPDX-License-Identifier: MIT
"""Keep a named representative distinct from the principal and from related products."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "statement",
    [
        "The River Service (acting on behalf of the Treasury) joins this deed.",
        "The River Service, acting on behalf of the Mayor, joins this deed.",
    ],
)
@pytest.mark.parametrize(
    ("use", "kind"),
    [
        ("will operate a helpline", "obligation"),
        ("may terminate this deed", "right"),
        ("is permitted to make changes", "right"),
        ("will be responsible for collecting applications", "obligation"),
        ("shall not operate a help desk", "prohibition"),
    ],
)
def test_the_full_office_name_identifies_the_direct_actor(
    statement: str, use: str, kind: str
) -> None:
    text = f"{statement} The River Service {use}."
    (rule,) = extract(text).norms
    assert rule.kind == kind
    assert rule.subject == rule.bearer
    assert rule.bearer is not None
    assert rule.bearer.start == text.rindex("The River Service")
    assert text[rule.bearer.start : rule.bearer.end] == "The River Service"


@pytest.mark.parametrize(
    "statement",
    [
        "The River Service is described in section 9.",
        "The River Service (not acting on behalf of the Mayor) is named.",
        "The River Service (acting on behalf of) is named.",
        "The City Service (acting on behalf of the Treasury) is named.",
        "The River Office (acting on behalf of the Treasury) is named.",
    ],
)
def test_case_and_a_shared_word_are_insufficient_evidence(statement: str) -> None:
    assert not extract(f"{statement} The River Service may terminate this deed.").norms


def test_a_service_agreement_is_not_the_named_agency() -> None:
    text = (
        "The River Service (acting on behalf of the Treasury) joins this deed. "
        "The River Service Agreement may terminate on expiry."
    )
    assert not extract(text).norms


@pytest.mark.parametrize("role", ["Presenter", "Packer", "Viewer"])
@pytest.mark.parametrize("promise", ["agrees", "undertakes"])
def test_a_written_promise_can_corroborate_a_lowercase_role(role: str, promise: str) -> None:
    text = (
        f"The {role} {promise} to deliver a report. "
        f"The {role.lower()} shall, on request, furnish records."
    )
    first, second = extract(text).norms
    assert first.bearer is not None
    assert first.bearer.text == f"The {role}"
    assert second.bearer is not None
    assert second.bearer.text == f"The {role.lower()}"
    assert [p.text for p in second.conditions] == ["on request"]


def test_a_signature_alone_is_not_an_undertaking() -> None:
    text = (
        "The Presenter's signature appears here. The presenter shall, on request, furnish records."
    )
    assert not extract(text).norms


@pytest.mark.parametrize(
    "actors",
    [
        "The Revenue Boards and the Unions",
        "The Authority and participating organisations",
        "The Authority and participating organizations",
    ],
)
def test_each_member_of_a_complete_group_stays_in_the_bearer(actors: str) -> None:
    (duty,) = extract(f"{actors} shall prepare financial statements.").norms
    assert duty.bearer is not None
    assert duty.bearer.text == actors
    assert duty.action.text == "prepare financial statements"


def test_a_title_after_a_citation_is_outside_the_group_name() -> None:
    actors = "the Council and participating organisations"
    text = (
        f"Annual duties of members\n\nUnder Article 9 (Joint Duties) {actors} shall keep records."
    )
    (rule,) = extract(text).norms
    assert rule.bearer is not None
    assert rule.bearer.text == actors
    assert rule.span.text == f"{actors} shall keep records"


@pytest.mark.parametrize("modal", ["will", "shall", "may"])
@pytest.mark.parametrize("lead", ["", "Report v.3 26 471.02\n\n7.2 "])
def test_the_discussion_does_not_prohibit_either_outcome(lead: str, modal: str) -> None:
    action = f"discuss which items {modal} or {modal} not be returned"
    (duty,) = extract(f"{lead}The Board and the Agent shall {action}.").norms
    assert duty.kind == "obligation"
    assert duty.bearer is not None
    assert duty.bearer.text == "The Board and the Agent"
    assert duty.action.text == action


def test_an_unresolved_alternative_neither_requires_nor_forbids_a_transfer() -> None:
    assert not extract("Orla will or will not transfer the assets.").norms


def test_a_separate_negative_promise_is_still_binding() -> None:
    first, ban = extract("Orla will deliver the goods and will not send the records.").norms
    assert first.kind == "obligation"
    assert ban.kind == "prohibition"
    assert first.bearer == ban.bearer
    assert ban.action.text == "send the records"
