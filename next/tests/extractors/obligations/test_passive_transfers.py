# SPDX-License-Identifier: MIT
"""Keep the giver, the recipient and the method of delivery distinct."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "text",
    [
        "A rebate shall be given to Orla by Pike.",
        "A rebate shall be given by Pike to Orla.",
        "Orla shall be given a rebate by Pike.",
        "Written notice of renewal must be given to Orla by Pike.",
        "Orla must be given written notice by Pike.",
        "All notices required by this clause shall be given to Orla by Pike.",
        "Rebates must be given to Orla by Pike.",
        "A notification must be given by Pike to Orla.",
    ],
)
def test_the_agent_and_recipient_in_either_order(text: str) -> None:
    (give,) = extract(text).norms
    assert give.kind == "obligation"
    assert give.verb.text == "given"
    assert give.bearer
    assert give.bearer.text == "Pike"
    assert give.bearer.start == text.index("Pike")
    assert [s.text for s in give.counterparties] == ["Orla"]
    assert give.counterparties[0].start == text.index("Orla")
    assert text[give.span.start : give.span.end] == give.span.text


@pytest.mark.parametrize("time", ["Friday", "May 5, 2028", "the Closing Date", "next Tuesday"])
def test_a_deadline_after_the_recipient_is_not_an_actor(time: str) -> None:
    (give,) = extract(f"A rebate must be given to Orla by {time}.").norms
    assert give.bearer is None
    assert [s.text for s in give.counterparties] == ["Orla"]
    assert [s.text for s in give.timing] == [f"by {time}"]


@pytest.mark.parametrize(
    "method",
    ["bank transfer", "bank draft", "bank cheque", "hand", "courier", "registered mail", "email"],
)
def test_the_method_of_delivery_is_not_the_agent(method: str) -> None:
    (give,) = extract(f"A rebate must be given to Orla by {method}.").norms
    assert give.bearer is None
    assert [s.text for s in give.counterparties] == ["Orla"]


@pytest.mark.parametrize("name", ["June Holdings Ltd", "Bank Transfer Ltd", "the Rent Officer"])
def test_a_full_agent_name_is_neither_a_method_nor_a_second_recipient(name: str) -> None:
    text = f"Notice shall be given to Orla by {name} within two days."
    (give,) = extract(text).norms
    assert give.bearer
    assert give.bearer.text == name
    assert [s.text for s in give.counterparties] == ["Orla"]
    assert [s.text for s in give.timing] == ["within two days"]


def test_a_bare_month_is_ambiguous() -> None:
    (give,) = extract("A rebate must be given to Orla by June.").norms
    assert give.bearer is None


def test_the_person_who_approved_the_method_is_not_the_agent() -> None:
    (give,) = extract("Notice shall be given to Orla by the method approved by Pike.").norms
    assert give.bearer is None
    assert [s.text for s in give.counterparties] == ["Orla"]


def test_permission_keeps_its_kind_and_agent() -> None:
    (give,) = extract("Any notice given hereunder may be given by the Broker to the Buyer.").norms
    assert give.kind == "right"
    assert give.bearer
    assert give.bearer.text == "the Broker"
    assert [s.text for s in give.counterparties] == ["the Buyer"]


@pytest.mark.parametrize(
    "text",
    [
        "All notices shall be deemed given on delivery.",
        "A notice shall be given full effect by the Court.",
        "The notice period shall be given effect on receipt.",
        "Priority shall be given to Orla by Pike.",
        "Effect shall be given to this notice by the Agent.",
        "Consideration of the notice shall be given to the offer.",
        "Any notice need be given by Pike.",
        "No consideration need be given to the schedule.",
    ],
)
def test_effects_and_unsupported_need_are_not_transfers(text: str) -> None:
    assert not extract(text).norms


@pytest.mark.parametrize(
    "intro", ["In such event", "In this event,", "In such case", "In such cases,"]
)
def test_a_waiver_retains_the_event_and_the_named_giver(intro: str) -> None:
    text = f"{intro} no prior written notice need be given by Pike to Orla."
    (waiver,) = extract(text).norms
    assert waiver.kind == "exemption"
    assert waiver.subject
    assert waiver.subject.text == "no prior written notice"
    assert waiver.bearer
    assert waiver.bearer.text == "Pike"
    assert [s.text for s in waiver.counterparties] == ["Orla"]
    assert [s.text for s in waiver.conditions] == [intro.rstrip(",")]


def test_a_joined_waiver_does_not_inherit_a_previous_actor() -> None:
    text = "The Agent must file the form, and in such event no notice need be given."
    file, waiver = extract(text).norms
    assert file.bearer
    assert file.bearer.text == "The Agent"
    assert waiver.kind == "exemption"
    assert waiver.bearer is None
    assert [s.text for s in waiver.conditions] == ["in such event"]


@pytest.mark.parametrize("condition", ["If", "When", "If the charge is zero and"])
def test_a_conditional_reference_to_a_waiver_does_not_assert_one(condition: str) -> None:
    text = f"{condition} no notice need be given, Pike shall close the file."
    (close,) = extract(text).norms
    assert close.kind == "obligation"
    assert close.verb.text == "close"
    assert [s.text for s in close.conditions] == [f"{condition} no notice need be given"]
