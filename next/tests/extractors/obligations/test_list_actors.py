# SPDX-License-Identifier: MIT
"""Check scope when neighbouring paragraphs contain lists of responsibilities."""

import pytest

from lexnext.extractors.obligations import extract

FIRST = "The Buyer has the following duties:\n\n- Inspecting crates.\n\n- Weighing parcels.\n\n"
SECOND = ":\n\n- Checking invoices.\n\n- Signing receipts."


@pytest.mark.parametrize(
    ("force", "trigger"),
    [
        ("shall have", "shall"),
        ("will have", "will"),
        ("will also have", "will"),
        ("must have", "must"),
    ],
)
@pytest.mark.parametrize("labels", [("-", "-"), ("•", "•"), ("(a)", "(b)"), ("1.", "2.")])
def test_two_lists_have_different_actors_and_triggers(
    force: str, trigger: str, labels: tuple[str, str]
) -> None:
    a, b = labels
    text = (
        "2A. Specific Operating Responsibilities\n\n"
        "Orla Logistics Ltd has the following duties:\n\n"
        f"{a} Inspecting crates.\n\n{b} Weighing parcels.\n\n"
        "2B. Local Responsibilities\n\n"
        f"Regional operators {force} the following responsibilities:\n\n"
        f"{a} Checking invoices.\n\n{b} Signing receipts."
    )
    norms = extract(text).norms
    assert [(n.bearer and n.bearer.text, n.trigger.text, n.action.text) for n in norms] == [
        ("Orla Logistics Ltd", "has", "Inspecting crates"),
        ("Orla Logistics Ltd", "has", "Weighing parcels"),
        ("Regional operators", trigger, "Checking invoices"),
        ("Regional operators", trigger, "Signing receipts"),
    ]
    for duty in norms:
        assert duty.bearer
        assert duty.bearer.text == text[duty.bearer.start : duty.bearer.end]
        assert duty.span.start == duty.bearer.start
        assert duty.kind == "obligation"


@pytest.mark.parametrize(
    "header",
    [
        "The Seller may have the following duties",
        "The Seller does not have the following responsibilities",
        "The Seller might have the following tasks",
        "The Seller will not have the following obligations",
        "The Seller has delegated the following tasks",
        "The Seller has assigned the following duties",
        "The Seller has a written description of the following duties",
        "No party shall have the following responsibilities",
        "Neither the Seller nor the Agent will have the following responsibilities",
        "[redacted] will have the following duties",
        "Additional duties",
    ],
)
def test_an_unclear_or_negative_heading_ends_the_first_list(header: str) -> None:
    norms = extract(FIRST + header + SECOND).norms
    assert [(n.bearer and n.bearer.text, n.action.text) for n in norms] == [
        ("The Buyer", "Inspecting crates"),
        ("The Buyer", "Weighing parcels"),
    ]


@pytest.mark.parametrize(
    "header",
    [
        "The Seller shall have no obligations",
        "The Seller shall be excused from the following duties",
        "The Seller will be free of the following duties",
        "The Seller is not responsible for the following tasks",
        "The Seller will not be responsible for the following duties",
        "The Seller is not required to perform the following duties",
    ],
)
def test_a_release_is_not_a_ban_on_performing_the_list(header: str) -> None:
    _, _, release = extract(FIRST + header + SECOND).norms
    assert release.kind == "exemption"
    assert release.bearer
    assert release.bearer.text == "The Seller"


@pytest.mark.parametrize("labels", [("•", "•"), ("(a)", "(b)")])
def test_individual_exemptions_keep_their_kind(labels: tuple[str, str]) -> None:
    a, b = labels
    text = FIRST + "The Seller is not required to perform the following duties:"
    text += f"\n\n{a} Checking invoices.\n\n{b} Signing receipts."
    _, _, left, right = extract(text).norms
    assert left.kind == right.kind == "exemption"
    for duty in (left, right):
        assert duty.bearer
        assert duty.bearer.text == "The Seller"


def test_an_unlabelled_promise_can_follow_a_topic_without_naming_anyone() -> None:
    text = "Staff Training\n\nAgree to:\n\n- Carry out interviews.\n\n- File reports."
    first, second = extract(text).norms
    assert first.bearer is None
    assert second.bearer is None


@pytest.mark.parametrize(
    ("heading", "actor", "words"),
    [
        ("Reporting systems", "Regional agencies", "will support the programme"),
        ("Reporting systems", "Local suppliers", "will support the programme"),
        ("Local and national teams", "Orla Office", "has a discretionary power to inspect goods"),
        ("Operating responsibilities", "Pike Ltd", "shall report any loss"),
        ("REPORTING OBLIGATIONS", "PIKE LTD", "shall report any loss"),
        ("FORCE MAJEURE", "ORLA LTD", "shall inspect goods"),
    ],
)
def test_an_unnumbered_heading_is_not_part_of_the_name(
    heading: str, actor: str, words: str
) -> None:
    (duty,) = extract(f"{heading}\n\n{actor} {words}.").norms
    assert duty.bearer
    assert duty.bearer.text == actor
    assert duty.span.text == f"{actor} {words}"


@pytest.mark.parametrize(
    "actor",
    [
        "Pike and\n\nOrla",
        "Orla Finance\n\nLimited",
        "The\n\nSupplier",
        "Orla Holdings\n\nLLC",
        "ORLA TOOLS\n\nLTD",
    ],
)
def test_a_wrapped_name_keeps_both_lines(actor: str) -> None:
    (duty,) = extract(f"{actor} shall inspect the goods.").norms
    assert duty.bearer
    assert duty.bearer.text == actor


def test_the_next_paragraph_can_start_with_a_different_actor_after_a_list() -> None:
    action = "repair:\n\n• the roof\n\n• common areas (including gates)"
    text = f"The Seller shall {action}\n\nThe Buyer is not responsible for repairs."
    seller, buyer = extract(text).norms
    assert seller.action.text == action
    assert buyer.bearer
    assert buyer.bearer.text == "The Buyer"
    assert buyer.kind == "exemption"


def test_a_possession_requirement_without_a_list_is_still_a_duty() -> None:
    (duty,) = extract("The Seller must have valid insurance.").norms
    assert duty.action.text == "have valid insurance"


def test_the_list_lead_can_also_have_an_action() -> None:
    text = "The Seller must have insurance and perform the following duties" + SECOND
    insurance, first, second = extract(text).norms
    assert insurance.action.text.startswith("have insurance")
    assert [first.action.text, second.action.text] == ["Checking invoices", "Signing receipts"]


@pytest.mark.parametrize(
    "force",
    ["has to perform", "will be required to perform", "will be obliged to perform"],
)
def test_an_explicit_instruction_to_perform_the_list_still_applies(force: str) -> None:
    duties = extract(f"The Seller {force} the following duties" + SECOND).norms
    assert [n.verb.text for n in duties[-2:]] == ["Checking", "Signing"]
    for duty in duties[-2:]:
        assert duty.bearer
        assert duty.bearer.text == "The Seller"


@pytest.mark.parametrize(
    ("force", "verb", "kind"),
    [
        ("shall delegate", "delegate", "obligation"),
        ("may delegate", "delegate", "right"),
        ("will disclose", "disclose", "obligation"),
        ("must have a description of", "have", "obligation"),
    ],
)
def test_listing_duties_does_not_imply_performing_them(force: str, verb: str, kind: str) -> None:
    (duty,) = extract(f"The Seller {force} the following duties" + SECOND).norms
    assert duty.verb.text == verb
    assert duty.kind == kind


@pytest.mark.parametrize("force", ["must have", "will have", "has", "shall have"])
@pytest.mark.parametrize(
    ("opening", "field"),
    [
        ("If a parcel arrives", "conditions"),
        ("Unless the notice says otherwise", "exceptions"),
        ("By 1 July 2026", "timing"),
    ],
)
def test_a_shared_qualifier_stays_with_each_list_item(force: str, opening: str, field: str) -> None:
    text = f"{opening}, the Seller {force} the following two duties" + SECOND
    first, second = extract(text).norms
    for item in (first, second):
        assert [s.text for s in getattr(item, field)] == [opening]
        assert item.span.start == 0
        assert item.bearer
        assert item.bearer.text == "the Seller"


def test_qualifiers_do_not_cross_a_paragraph() -> None:
    text = "If a parcel arrives, the Buyer " + FIRST.removeprefix("The Buyer ")
    text += "The Seller will have the following duties" + SECOND
    first, second, third, fourth = extract(text).norms
    assert first.conditions == second.conditions
    assert first.conditions
    assert not third.conditions
    assert not fourth.conditions
