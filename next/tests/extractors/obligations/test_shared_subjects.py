# SPDX-License-Identifier: MIT
"""An action can be shared even when another actor appeared in the same sentence."""

import pytest

from lexnext import extract as read
from lexnext.extractors.obligations import extract
from lexnext.graph import Query, build_graph, facts_from_result, find


@pytest.mark.parametrize(
    "before",
    [
        "Orla shall inspect the goods; ",
        "Orla shall inspect the goods; and ",
        "Orla must:\n(a) inspect the goods; and\n(b) file records.\n\n(2) ",
    ],
)
@pytest.mark.parametrize(
    "actors",
    [
        "the Seller and the Buyer",
        "Pike and the Seller",
        "Pike Ltd and Moss Inc",
        "The Buyer, the Seller and the Agent",
    ],
)
def test_a_fresh_clause_preserves_the_whole_subject(before: str, actors: str) -> None:
    text = f"{before}{actors} shall exchange receipts."
    *earlier, joint = extract(text).norms
    assert earlier
    assert all(n.bearer and n.bearer.text == "Orla" for n in earlier)
    assert joint.bearer
    assert joint.subject == joint.bearer
    assert joint.bearer.text == text[joint.bearer.start : joint.bearer.end] == actors
    assert joint.action.text == "exchange receipts"


@pytest.mark.parametrize(
    ("force", "kind"),
    [("must not", "prohibition"), ("need not", "exemption"), ("may", "right")],
)
def test_the_force_of_a_shared_clause_is_independent(force: str, kind: str) -> None:
    text = f"Orla shall inspect parts; the Seller and the Buyer {force} copy the records."
    first, shared = extract(text).norms
    assert first.kind == "obligation"
    assert shared.kind == kind
    assert shared.bearer
    assert shared.bearer.text == "the Seller and the Buyer"


@pytest.mark.parametrize(
    "later",
    [
        "the Seller shall notify Pike and the Buyer shall sign",
        "the Seller has notified Pike and the Buyer shall sign",
        "on notice to the Seller and Pike, the Buyer shall sign",
        "if the Seller and Pike agree, the Buyer shall sign",
        "the Seller pays and the Buyer shall sign",
    ],
)
def test_a_payee_or_a_person_in_a_condition_is_not_a_joint_actor(later: str) -> None:
    last = extract(f"Orla shall inspect; {later}.").norms[-1]
    assert last.bearer
    assert last.bearer.text == "the Buyer"
    assert last.action.text == "sign"


@pytest.mark.parametrize("actors", ["Pike and Orla", "the Seller and the Buyer"])
@pytest.mark.parametrize(
    "words",
    [
        "inspect goods which {} may supply",
        "return goods for which {} must sign",
        "decide whether {} must pay",
        "verify whether or not {} may inspect",
    ],
)
def test_an_embedded_subject_does_not_grant_the_last_member_a_right(
    words: str, actors: str
) -> None:
    action = words.format(actors)
    (main,) = extract(f"The Agent must {action}.").norms
    assert main.action.text == action
    assert not main.counterparties
    inspect, _ = extract(f"The Agent must:\n(a) {action}; and\n(b) report defects.").norms
    assert inspect.action.text == action
    assert not inspect.counterparties


def test_a_notice_recipient_can_precede_an_embedded_pair() -> None:
    action = "notify the Seller whether Pike and Orla may inspect"
    (main,) = extract(f"The Agent must {action}.").norms
    assert main.action.text == action
    assert [p.text for p in main.counterparties] == ["the Seller"]


@pytest.mark.parametrize("cue", ["if", "unless", "only when", "until"])
def test_both_people_are_part_of_a_condition(cue: str) -> None:
    qualifier = f"{cue} Pike and Orla can agree"
    (main,) = extract(f"The Buyer shall pay {qualifier}.").norms
    assert main.action.text == "pay"
    assert [p.text for p in main.conditions + main.exceptions + main.timing] == [qualifier]


@pytest.mark.parametrize(
    "first",
    [
        "pay the Agent",
        "serve as the Agent",
        "inspect goods if the Agent pays",
        "inspect goods which the Agent supplied",
        "collect parcels where the Agent works",
    ],
)
def test_a_complete_clause_before_the_join_preserves_the_second_duty(first: str) -> None:
    _, sign = extract(f"The Buyer shall {first} and the Seller must sign.").norms
    assert sign.bearer
    assert sign.bearer.text == "the Seller"
    assert sign.action.text == "sign"


@pytest.mark.parametrize("selection", ["election", "appointment"])
def test_the_office_sought_is_distinct_from_a_notice_recipient(selection: str) -> None:
    text = (
        f"The Board and the Committee must nominate a candidate for {selection} to the Board. "
        f"The Seller shall send notice of {selection} to the Board."
    )
    nomination, notice = extract(text).norms
    assert not nomination.counterparties
    assert [p.text for p in notice.counterparties] == ["the Board"]


def test_the_joint_duty_can_be_found_under_either_party() -> None:
    text = (
        'This Agreement is between Atlas Ltd (the "Buyer") and Pike Inc (the "Seller").\n\n'
        "The Buyer shall pay the price; the Buyer and the Seller shall exchange receipts.\n"
        "The Buyer shall notify the Seller and the Buyer must give notice."
    )
    result = read(text, locale="en", kinds={"party", "mention.party", "obligation"})
    graph = build_graph(facts_from_result(result))
    answers = {p.label: find(graph, Query(party=p.id)).matches for p in graph.nodes("party")}
    (joint,) = answers["Pike Inc"]
    assert joint.quote.text == "the Buyer and the Seller shall exchange receipts"
    assert joint.who == ("Atlas Ltd", "Pike Inc")
    assert joint.duty in {m.duty for m in answers["Atlas Ltd"]}
