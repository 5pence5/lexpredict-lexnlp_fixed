# SPDX-License-Identifier: MIT
"""Answer direct actor questions when the contract starts after the party list."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.extractors.obligations.plugin import NormValue
from lexnext.graph import FactPicker, facts_from_result

KINDS = {
    "obligation",
    "permission",
    "prohibition",
    "exemption",
    "deadline",
    "duration",
    "clause.numbered",
}
EXCERPT = """1. SERVICES
1.1 Orla shall send the files to Pike within seven days of the request.
1.2 Pike shall inspect the files within two days of receipt.
1.3 Pike may request corrections from Orla.
1.4 Orla must not disclose Pike's address.
1.5 Each party shall maintain records.
1.6 Pike's employees shall sign the register.
1.7 Orla shall notify Rowan before the end of each year.
1.8 Pike shall send the forms to Orla within three days after review.
1.9 Neither Orla nor Pike may transfer the records.
1.10 Orla shall send the price list to Rowan and Pike shall send the files to Orla.
1.11 The Delivery Agent shall dispatch packages by 15 October 2028.
1.12 The Delivery Agent may refuse damaged boxes.
1.13 The Delivery Agent need not inspect sealed packages.
1.14 The Goods must be delivered to the warehouse by Friday.
"""


@pytest.fixture(scope="module")
def picker() -> FactPicker:
    result = extract(EXCERPT, locale="en", kinds=KINDS)
    assert not facts_from_result(result).parties
    return FactPicker(result)


@pytest.mark.parametrize(
    ("question", "clauses"),
    [
        ("What must Orla do?", {"1.1", "1.7", "1.10"}),
        ("what must pike do?", {"1.2", "1.8", "1.10"}),
        ("What are Pike's obligations?", {"1.2", "1.8", "1.10"}),
        ("What may Pike do?", {"1.3"}),
        ("What must Orla never do?", {"1.4", "1.9"}),
        ("What must Pike not do?", {"1.9"}),
        ("What must the Delivery Agent do?", {"1.11"}),
        ("What could the Delivery Agent do?", {"1.12"}),
        ("What is the Delivery Agent not required to do?", {"1.13"}),
        ("What must the Delivery Agent do by 15 October 2028?", {"1.11"}),
        ("What must the Delivery Agent do before 15 October 2028?", set()),
        ("What must Pike do within three days?", {"1.2", "1.8"}),
        ("What must Orla do within three days?", set()),
        ("What must Orla send to Pike?", {"1.1"}),
        ("What must Orla send to Rowan?", {"1.10"}),
        ("What must Pike send to Rowan?", set()),
        ("What must Pike send to Orla?", {"1.8", "1.10"}),
        ("What must Rowan do?", set()),
        ("What must the Delivery do?", set()),
        ("What must Orla Services do?", set()),
    ],
)
def test_only_the_named_actors_own_actions(
    picker: FactPicker, question: str, clauses: set[str]
) -> None:
    picks = picker.choose(question, most=20)
    assert {p.clause for p in picks} == clauses
    assert all(EXCERPT[p.start : p.end] == p.text for p in picks)


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Pike's employees shall inspect the goods.", "What must Pike do?"),
        ("Pike Staff shall issue a receipt.", "What must Pike do?"),
        ("The Buyer Data must be deleted.", "What must the Buyer do?"),
        ("Pike may not be evicted by Orla.", "What must Pike not do?"),
        ("If Pike is late, Orla may claim a fee.", "What may Pike do?"),
        ("Orla shall sell Pike's goods.", "What must Pike do?"),
        ("Orla shall send the forms to Pike.", "What must Pike do?"),
        ("Pike and Rowan Ltd shall sign the order.", "What must Pike do?"),
        ("Neither Pike nor Rowan nor Atlas may enter.", "What must Pike not do?"),
    ],
)
def test_a_mention_in_a_duty_is_not_enough(text: str, question: str) -> None:
    result = extract(text, locale="en", kinds=KINDS)
    assert any(isinstance(f.value, NormValue) for f in result)
    assert FactPicker(result).choose(question) == ()


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Pike may not be evicted by Orla.", "What must Orla not do?"),
        ("Both Orla and Pike shall sign the order.", "What must Pike do?"),
        ("Each of Pike and Orla shall sign the order.", "What must Pike do?"),
        ("Orla and Pike shall each sign the order.", "What must Orla do?"),
        ("Either Pike or Orla may inspect the order.", "What may Pike do?"),
        ("The Delivery\nAgent shall dispatch boxes.", "What must the delivery agent do?"),
    ],
)
def test_a_literal_actor_can_follow_the_verb_or_share_a_duty(text: str, question: str) -> None:
    result = extract(text, locale="en", kinds=KINDS)
    assert [p.text for p in FactPicker(result).choose(question)] == [text]


def test_a_shared_start_of_two_declared_names_is_ambiguous() -> None:
    text = """SERVICE AGREEMENT

This Agreement is made between Pike Tools Ltd, a company incorporated in England
(the "Supplier"), and Pike Foods plc, a company incorporated in England (the "Buyer").

1. REPORTS
1.1 Pike shall send the forms.
1.2 The Buyer shall sign the forms."""
    picker = FactPicker(extract(text, locale="en"))
    assert picker.choose("What must Pike do?") == ()
    assert [p.clause for p in picker.choose("What must Pike Foods plc do?")] == ["1.2"]


def test_actor_field_and_quoted_words_must_agree() -> None:
    result = extract("Pike must inspect the files.", locale="en", kinds=KINDS)
    changed = tuple(
        replace(f, value=replace(f.value, actor="Orla")) if isinstance(f.value, NormValue) else f
        for f in result
    )
    picker = FactPicker(replace(result, extractions=changed))
    assert picker.choose("What must Pike do?") == ()
    assert picker.choose("What must Orla do?") == ()


def test_lexical_search_survives_without_duty_extraction() -> None:
    text = "1.1 Pike must inspect the files."
    picker = FactPicker(extract(text, locale="en", kinds={"clause.numbered"}))
    assert picker.choose("What must Pike do?")[0].text == text


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("The Notice must include an address.", "What must the Notice include?"),
        ("The Software may be used in production.", "What can the Software be used for?"),
        ("The Goods may be used only by trained workers.", "What may the Goods be used for?"),
    ],
)
def test_a_capitalised_topic_is_not_necessarily_a_person(text: str, question: str) -> None:
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    assert picker.choose(question)[0].text == text
