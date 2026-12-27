# SPDX-License-Identifier: MIT
"""Keep the clause number of the action when search groups short provisions."""

from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import FactPicker

KINDS = {"obligation", "permission", "prohibition", "clause.numbered"}


def test_a_separate_article_heading_does_not_replace_the_section_number() -> None:
    text = """ARTICLE I - DELIVERY AND ACCEPTANCE

Section 1.1 The Buyer shall inspect the files promptly. The Seller shall deliver reports.

Section 1.2 The Buyer must keep copies for six years."""
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    for role, action in (("Buyer", "inspect"), ("Seller", "deliver")):
        picks = picker.choose(f"What must the {role} {action}?")
        assert [p.clause for p in picks] == ["1.1"]
        assert "Section 1.1" in picks[0].text
        assert "Section 1.2" not in picks[0].text


def test_a_later_sentence_still_belongs_to_its_lettered_subclause() -> None:
    text = """1. DELIVERY
1.1 Orla must deliver each parcel by courier.

2. Term
(a) The appointment lasts three years. Pike may end it by giving Orla forty days' notice.
(b) The appointment may be renewed."""
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    picks = picker.choose("What may Pike do?")
    assert [p.clause for p in picks] == ["2(a)"]
    assert "Pike may end it" in picks[0].text


@pytest.mark.parametrize("mark", [".", ";"])
def test_a_short_duty_does_not_supply_the_clause_of_its_neighbour(mark: str) -> None:
    text = f"""1. SERVICES
1.1 Orla shall dispatch files{mark}
1.2 Pike shall sign{mark}
1.3 Rowan must file forms{mark}
1.4 Atley shall approve{mark}
1.5 Mila shall report."""
    result = extract(text, locale="en", kinds=KINDS)
    for order in (result.extractions, result.extractions[::-1]):
        picker = FactPicker(replace(result, extractions=order))
        for i, actor in enumerate(("Pike", "Rowan", "Atley", "Mila"), start=2):
            picks = picker.choose(f"What must {actor} do?")
            assert [p.clause for p in picks] == [f"1.{i}"]
            pick = picks[0]
            assert pick.text == text[pick.start : pick.end] == text.splitlines()[i]
            assert pick.says == f"duty of {actor}"


def test_a_short_list_cannot_attach_to_the_next_actors_duty() -> None:
    text = """1. DUTIES
1.1 The Maker shall:
(a) inspect parts;
(b) sign forms;
(c) prepare a report.
1.2 Pike shall inspect parts."""
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    picks = picker.choose("What must Pike do?")
    assert [p.clause for p in picks] == ["1.2"]
    assert picks[0].text == "1.2 Pike shall inspect parts."
    assert picks[0].says == "duty of Pike"


def test_short_items_keep_individual_citations_when_returned_together() -> None:
    text = """1. Services
The Broker shall be responsible for:

a. Routine inspections of warehouse premises

b. Sorting deliveries at the station

c. Package Tracking

d. Label Printing

e. Item Returns

f. Payment Reconciliation

g. Dispatch of Goods

2. Records
The Clerk shall file reports."""
    picker = FactPicker(extract(text, locale="en", kinds=KINDS))
    for letter, topic in (("c", "tracking"), ("d", "printing"), ("e", "returns")):
        pick = picker.choose(f"What must the Broker do about {topic}?")[0]
        assert pick.clause == f"1({letter})"
        assert topic in pick.text.lower()
        assert "The Clerk" not in pick.text
