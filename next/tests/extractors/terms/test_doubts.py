# SPDX-License-Identifier: MIT
"""Things that look like drafting faults and are none, in invented contracts."""

import pytest

from lexnext.extractors.terms import analyze
from lexnext.extractors.terms.doubts import Doubts
from lexnext.extractors.terms.uses import tokens
from tests.clock import check_growth

CLAUSES = """SERVICES AGREEMENT

This Agreement is made on 4 May 2026 between Alder Ltd ("Supplier") and Birch Ltd ("Buyer").

1. Services
1.1 The Supplier shall repair the pumps (the "Services") with care.
1.2 The Buyer shall:
(a) give access to its site; and
(b) name a contact person.

2. Payment
2.1 The Buyer shall pay the Supplier within 30 days of each invoice.
2.2 The Supplier may charge interest if the Services are paid late.

3. Ending
3.1 Either party may end this Agreement on 60 days' notice.
3.2 The Supplier shall hand back all papers of the Buyer.
"""


def _faults(more: str, kind: str) -> list[str]:
    return [f.subject for f in analyze(CLAUSES + more).findings if f.kind == kind]


@pytest.mark.parametrize(
    "words",
    [
        "The Supplier shall comply with section 23(a) of the Water Resources Act.",
        "The Supplier shall comply with 40 CFR section 61.145.",
        "Section 14.08 of the Master Lease Agreement is deleted.",
        "The Supplier follows Article 28 of the Data Protection Regulation.",
    ],
)
def test_the_number_belongs_to_another_paper(words: str) -> None:
    assert _faults(f"3.3 {words}\n", "broken_reference") == []


def test_the_clause_is_there_under_another_head() -> None:
    assert (
        _faults("3.3 Clause 9 applies.\n\n**Clause 9** - Notices\nSend them.\n", "broken_reference")
        == []
    )


def test_a_clause_that_is_missing_is_still_found() -> None:
    assert _faults("3.3 The Supplier shall comply with Section 9.4.\n", "broken_reference") == [
        "9.4"
    ]
    assert _faults("3.3 The Buyer shall comply with Section 2.7.\n", "broken_reference") == ["2.7"]


@pytest.mark.parametrize(
    "words",
    [
        "The fee is in Schedule 4.",
        "The Buyer shall give a guarantee in the form attached hereto as Exhibit 4.",
        "The fee is as shown in\nSchedule 4.",
        "The price list (see Attachment 4) applies.",
    ],
)
def test_an_attachment_that_is_missing_is_still_found(words: str) -> None:
    (label,) = _faults(f"3.3 {words}\n", "missing_attachment")
    assert label.endswith("4")


def test_an_attachment_of_a_law_is_not_missing() -> None:
    words = "3.3 The Buyer reports under Appendix 4 to the Public Grants Regulation.\n"
    assert _faults(words, "missing_attachment") == []


@pytest.mark.parametrize(
    "words",
    [
        "Harbour Ministry",  # a body
        "Working Party on Rural Lakes",
    ],
)
def test_a_name_is_no_undefined_term(words: str) -> None:
    more = "".join(
        f"3.{n} The Supplier shall write to the {words} each year.\n" for n in range(3, 7)
    )
    assert _faults(more, "undefined_term") == []


@pytest.mark.parametrize(
    "meaning",
    [
        "Service Credit: a sum that the Supplier owes for a late service.",
        "Service Credit\ta sum that the Supplier owes for a late service.",
        "A sum that is owed for a late service is called a Service Credit.",
    ],
)
def test_a_term_that_is_explained_in_another_form_is_defined(meaning: str) -> None:
    more = "".join(
        f"3.{n} The Supplier shall pay each Service Credit at once.\n" for n in range(3, 7)
    )
    assert _faults(more, "undefined_term") == ["Service Credit"]
    assert _faults(f"{more}\n{meaning}\n", "undefined_term") == []


def test_a_term_that_comes_back_in_another_number_or_case_is_used() -> None:
    meaning = '3.3 "Site Visit" means a visit that the Buyer asks for.\n'
    assert _faults(meaning, "unused_term") == ["Site Visit"]
    assert (
        _faults(f"{meaning}3.4 The Supplier makes two site visits each year.\n", "unused_term")
        == []
    )


def test_two_agreements_in_one_file_have_terms_of_their_own() -> None:
    first = '3.3 "Fee" means 100 dollars. The Buyer pays the Fee.\n'
    second = '"Fee" means 900 dollars. The Tenant pays the Fee.\n'
    assert _faults(f"{first}3.4 {second}", "duplicate_definition") == ["Fee"]
    opens = "\nThis Lease Agreement is made on 5 May 2026 between Alder Ltd and Cedar Ltd.\n\n"
    assert _faults(f"{first}{opens}1. {second}", "duplicate_definition") == []


@pytest.mark.parametrize(
    "unit",
    [
        "Aa Bb ", '"Aa" ', '"Aa" means ', "Aa: ", "(a) ", "1. ", "1.1\n", "Section 1 of the ",
        "\nExhibit A ", " (the Aa)", "called ", "THE LEASE\n", "This Lease is made\n", "§ ", "Act ",
        "of the Aa ", "\t", " ", "*  ", "''",
    ],
)  # fmt: skip
def test_time_grows_with_the_text(unit: str) -> None:
    def run(text: str) -> None:
        words = tokens(text)
        doubts = Doubts(text, words)
        doubts.is_named(["Aa"])
        doubts.is_headed("section", "1")
        doubts.has_item("a")
        doubts.is_a_name(["Aa"], [(t.start, t.end) for t in words])
        doubts.in_other_papers(0, len(text))
        for t in words:
            doubts.of_another(t.start, t.end)

    check_growth(run, lambda size: unit * (size // len(unit)), 20_000, repr(unit), first=60)
