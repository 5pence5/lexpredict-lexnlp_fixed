# SPDX-License-Identifier: MIT
"""Layouts and wordings that once led to a wrong clause or a wrong link. All text is invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.terms import analyze

BODY = "1. Alpha. Text.\n2. Beta. Text.\n3. Gamma. Text.\n"


def targets(text: str) -> list[tuple[str, str, list[str]]]:
    """Each reference with its status and the first words of what it points at."""
    a = analyze(text)
    clauses = {c.id: c for c in a.clauses}
    return [
        (r.label, r.status, [text[clauses[t].start : clauses[t].end][:8] for t in r.targets])
        for r in a.references
    ]


def full(text: str) -> list[str]:
    return [c.full for c in analyze(text).clauses]


def test_this_agreement_means_the_body_not_the_schedule() -> None:
    text = (
        f"{BODY}SCHEDULE 1\n1. Pay. Subject to Section 2 of this Agreement and Section 2 hereof.\n"
        "2. Quit. Text. See Section 2 of this Schedule."
    )
    assert targets(text) == [
        ("2", "resolved", ["2. Beta."]),
        ("2", "resolved", ["2. Beta."]),
        ("2", "resolved", ["2. Quit."]),
        ("", "resolved", ["SCHEDULE"]),
    ]


def test_an_exhibit_that_is_an_agreement_means_itself() -> None:
    text = f"{BODY}EXHIBIT A\nFORM OF LEASE\n1. Pay. As in Section 2 of this Lease.\n2. Quit. Text."
    assert targets(text) == [("2", "resolved", ["2. Quit."])]


@pytest.mark.parametrize(
    "ending",
    [
        "of the Agreement. Buyer shall pay.",
        "of the Agreement.\n6. Law. English.",
        "to the Note Holders.",
        "in any Plan Year.",
        "in the Policy Period.",
        "in the Contract Year.",
        "to each Warrant holder.",
        "of this Agreement and Section 4 of the Code.",
    ],
)
def test_words_after_a_reference_that_do_not_name_another_document(ending: str) -> None:
    assert targets(f"{BODY}4. Delta. Paid under Section 3 {ending}")[0] == (
        "3",
        "resolved",
        ["3. Gamma"],
    )


def test_the_title_of_the_contract_is_not_another_document() -> None:
    text = (
        f'This Loan Agreement (the "Agreement") is made today.\n{BODY}'
        "4. Delta. See Section 2 of the Loan Agreement, please."
    )
    assert targets(text) == [("2", "resolved", ["2. Beta."])]


@pytest.mark.parametrize(
    "citation",
    [
        "Article 2 GDPR",
        "section 3 LPA 1925",
        "Section 2, Companies Act 2006",
        "Section 3 of the DGCL",
        "Section 3 of the original agreement",
        "Section 3 of an agreement between Ann and Bob",
        "Section 3 of the agreement dated 5 May 2019 between Ann and Bob",
        "Section 3 of its bylaws",
        "Section 3, as amended, of the Lease",
        "Section 3 of the Main Services Agreement",
    ],
)
def test_other_documents(citation: str) -> None:
    assert {status for _, status, _ in targets(f"{BODY}4. Delta. As {citation} says.")} == {
        "external"
    }


def test_the_name_of_another_document_stops_at_the_sentence() -> None:
    a = analyze(f"{BODY}4. Delta. See Section 3 of the Main Services Agreement. This is it.")
    assert a.references[0].instrument == "Main Services Agreement"


@pytest.mark.parametrize(
    ("words", "labels"),
    [
        ("Sections 2 and 3 apply.", ["2", "3"]),
        ("Clauses 2 and 3 respectively.", ["2", "3"]),
        ("Section 2 only applies now.", ["2"]),
        ("Section 2 other than the last sentence.", ["2"]),
    ],
)
def test_words_that_follow_a_list(words: str, labels: list[str]) -> None:
    assert [r.label for r in analyze(f"{BODY}4. Delta. {words}").references] == labels


def test_contents_page_before_a_schedule_that_starts_at_one() -> None:
    text = (
        "CONTENTS\n1. Definitions 1\n2. Supply 2\n3. Payment 3\n4. Liability 4\n"
        "Schedule 1 Services 5\n\n1. Definitions\n1.1 Terms.\n1.2 See clause 1.\n2. Supply\n"
        "2.1 Supply.\n3. Payment\n3.1 Pay.\n4. Liability\n4.1 Limit.\nSCHEDULE 1\n"
        "Services\n1. Scope."
    )
    assert full(text) == [
        *("1", "1.1", "1.2", "2", "2.1", "3", "3.1", "4", "4.1"),
        *("Schedule 1", "1"),
    ]


def test_sections_right_under_their_article() -> None:
    text = (
        "ARTICLE I\nDEFINITIONS\nSection 1.01 Terms. Defined.\nSection 1.02 Words. Read.\n"
        "ARTICLE II\nLOANS\nSection 2.01 Commitment. (a) Each Lender lends. (b) It may stop."
    )
    assert full(text) == [
        *("Article I", "1.01", "1.02", "Article II", "2.01", "2.01(a)", "2.01(b)"),
    ]
    assert analyze(text).references == ()


def test_numbering_that_restarts_in_each_article() -> None:
    text = (
        "ARTICLE I\n\n1. Alpha. One.\n2. Beta. Two.\n\nARTICLE II\n\n1. Gamma. Three.\n"
        "2. Delta. See Section 1 of Article II and Section 1."
    )
    assert full(text) == ["Article I", "1", "2", "Article II", "1", "2"]
    assert [t for label, _, t in targets(text) if label == "1"] == [["1. Gamma"], ["1. Gamma"]]


def test_the_only_schedule_has_no_number() -> None:
    text = f"{BODY}4. Delta. See paragraph 2 of the Schedule.\nSCHEDULE\n1. Pay.\n2. Quit. Text."
    assert targets(text) == [("2", "resolved", ["2. Quit."])]
    alone = f"{BODY}4. Delta. See paragraph 2 of the Schedule."
    assert targets(alone) == [("2", "missing", [])]


def test_clauses_inserted_between_others() -> None:
    text = (
        "1. One. Text.\n2. Two. Text.\n2A. Extra. Text.\n2A.1 More. Text.\n2B. Other. Text.\n"
        "3. Three. See clause 2A, clause 2A.1 and clause 2."
    )
    assert full(text) == ["1", "2", "2A", "2A.1", "2B", "3"]
    assert targets(text) == [
        ("2A", "resolved", ["2A. Extr"]),
        ("2A.1", "resolved", ["2A.1 Mor"]),
        ("2", "resolved", ["2. Two. "]),
    ]


def test_quoted_wording_for_another_contract() -> None:
    text = (
        '1. Changes. The Loan Agreement is changed so that it reads:\n"Section 2.01 Rate. Five."\n'
        "2. Effect. None.\n3. Law. See Section 2."
    )
    assert full(text) == ["1", "2", "3"]
    assert targets(text)[-1] == ("2", "resolved", ["2. Effec"])


def test_numbering_that_restarts_without_a_heading() -> None:
    text = "1. Fees. Pay.\n2. Term. Long.\n3. Law. English.\n" * 6
    a = analyze(text)
    depth = {None: 0}
    for c in a.clauses:
        depth[c.id] = depth[c.parent] + 1
    assert max(depth.values()) == 2
    assert len(a.clauses) == 18


def test_short_schedules_are_not_a_list_of_schedules() -> None:
    text = (
        f"{BODY}SCHEDULE 1\nFees\n\n£10,000 per month, payable in advance on the first Business "
        "Day of each month.\n\nSCHEDULE 2\nServices\n\nMonthly analysis of sales data."
    )
    assert full(text)[3:] == ["Schedule 1", "Schedule 2"]


def test_a_lead_in_is_not_a_heading() -> None:
    a = analyze('1. Definitions\n1.1 In this Agreement:\n"Goods" means jam.\n1.2 Goods are jam.')
    assert a.clauses[1].heading is None


def test_roman_articles_with_decimal_numbers() -> None:
    text = (
        "II. Term 2.00\n\n2.1 The term is one year.\n\n2.2 It may be renewed under Section 3.1.\n\n"
        "III. License 3.00\n\n3.1 The licence is personal.\n\n3.2 Article II applies.\n\n"
        "IV. Fees 4.00\n\n4.1 The fee is due.\n"
    )
    assert targets(text) == [("3.1", "resolved", ["3.1 The "]), ("II", "resolved", ["II. Term"])]


def test_a_number_after_a_ruled_line_opens_a_clause() -> None:
    text = "1.0 Scope. This is the scope.\n______________ 2.0 Fees. Section 1.0 sets the scope.\n"
    a = analyze(text)
    assert [c.label for c in a.clauses] == ["1.0", "2.0"]
    assert a.references[0].status == "resolved"


def test_an_exhibit_after_a_very_short_agreement() -> None:
    text = "1. Form. The form is in Exhibit A.\n\nEXHIBIT A\n\nForm of Order\n\n1. Fee. Text.\n"
    assert targets(text) == [("Exhibit A", "resolved", ["EXHIBIT "])]
