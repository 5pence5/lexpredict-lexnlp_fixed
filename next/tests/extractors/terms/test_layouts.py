# ruff: noqa: RUF001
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


UK = "1. Rent. Text.\n2. Repair. Text.\n3. Notice. Text.\n4. Law. Text.\n"


@pytest.mark.parametrize(
    ("words", "found"),
    [
        ("See condition 3.", ["3. Notic"]),
        ("See Clause \u200e2.", ["2. Repai"]),
        ("See clauses 2 to 4.", ["2. Repai", "3. Notic", "4. Law. "]),
        ("Pay under clause 1, 2 or 3 as the case may be.", ["1. Rent.", "2. Repai", "3. Notic"]),
        ("Pay under Clause\n\n3) on the last day.", ["3. Notic"]),
    ],
)
def test_uk_ways_to_cite_a_clause(words: str, found: list[str]) -> None:
    got = targets(f"{UK}5. Other. {words}\n")
    assert [t for _, status, ts in got for t in ts if status == "resolved"] == found


def test_a_number_alone_is_a_reference_only_to_a_clause_that_exists() -> None:
    text = "7.1 Fee. Text.\n7.2 Late. The fee set in 7.1 rises. The fee grew from 2.5 to 3.5.\n"
    assert targets(text) == [("7.1", "resolved", ["7.1 Fee."])]


@pytest.mark.parametrize("name", ["The First Schedule", "THE FIRST SCHEDULE"])
def test_schedules_named_by_an_ordinal(name: str) -> None:
    text = f"{UK}5. Land. The land is in the First Schedule.\n\n{name}\n\nThe land at Low Farm.\n"
    [(_, status, found)] = targets(text)
    assert (status, [f.lower() for f in found]) == ("resolved", ["first sc"])


def test_a_schedule_with_no_number() -> None:
    text = f"{UK}5. Land. The land is in the Schedule to this Lease.\n\nTHE SCHEDULE\n\nLow Farm.\n"
    assert "Schedule" in full(text)


def test_an_annex_with_no_letter() -> None:
    text = f"{UK}5. Form. The form is at Annex A.\n\nANNEX: FORM OF NOTICE\n\nTo the owner.\n"
    assert targets(text) == [("Annex A", "resolved", ["ANNEX: F"])]


def test_the_exhibit_a_contract_was_filed_under_and_its_own() -> None:
    text = (
        f"EXHIBIT B: Offered Lease\n\n{UK}5. Cover. The cover is in Exhibit B.\n\n"
        "EXHIBIT A: Rules\n\nNo noise.\n\nEXHIBIT B: Insurance\n\nThe cover is ten dollars.\n"
    )
    a = analyze(text)
    [ref] = [r for r in a.references if r.label == "Exhibit B"]
    [target] = [c for c in a.clauses if c.id in ref.targets]
    assert target.start == text.index("EXHIBIT B: Insurance")


def test_a_schedule_of_an_agreement_named_by_its_year() -> None:
    text = f"{UK}5. Past. Paragraph 2 of Schedule 3 to the 2016 Agreement applied.\n"
    assert {status for _, status, _ in targets(text)} == {"external"}


def test_edits_to_another_document() -> None:
    text = (
        "Deed of Variation\n\n1. Changes. Text.\n2. Omit paragraph 1.\n"
        '3. After paragraph 2 insert "or later".\n4. See clause 1 of this Deed.\n'
    )
    assert [s for _, s, _ in targets(text)] == ["external", "external", "resolved"]


def test_a_number_split_by_a_space() -> None:
    lines = "".join(f"5.{n} Item. Text.\n" for n in range(1, 12))
    text = f"{lines}5.1 2 Part of it. Text.\n5.13 More. See Clause 5.12.\n"
    assert targets(text) == [("5.12", "resolved", ["5.1 2 Pa"])]


def test_the_only_schedule_cited_on_its_own() -> None:
    text = f"{UK}5. Rights. They are in the Schedule.\n\nTHE SCHEDULE\n\nA right of way.\n"
    [(label, status, found)] = targets(text)
    assert (label, status, found) == ("Schedule", "resolved", ["SCHEDULE"])


def test_a_numbered_form_is_another_document() -> None:
    text = f"{UK}5. Cost. The cost in Section 2 of HUD-92264 applies. See paragraph 3.\n"
    assert [s for _, s, _ in targets(text)] == ["external", "resolved"]


def test_a_list_in_a_sentence_lettered_like_the_clauses() -> None:
    text = (
        "1. Fees. The fees are these.\n"
        "(a) Alpha pays the higher of (a) ten dollars and (b) one percent of sales.\n"
        "(b) Beta keeps the books.\n(c) Both shall meet.\n\n"
        "2. Law. English law applies, as Section 1(b) says.\n"
    )
    a = analyze(text)
    [ref] = a.references
    target = next(c for c in a.clauses if c.id == ref.targets[0])
    assert text[target.start :].startswith("(b) Beta")
    assert [text[c.start : c.start + 8] for c in a.clauses if c.parent == target.parent] == [
        "(a) Alph",
        "(b) Beta",
        "(c) Both",
    ]


def linked(text: str) -> list[tuple[str, list[str]]]:
    """Return each cited label with the first words of what it was linked to."""
    a = analyze(text)
    starts = {c.id: c.start for c in a.clauses}
    return [(r.label, [text[starts[x] :][:12] for x in r.targets]) for r in a.references]


def test_letters_after_a_full_stop() -> None:
    text = (
        "1. Fees\na. The fee is ten pounds.\nb. It is due under paragraph a. each year.\n\n"
        "2. Complaints\na. One is closed under paragraphs b. and c. in ten days.\n"
        "b. The fee is in 1.a. and the date in paragraph 1.b above.\nc. It is sent.\n"
    )
    assert [found for _, found in linked(text)] == [
        ["a. The fee is"[:12]],
        ["b. The fee is"[:12]],
        ["c. It is sent"[:12]],
        ["a. The fee is"[:12]],
        ["b. It is due"],
    ]


def test_an_outline_of_roman_numbers_and_letters() -> None:
    text = (
        "I. Building--The owner builds.\nA. The owner sends a plan.\nB. The council reads it.\n"
        "1. It may refuse.\n2. It may agree.\nC. The owner starts.\n"
        "II. Changes--The procedure in paragraph I.B.2 applies, "
        "and paragraphs I.A. (Plan) and I.C.\n"
        "A. The owner writes.\n1. By post.\nB. The council answers.\n"
        "III. Ending--See paragraph II.A.1.\n"
    )
    assert linked(text) == [
        ("I.B.2", ["2. It may ag"]),
        ("I.A", ["A. The owner"]),
        ("I.C", ["C. The owner"]),
        ("II.A.1", ["1. By post.\n"]),
    ]


def test_clauses_added_later_with_round_brackets() -> None:
    text = (
        "19) Rent. It is due.\n\n20) Repair. The tenant repairs.\n\n"
        "20A) Damp. The owner repairs damp.\n\n20B) Roof. Clauses 20A and 20B come first.\n\n"
        "21) End. See clause 22.\n\n22.1) Notice is given.\n\n22.2) It is in writing.\n"
    )
    assert linked(text) == [
        ("20A", ["20A) Damp. T"]),
        ("20B", ["20B) Roof. C"]),
        ("22", ["22.1) Notice", "22.2) It is "]),
    ]


def test_a_page_header_does_not_open_the_schedule_again() -> None:
    page = "\nSchedule 16: Payment\n\n"
    text = (
        "SCHEDULE 16 PAYMENT\n\n1. Bills. Subject to paragraph 2 the buyer pays "
        "bills in ten days.\n"
        f"{page}2. Late bills. Interest runs on them from the day they were due.\n"
        f"{page}3. More. Paragraph 1 of this Schedule 16 comes first in every case.\n"
    )
    assert linked(text)[:2] == [("2", ["2. Late bill"]), ("1", ["1. Bills. Su"])]


def test_numbered_recitals_are_not_the_clauses() -> None:
    text = (
        "Whereas:\n1. The owner has a ship.\n2. The bank lends.\n3. Both are ready.\n\n"
        "Now, therefore, the parties agree as follows:\n\n1. Loan. The bank lends "
        "under Article 2.\n"
        "2. Interest. It is six percent.\n3. End. This Article ends in May.\n"
    )
    assert linked(text) == [("2", ["2. Interest."]), ("", ["3. End. This"])]


def test_a_regulation_number_is_not_a_definition() -> None:
    assert not analyze(
        "1. Law. Regulation (EU) No 1/2013 and Regulation (EU) No 2/2013."
    ).definitions


def test_an_exhibit_title_behind_a_few_words() -> None:
    body = "The buyer pays ten dollars for each box that it takes from the store. " * 6
    for title in (
        'THIS IS SCHEDULE "A" TO THE SUPPLY AGREEMENT',
        "May 3, 2016 SCHEDULE A PRICES",
        "STATEMENT OF WORK - SCHEDULE A Prices",
        "Acme Co—Schedule A—Prices",
    ):
        text = f"1. Price. It is in Schedule A.\n2. Law. Any.\n\n{title}\n\n{body}\n"
        assert [found[0][:8].lower() for _, found in linked(text)] == ["schedule"]


def test_a_short_appendix_before_a_long_one() -> None:
    body = "The buyer pays ten dollars for each box that it takes from the store. " * 12
    text = (
        "1. Price. It is in Appendix 1.\n2. Law. English law applies.\n\n"
        f"APPENDIX 1 – PRICES\n\nThe price is ten dollars.\n\nAPPENDIX 2 – TERMS\n\n{body}\n"
    )
    assert linked(text) == [("Appendix 1", ["APPENDIX 1 –"])]


def test_articles_with_letters_and_numbers_inside() -> None:
    text = (
        "Article I—Duties\n\nA. Sales.\n\n1. The agent sells.\n\n2. The agent reports.\n\n"
        "B. Costs.\n\n1. The agent pays.\n\n2. The owner refunds under Article I, Section A.2.\n\n"
        "Article II—End\n\nA. See Article I, Sections A and B.\n\n"
        "B. Article I, section B.1 goes on.\n"
    )
    assert [found for label, found in linked(text) if label != "I"] == [
        ["2. The agent"],
        ["A. Sales.\n\n1"],
        ["B. Costs.\n\n1"],
        ["1. The agent"],
    ]


def test_parts_of_a_document_that_is_a_schedule() -> None:
    text = (
        "Call-Off Schedule 14 (Service Levels)\n\n1. Terms\n\n1.1 See paragraph 1.2 of Part B of "
        "this Schedule.\n\nPart A: Levels\n\n1. Levels\n\n1.1 They are high.\n\n"
        "Part B: Reports\n\n1. Reports\n\n1.1 They are monthly.\n\n1.2 They are short.\n"
    )
    assert ("1.2", ["1.2 They are"]) in linked(text)


def test_this_schedule_when_no_title_names_it() -> None:
    text = (
        "1. Fees\n\n1.1 See paragraph 2.1 of this Schedule 5.1.\n\n2. Law\n\n2.1 It is English.\n"
    )
    assert linked(text)[0] == ("2.1", ["2.1 It is En"])


def test_the_foregoing_and_the_following_paragraph() -> None:
    text = (
        "1. Books.\n(1) The holder keeps books.\n(2) The books of the foregoing paragraph stay.\n"
        "(3) They are sent as the following paragraph says.\n(4) By post.\n"
    )
    assert [found for _, found in linked(text)] == [["(1) The hold"], ["(4) By post."]]


def test_new_wording_speaks_for_the_contract_it_goes_into() -> None:
    text = (
        "Amendment to the Supply Agreement\n\n1. Change. After clause 9 insert the words "
        "“The seller may end this if the buyer is late under this clause or under clause 2.”\n"
        "2. Law. English law applies to this clause.\n"
    )
    assert [r.status for r in analyze(text).references] == [*["external"] * 3, "resolved"]


def test_paragraphs_of_a_treaty_article() -> None:
    text = (
        "Article 1\n\n(1) Aims\n\nThe states work as Article 2, paragraph 2 says.\n\n"
        "(2) Values\n\nParagraph 1 of this Article applies.\n\n"
        "Article 2\n\n(1) Money\n\nIt is paid.\n\n(2) Time\n\nSee paragraphs 1 and 2.\n"
    )
    found = [starts for label, starts in linked(text) if label != "2" or starts != ["Article 2"]]
    assert ["(2) Time\n\nSe"] in found
    assert ["(1) Aims\n\nTh"] in found
    assert ["(1) Money\n\nI"] in found


def test_sections_with_letters() -> None:
    text = (
        "Section A - Duties of the Agency\n\n1. Pay the loan.\n\n2. Report as paragraph 1 of this "
        "section says.\n\nSection B - Duties of the Applicant\n\n1. Work for two years.\n\n"
        "2. Repay under Section A, paragraph 2.\n"
    )
    found = [starts for _, starts in linked(text)]
    assert ["1. Pay the l"] in found
    assert ["2. Report as"] in found


def test_an_agreement_that_varies_another_says_so_late() -> None:
    text = (
        "Whereas the parties made an earlier agreement.\n\n"
        "1. The principal Agreement is hereby varied as follows —\n\n"
        "(1) Clause 1 — by deleting “ten” and inserting “twelve”;\n\n"
        "(2) By inserting after Clause 1 the following clause —\n\n(3) Clause 14 — is deleted.\n"
    )
    assert {r.status for r in analyze(text).references} == {"external"}


def test_a_number_that_a_word_list_prints_in_part() -> None:
    text = (
        "1. Overview of the plan\n\nThe parties try a product.\n\n2. Term\n\n"
        "1. Start. It starts today.\n\n2. End. It ends as Section 2.1 says.\n"
    )
    assert ("2.1", ["1. Start. It"]) in linked(text)


def test_a_schedule_cited_after_a_page_break_opens_nothing() -> None:
    text = (
        "1. Goods. The seller sends the goods set out at\n\nSchedule 1 (the Goods).\n\n"
        "2. Law. English law applies.\n\nSchedule 1\n\nTen boxes of pens.\n"
    )
    assert linked(text) == [("Schedule 1", ["Schedule 1\n\n"])]


def test_roman_headings_in_capitals() -> None:
    text = (
        "I. DUTY TO TEACH\n\nThe fellow teaches.\n\nII. PAYING BACK\n\nThe fellow repays under "
        "Section III.\n\nIII. TIME OFF\n\nThe fellow may rest.\n"
    )
    assert targets(text) == [("III", "resolved", ["III. TIM"])]


def test_a_schedule_named_after_the_company() -> None:
    body = "The company keeps one of these by the harbour, and looks after it all winter. " * 4
    text = (
        "1. The boats are in Schedule A and the banks in Schedule B.\n\n"
        f"Ferry Co. Schedule A—Boats\n\n{body}\n\nFerry Co., Schedule B—Banks\n\n{body}\n"
    )
    assert targets(text) == [
        ("Schedule A", "resolved", ["Schedule"]),
        ("Schedule B", "resolved", ["Schedule"]),
    ]
