# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Definitions and findings that were once missed or wrong. All text is invented."""

from __future__ import annotations

import pytest

from lexnext import Annotation, Document, extract
from lexnext.extractors.terms import analyze

BASE = (
    '1. Definitions\n1.1 In this Agreement:\n"Goods" means jams.\n'
    '"Order" means a request by the Buyer for Goods.\n"Buyer" means Bramble Ltd.\n'
    "1.2 The Buyer sends each Order for Goods.\n"
)


def faults(text: str) -> list[tuple[str, str]]:
    return [(f.kind, f.subject) for f in analyze(text).findings]


def defined_at(text: str) -> list[tuple[str, str]]:
    """The clause of every use of a term, with the clause of the definition it links to."""
    a = analyze(text)
    clauses = {c.id: c.full for c in a.clauses}
    definitions = {d.id: d for d in a.definitions}
    return [
        (clauses[u.clause or ""], clauses[definitions[u.definition].clause or ""]) for u in a.uses
    ]


@pytest.mark.parametrize(
    "text",
    [
        '1.1 "Losses" means \n\nany loss, damage or cost.\n',
        '"Fees" means \n\n(a) the monthly fee; and\n\n(b) the set-up fee.\n',
        "Losses means \n\nany loss.\n",
        "“Buyer\u2003” means Bramble.",
        '1. Ann ("Buyer\x0b") buys.',
        "1. Ann (“Buyer\u2028”) buys.",
    ],
)
def test_white_space_around_a_definition(text: str) -> None:
    assert extract(text, locale="en")


def test_a_meaning_that_starts_below_its_term() -> None:
    a = analyze('1. Losses\n"Losses" means\n\nany loss, damage or cost.\n2. Law. English.')
    assert a.text[slice(*a.definitions[0].body)] == '"Losses" means\n\nany loss, damage or cost.'


@pytest.mark.parametrize("lead", ["the ", ""])
def test_parties_named_in_plain_brackets(lead: str) -> None:
    text = (
        f"(1) OAKMERE FOODS LIMITED, a company registered in England ({lead}Supplier); and\n"
        f"(2) BRAMBLE RETAIL LIMITED, a company registered in England ({lead}Customer).\n"
        '1. Terms\n"Goods" means jams.\n"Order" means a request by the Customer for Goods.\n'
        "2. Supply. The Supplier supplies the Goods. The Supplier meets each Order.\n"
        "3. Pay. The Customer pays the Supplier."
    )
    assert {d.term for d in analyze(text).definitions} == {"Supplier", "Customer", "Goods", "Order"}
    assert faults(text) == []


def test_an_article_inside_the_quotation_marks() -> None:
    text = (
        f"{BASE}2.1 Oak Ltd (“the Seller”) sells. The Seller shall deliver. Any claim against the "
        "Seller is limited.\n2.2 “the Works” means building. The Works start. All Works end."
    )
    a = analyze(text)
    assert [d.term for d in a.definitions][-2:] == ["Seller", "Works"]
    assert faults(text) == []


def test_a_definition_for_a_whole_clause() -> None:
    text = (
        f'{BASE}2.1 In this clause 2, "Staff" means employees.\n2.2 The Buyer may tell its Staff.\n'
        '3.1 In this clause 3, "Staff" means lawyers.\n3.2 The Buyer may tell its Staff.'
    )
    links = defined_at(text)
    assert ("2.2", "2.1") in links
    assert ("3.2", "3.1") in links


def test_a_limit_that_leads_into_a_list() -> None:
    text = (
        f'{BASE}2.1 For purposes of this Section 2:\n(a) "Taxes" means all income taxes, levies, '
        "imposts and duties of every kind imposed by a taxing authority on the Buyer.\n"
        '(b) "Return" means any report about Taxes.\n2.2 The Buyer shall file each Return.\n'
        '3. Freight\n3.1 For purposes of this Section 3:\n(a) "Carrier" means the haulage company '
        "that the Buyer appoints from time to time to carry the Goods to the warehouse.\n"
        '(b) "Return" means a sending back of Goods.\n3.2 The Carrier shall collect each Return.'
    )
    assert faults(text) == []
    links = defined_at(text)
    assert ("2.2", "2.1(b)") in links
    assert ("3.2", "3.1(b)") in links


def test_a_limit_in_the_next_clause_is_not_ours() -> None:
    a = analyze(
        f'{BASE}2.1 The Buyer shall pay a deposit (the "Deposit").\n'
        "2.2 In this clause 2.2, the parties agree to act in good faith.\n"
        "3.1 The Buyer may recover the Deposit."
    )
    assert [d.scope for d in a.definitions] == [None] * 4


@pytest.mark.parametrize(
    "words",
    [
        'provided that none of the following shall be a "Harmful Effect": changes in law',
        'and no change in law shall be deemed to constitute a "Harmful Effect"',
    ],
)
def test_an_exception_is_not_a_second_definition(words: str) -> None:
    text = f'{BASE}2. Harm. "Harmful Effect" means any effect that harms Goods, {words}.'
    assert ("duplicate_definition", "Harmful Effect") not in faults(text)


def test_construed_accordingly() -> None:
    text = (
        f"{BASE}2.1 “Year” means a calendar year, and “Quarter” shall be construed accordingly. "
        "The Buyer pays each Quarter of the Year. The Quarter ends on a Friday. Any Quarter may be "
        "short."
    )
    assert "Quarter" in {d.term for d in analyze(text).definitions}
    assert faults(text) == []


def test_other_forms_of_a_term_count_as_use() -> None:
    text = (
        f"{BASE}2.1 “Process” means to work on data. “Control” means the power to direct a company."
        " “Child” means a minor. “Third-Party Goods” means the jams of others.\n"
        "2.2 Data is Processed by a company Controlled by the Buyer, not by Children.\n"
        "2.3 The Buyer returns Third Party Goods."
    )
    assert faults(text) == []


def test_an_undefined_term_that_starts_with_a_defined_one() -> None:
    text = (
        f'{BASE}2.1 "Net Sales" means money. The Net Sales are paid. The Buyer shall send the Net '
        "Sales Report monthly. The Net Sales Report shall be true. The Buyer signs each Net Sales "
        "Report. The Buyer Goods are jams and the Buyer Goods are sweet."
    )
    assert faults(text) == [("undefined_term", "Net Sales Report")]


def test_definitions_without_quotation_marks() -> None:
    text = (
        "1. Interpretation\n1.1 The definitions in this clause apply in this agreement.\n"
        "Business Day: a day other than a Saturday or Sunday.\nCommencement Date: 1 April 2024.\n"
        "Term: the period from the Commencement Date.\nVAT: value added tax.\n"
        "1.2 Clause headings do not matter."
    )
    assert [d.term for d in analyze(text).definitions] == [
        *("Business Day", "Commencement Date", "Term", "VAT"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "2. Fee. As set out in Section [***] or Clause [ * ].",
        "2. Fee. The services in this section • Support is given.",
        "2. Fee. The costs in Section 1.1, or (iii) any other costs.",
        '2. Fee. Give the fee (if none, write "none") and tax (if none, write "none").',
        "2. Fee. See this Amendment 2. Under this Amendment 2, or by this Amendment 2, it ends.",
        '2. Fee. Each Order has a kit, an IVK ("Installed Volume Kit"). The IVK is sold.',
        '2. Fee. The "Term" shall begin today. The Term ends. After the Term, all Terms end.',
        "2. Lists\nA. One\n1. Pay. Now.\nB. Two\n1. Quit. Later.",
    ],
)
def test_no_fault_here(text: str) -> None:
    assert faults(f"{BASE}{text}") == []


@pytest.mark.parametrize(
    "words",
    ["terminated under Section 2", "subject to termination pursuant to the terms of Section 2"],
)
def test_a_clause_cited_for_something_it_is_not_about(words: str) -> None:
    text = (
        f"1. Term. It lasts a year, {words}.\n2. Warranties. Jam is sweet.\n"
        "3. Termination. Either party may terminate this Agreement by notice."
    )
    assert faults(text) == [("reference_title_mismatch", "2")]


def test_well_supported_findings_are_marked() -> None:
    text = (
        f'{BASE}2. Fee. The "Rebate" is not described. "Discount" means 5 pounds off Goods.\n'
        "3. Law. As set out in Schedule 9, this Section 2 is governed by English law."
    )
    a = analyze(text)
    assert [(f.kind, f.subject) for f in a.likely_findings] == [
        ("missing_attachment", "Schedule 9"),
        ("wrong_self_reference", "2"),
    ]


def test_a_fault_that_a_redaction_may_explain_is_only_possible() -> None:
    text = (
        f'{BASE}2. Fee. [***].\n3. Terms. "Rebate" has the meaning set out in Section 2. '
        "Each Rebate is paid on Goods."
    )
    assert analyze(text).likely_findings == ()


def test_findings_at_one_place_come_in_the_order_of_the_text() -> None:
    names = ("First Plan", "Second Plan", "Third Plan", "Fourth Plan", "Fifth Plan")
    text = f'"Detail" means each {", ".join(names)}.\n'
    text += "".join(f'"{name}" means a Detail for one year.\n' for name in names)
    found = [f for f in analyze(text).findings if f.kind == "circular_definition"]
    assert [text[slice(*f.related[0])] for f in found] == list(names)


def test_a_page_footer_is_not_an_exhibit() -> None:
    text = (
        "1. Lease. The form is in Exhibit A.\n\nEXHIBIT A\n\nForm of Lease\n\nThe rent is due.\n\n"
        "Exhibit A-1\n\nThe term is one year.\n\nExhibit A-2\n\nThe deposit is held.\n\n"
        "Exhibit A-3\n"
    )
    a = analyze(text)
    assert [c.full for c in a.clauses if c.kind == "attachment"] == ["Exhibit A"]


def test_a_provision_that_an_amendment_changes_is_in_the_other_document() -> None:
    text = (
        "First Amendment to the Supply Agreement\n\n"
        "1. Price. Section 9.4 is hereby amended and restated in its entirety.\n"
        "2. Term. Section 12.1 is hereby deleted.\n"
    )
    a = analyze(text)
    assert [r.status for r in a.references] == ["external", "external"]
    assert not a.findings


def test_a_form_does_not_give_likely_faults() -> None:
    body = (
        '1. Fee. The "Fee" means ten dollars.\n2. Law. English law applies to the Fee.\n'
        '3. More. The "Fee" means a price for the goods of the seller.\n'
    )
    assert [f.subject for f in analyze(body).likely_findings] == ["Fee"]
    text = "1. Form. The form is in Exhibit A.\n\nEXHIBIT A\n\nForm of Order\n\n" + body
    a = analyze(text)
    assert [f.subject for f in a.findings if f.kind == "duplicate_definition"] == ["Fee"]
    assert not a.likely_findings


def test_an_undefined_term_is_only_possible() -> None:
    text = (
        f'{BASE}2.1 "Net Sales" means money. The Net Sales are paid. The Buyer shall send the Net '
        "Sales Report monthly. The Net Sales Report shall be true. The Buyer signs each Net Sales "
        "Report."
    )
    assert [(f.kind, f.likely) for f in analyze(text).findings] == [("undefined_term", False)]


def test_terms_in_brackets_without_quotation_marks() -> None:
    text = (
        "1. Term. The lease (Lease) starts on the first day (Start Date) and ends on the last day "
        "(End Date). The Lease binds both. The Start Date and the End Date are fixed.\n"
        "2. Disputes. See clause 9 (Dispute Resolution). Dispute Resolution is slow.\n"
    )
    assert [d.term for d in analyze(text).definitions] == ["Lease", "Start Date", "End Date"]


def test_one_term_in_brackets_after_the() -> None:
    text = "1. Rates. The rates change (the New Rates). The New Rates apply (the Board said).\n"
    assert [d.term for d in analyze(text).definitions] == ["New Rates"]


def test_a_term_with_words_in_small_letters() -> None:
    text = "1. Terms\n\nVaried lease means the lease as changed.\n\nThe Varied lease binds both.\n"
    assert [d.term for d in analyze(text).definitions] == ["Varied lease"]


@pytest.mark.parametrize(
    ("words", "term", "source"),
    [
        ('"Loan" has the meaning given in the Facility Agreement.', "Loan", "Facility Agreement"),
        (
            '"Loan" has the meaning given to that term in clause 1.1 of the Facility Agreement.',
            "Loan",
            "Facility Agreement",
        ),
        (
            "The Loans (as defined in the Facility Agreement) are due.",
            "Loans",
            "Facility Agreement",
        ),
        (
            "The Share Limit (as such term is defined in the 2016 Plan) applies.",
            "Share Limit",
            "2016 Plan",
        ),
        ('"Loan" has the meaning given in the Recitals.', "Loan", ""),
        ('"Loan" has the meaning given in Section 3 of this Agreement.', "Loan", ""),
    ],
)
def test_the_document_a_meaning_comes_from(words: str, term: str, source: str) -> None:
    [d] = analyze(f"1. Terms. {words}\n").definitions
    assert (d.term, d.kind, d.instrument) == (term, "pointer", source)


@pytest.mark.parametrize(
    "words",
    [
        "Capitalised terms used but not defined here have the meanings given in the Fee Letter.",
        "Terms defined in the Fee Letter have the same meaning in this Deed.",
        "Words and expressions defined in the Fee Letter have the same meanings here.",
    ],
)
def test_one_sentence_that_takes_every_term_from_another_document(words: str) -> None:
    text = f"1. Terms. {words}\n2. Pay. The buyer pays.\n"
    [found] = analyze(text).imports
    assert (text[found.start : found.end], found.instrument) == (words[:-1], "Fee Letter")


def test_a_term_used_outside_the_clause_it_was_defined_for() -> None:
    text = (
        '1. Cover\n1.1 For the purposes of this clause 1, "Storm" means wind of force ten.\n'
        "1.2 A Storm is covered.\n2. Claims\n2.1 The buyer shall report each Storm in ten days.\n"
    )
    assert faults(text) == [("used_outside_scope", "Storm")]
    assert faults(text.replace("clause 1,", "clause 1 and elsewhere in this Deed,")) == []


@pytest.mark.parametrize(
    "words",
    [
        "Terms used in this Agreement have the meanings given in this Section:",
        "The definitions in this clause apply in this Agreement:",
    ],
)
def test_the_definitions_clause_is_not_a_limit(words: str) -> None:
    text = f'1. {words}\n"Storm" means wind of force ten.\n2. Claims. The buyer reports a Storm.\n'
    a = analyze(text)
    assert [d.scope for d in a.definitions] == [None]
    assert not a.findings


def test_a_limit_to_one_paragraph() -> None:
    text = (
        "1. Pay.\n(a) First. Text.\n"
        '(b) For the purposes of this paragraph (b), "Day" means a day.\n'
        "2. Law. Text.\n"
    )
    a = analyze(text)
    [d] = a.definitions
    assert d.scope == next(c.id for c in a.clauses if c.full == "1(b)")


def test_who_issued_a_document_is_not_the_document() -> None:
    text = '1. Terms. "Ratio" has the meaning given in notes issued by the Board.\n'
    assert [d.instrument for d in analyze(text).definitions] == [""]


SHORT = """SERVICE AGREEMENT

This Agreement is made between Alpha Ltd and Beta Ltd.

1. Services. Alpha provides the services.

2. Fees. Beta pays the fees.

3. Term. The term is one year.

4. Law. English law applies.

"""
SIGNED = "\nIN WITNESS WHEREOF the parties have signed.\n"


@pytest.mark.parametrize(
    ("clause", "likely"),
    [
        ("5. End. This survives with Section 9(d).", True),
        (
            "5. End. Under the Securities Exchange Act, a holder is one that Section 13(d) names.",
            False,
        ),
        ("5. End. The credit under Section 162(m) is lost.", False),  # far past the last clause
        ("5. End. This applies while you are a Section 16 Officer.", False),
        ("5. End. Alpha may end this as Article 14 of AIA Document A201-1997 provides.", False),
        ("5. End. This is final under this Section 7.", False),  # a scan may have lost "7."
    ],
)
def test_a_number_that_is_not_here_may_belong_elsewhere(clause: str, likely: bool) -> None:
    found = analyze(f"{SHORT}{clause}\n{SIGNED}").likely_findings
    assert [f.kind for f in found] == ["broken_reference"] * likely


def test_a_contract_that_is_cut_off_has_no_broken_references() -> None:
    assert not analyze(f"{SHORT}5. End. This survives with Section 9.\n").likely_findings


def test_your_agreement_is_another_document() -> None:
    a = analyze("Employment Agreement\n\n1. Pay. See paragraph 7(b) of your Employment Agreement.")
    assert [r.scope for r in a.references] == ["external"]


@pytest.mark.parametrize(
    ("words", "likely"),
    [
        ("“Heir” means a child of the seller.", True),
        ("If no person is named, “Heir” means a child of the seller.", False),
        ("In this Section 6, “Heir” means a child of the seller.", False),
        ("“Heir”, with respect to a trust, means a child of the seller.", False),
        ("The word “Heir” shall be deemed to include a child of the seller.", False),
    ],
)
def test_a_second_meaning_for_a_case_of_its_own(words: str, likely: bool) -> None:
    text = f"{SHORT}5. Names. “Heir” means whoever the owner chose in a will.\n\n6. More. {words}\n"
    found = [f.kind for f in analyze(text).likely_findings]
    assert found == ["duplicate_definition"] * likely


def test_a_term_with_two_names_is_used_by_either() -> None:
    text = f"{SHORT}5. Time. “Year or Fiscal Year” means a year. Fees are due each Fiscal Year.\n"
    assert not analyze(text).findings


@pytest.mark.parametrize("between", ["", "OR\n", "[Delete one]\n"])
def test_two_clauses_to_choose_from(between: str) -> None:
    text = f"{SHORT}5. Notice.\n5.1 Beta gives notice by post.\n"
    text += f"{between}5.1 Beta gives notice by hand.\n"
    found = [f.kind for f in analyze(text).likely_findings]
    assert found == ([] if between else ["duplicate_number"])


def test_an_inserted_clause_does_not_repeat_the_number() -> None:
    text = f"{SHORT}5. Notice.\n5.1 Beta gives notice.\n5.1A Alpha replies.\n5.2 Both agree.\n"
    assert not analyze(text).findings


def test_a_schedule_in_two_parts() -> None:
    price = "The price is ten dollars for each box that Beta takes from the store. " * 8
    text = f"{SHORT}5. Price. It is in Schedule 3.\n\nSchedule 3a\n\n{price}\n\n"
    text += f"Schedule 3b\n\n{price}\n"
    a = analyze(text)
    assert [c.full for c in a.clauses][-2:] == ["Schedule 3a", "Schedule 3b"]
    assert not a.likely_findings


def test_a_slip_that_is_repeated_is_shown_once() -> None:
    text = f"{SHORT}5. End. Schedule 9 applies. The price is in Schedule 9. See Schedule 9.\n"
    text += "\n6. More. Beta signs this Section 5, and this Section 5 is final.\n"
    found = [f.kind for f in analyze(text).likely_findings]
    assert found.count("wrong_self_reference") == 1


def test_other_languages_get_no_likely_faults() -> None:
    text = "".join(f"{i}. Titre. Le contrat est régi par la loi du pays.\n" for i in range(1, 30))
    assert not analyze(f"{text}30. Fin. Voir Annexe 4 et article 31.\n{SIGNED}").likely_findings


_BODY = "The buyer pays ten dollars for each box that it takes from the store. " * 6


def _shown(text: str) -> list[str]:
    return [f.kind for f in analyze(text).findings if f.likely]


def test_an_attachment_with_an_unusual_heading_is_not_missing() -> None:
    start = "1. Price. It is in {}.\n2. Law. English law applies.\n\n"
    assert _shown(start.format("Exhibit A")) == ["missing_attachment"]
    for cited, title in (
        ("Attachment 2", "ATTACHMENT #2"),
        ("Exhibit A", "EXHBIT A"),
        ("Exhibit A (Price List)", "PRICE LIST"),
        ("the Price List attached as Exhibit A", "Price List"),
    ):
        assert _shown(f"{start.format(cited)}{title}\n\n{_BODY}\n") == []


def test_forms_and_officers_of_american_law_are_not_faults() -> None:
    text = (
        "1. Tax. Partners are taxed as set out in Schedule K-1.\n2. Staff. The company tells its "
        "Section 16 officers.\n3. Law. Any law.\n4. End. It ends.\n5. Costs. None.\n"
        "6. Notices. By post.\n7. Whole. This is all.\n8. Copies. Two.\n9. Names. As signed.\n"
    )
    assert _shown(text) == []


def test_obligations_that_survive_are_not_a_wrong_citation() -> None:
    text = (
        "1. Pay. The buyer pays.\n2. Secrets. Each side keeps secrets.\n3. Termination. Either "
        "side may stop.\n4. After. On termination of the obligations under Section 2, which "
        "survive, all is done.\n"
    )
    assert _shown(text) == []


def test_another_name_and_an_example_are_not_second_definitions() -> None:
    text = (
        "1. Terms. “Goods” means boxes. “Products” means anything sold by the seller in a shop.\n"
        "2. More. Goods are also referred to as “Products”. See definition of Products above.\n"
        "3. Leave. “Retirement” means leaving at 65.\n4. End. It ends on leaving (including "
        "“Retirement”), and Retirement is final.\n"
    )
    assert _shown(text) == []


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("Acme, hereinafter called the Customer, pays.", ["Customer"]),
        (
            "Ten hours shall be referred to in this deed as the guaranteed week.",
            ["guaranteed week"],
        ),
        ("The school board (to be known as S.B.L.) has met.", ["S.B.L."]),
        ("For purposes of this paragraph, the term duty includes any taxes.", ["duty"]),
        ("(1) “$” and “dollars” denote American money.", ["$", "dollars"]),
        ("“Works” comprises the wall and the roof.\n“Site” excludes the road.", ["Works", "Site"]),
        (
            "A = F x (t - n)\nWhere “t” is the number of months and “n” is the months served.",
            ["t", "n"],
        ),
        ("It is an agency of the Department for Ferries (DfF). It is small.", ["DfF"]),
        ("They keep to the Safe Harbours and Docks Act (SHD Act).", ["SHD Act"]),
        ("We write for High Speed Two (HS2). HS2 is a company.", ["HS2"]),
        ("It is for work at Warbucks AFB (WAFB) only. WAFB is a base.", ["WAFB"]),
        ("They are workers under the Ferry Workers (Consolidation) Act 1978.", []),
    ],
)
def test_terms_with_unusual_words_or_no_quotes(text: str, terms: list[str]) -> None:
    assert [d.term for d in analyze(text).definitions] == terms


def test_bold_titles_in_references_are_not_terms() -> None:
    parts = (
        "1. Price. It follows Schedule 17 (", "Governance", ") and clauses 3 (Pay), 4 (", "Term",
        ").\n2. Pay. The owner (the ", "Seller", ") is paid.\n[", "Note",
        ": Where including this.]\n",
    )  # fmt: skip
    text = "".join(parts)
    ends = [sum(map(len, parts[: i + 1])) for i in range(len(parts))]
    bold = tuple(Annotation("emphasis.bold", ends[i - 1], ends[i]) for i in range(1, 9, 2))
    assert [d.term for d in analyze(Document(text, annotations=bold)).definitions] == ["Seller"]


def test_labels_with_a_loose_last_letter_and_short_words() -> None:
    text = (
        "Sec. 1. Rates - They are paid.\n(1) They are:\na. low;\nb. high.\n(2) They are due.\n"
        "Sec. 2. Law - Any. See Section 1(1)b, "
        "Section 1(1) a and Section 1.\n"
    )
    assert [r.label for r in analyze(text).references] == ["1(1)b", "1(1)a", "1"]
    assert {r.status for r in analyze(text).references} == {"resolved"}


@pytest.mark.parametrize(
    ("text", "term", "meaning"),
    [
        (
            "1. Dates. The 'Trigger Date' of this Agreement as used herein shall be the 8th day.",
            "Trigger Date",
            "'Trigger Date' of this Agreement as used herein shall be the 8th day.",
        ),
        (
            "1. Definitions\nGrant is the amount payable each year.\nWorks means the wall.\n",
            "Grant",
            "Grant is the amount payable each year.",
        ),
        (
            "1. Price. The purchase price (the “Price”) shall be ten dollars a box. It is due now.",
            "Price",
            "The purchase price (the “Price”) shall be ten dollars a box.",
        ),
        (
            "“Loss” means:\n\n(a) a fine;\n\n(b) a cost.\n\nOther text.",
            "Loss",
            "“Loss” means:\n\n(a) a fine;\n\n(b) a cost.",
        ),
        (
            "7. Sale. “Exit Event” shall be and mean a sale of the shop.",
            "Exit Event",
            "“Exit Event” shall be and mean a sale of the shop.",
        ),
        (
            "7. Price. The Option Price shall be equal to the last price of a share.\n8. Law. Any.",
            "Option Price",
            "Option Price shall be equal to the last price of a share.",
        ),
        (
            "“Leaving Pay” means twice the sum of:\n\nthe salary; and\n\nthe bonus.\n\nOther.",
            "Leaving Pay",
            "“Leaving Pay” means twice the sum of:\n\nthe salary; and\n\nthe bonus.",
        ),
    ],
)
def test_the_meaning_is_whole(text: str, term: str, meaning: str) -> None:
    first = analyze(text).definitions[0]
    assert (first.term, text[slice(*first.body)]) == (term, meaning)


def test_a_statement_about_a_term_is_not_its_definition() -> None:
    text = (
        "1. Definitions\n“Contract” means any contract to which the\nCompany is a party, provided "
        "that the Borrower or the\nSubsidiary is the survivor.\n(i)\nThere is a change in rank.\n"
        "Grant is the amount payable each year.\n"
    )
    assert "Company" not in (terms := [d.term for d in analyze(text).definitions])
    assert not {"Subsidiary", "There"} & set(terms)


def test_a_bracket_at_the_end_of_a_statement_ends_the_meaning() -> None:
    text = (
        "1. Tax. The seller pays all duties (collectively, “Taxes”) shall be the rule. "
        "It sells the box (the “Box”) and is free to go.\n"
        "New works (the “Works”) shall be and stay with the buyer.\n"
        "2. Loss. A “substantial portion” of the Property shall be deemed to mean any half of it.\n"
    )
    found = {d.term: text[slice(*d.body)] for d in analyze(text).definitions}
    assert found["Taxes"].endswith("“Taxes”)")
    assert found["Box"].endswith("“Box”)")
    assert found["Works"].endswith("“Works”)")
    assert found["substantial portion"].endswith("any half of it.")


@pytest.mark.parametrize(
    ("text", "term"),
    [
        ("The seller sends samples (‘‘Samples’’) to the buyer.", "Samples"),
        ("The buyer pays the sum (‘’Deposit’’) at once.", "Deposit"),
        ("It keeps the money (that sum being referred to in this Deed as the Surplus).", "Surplus"),
        ("It is due on 1 May. That date is the “due date.” It is fixed.", "due date"),
        (
            "This binds the Port Commission (Commission). The Commission meets. "
            "The Commission votes. The Commission pays.",
            "Commission",
        ),
    ],
)
def test_more_ways_to_name_a_term(text: str, term: str) -> None:
    assert [d.term for d in analyze(text).definitions] == [term]


@pytest.mark.parametrize(
    "text",
    [
        "The map is attached (see Annex “B”) and the plan too.",
        "It is a bank in Ontario under the Securities Act (Ontario). Ontario is large. "
        "Ontario is cold. Ontario is far.",
    ],
)
def test_a_bracket_that_names_nothing(text: str) -> None:
    assert analyze(text).definitions == ()
