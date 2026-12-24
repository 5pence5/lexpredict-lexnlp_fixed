from __future__ import annotations

from lexnext import extract, summarize
from lexnext.review import review

TEXT = """This Agreement is made on 1 March 2027 between:
(1) Harbour Mills Limited, company number 01234567 (the "Supplier"); and
(2) Northgate Bakeries plc (the "Buyer").

1. Supply
1.1 The Supplier shall:
(a) deliver the Goods within 10 days after each order, in the packaging that the Buyer has chosen;
(b) keep a record of every delivery and show it to the Buyer when the Buyer asks for it in writing.
1.2 The Supplier must not assign this Agreement without the Buyer's consent.

2. Payment
2.1 The Buyer shall pay £500 per month.
2.2 The Supplier's total liability shall not exceed £150,000.
"""


def lines(summary, title):
    return [(line.clause, line.text) for line in summary.section(title).lines]


def test_overview_of_a_contract():
    result = extract(TEXT, locale="en-GB")
    summary = summarize(result)
    assert lines(summary, "Parties") == [
        ("(1)", "Harbour Mills Limited (Supplier), number 01234567"),
        ("(2)", "Northgate Bakeries plc (Buyer)"),
    ]
    assert lines(summary, "Dates") == [(None, "1 March 2027: date of the contract")]
    assert ("2.2", "£150,000: liability, at most") in lines(summary, "Money")
    assert lines(summary, "Must not") == [
        ("1.2", "The Supplier must not assign this Agreement without the Buyer's consent")
    ]
    for section in summary.sections:
        for line in section.lines:
            assert line.source in (*result.extractions, *review(result))


def test_items_of_a_list_are_told_apart():
    must = lines(summarize(extract(TEXT, locale="en-GB")), "Must")
    assert [clause for clause, _ in must] == ["1.1(a)", "1.1(b)", "2.1"]
    assert must[1][1].startswith("The Supplier: keep a record of every delivery")


def test_a_ban_with_a_time_limit_keeps_its_not():
    text = (
        "The Supplier shall not, whether by itself or through any agent, broker or other person "
        "acting for it, contact any customer of the Buyer or offer goods to such a customer "
        "within 12 months after the end of this Agreement."
    )
    limits = lines(summarize(extract(text, locale="en")), "Time limits")
    assert "not" in limits[0][1]


def test_text_form():
    summary = summarize(extract(TEXT, locale="en-GB"))
    short = summary.to_text(limit=1, width=60)
    assert "… and 1 more" in short
    assert max(map(len, short.splitlines())) <= 60
    assert str(summary) == summary.to_text()
    assert "Nothing was found" in str(summarize(extract("Hello there.", locale="en")))


def test_two_duties_in_one_sentence():
    text = "Upon termination, Customer must stop and Licensor shall return the data."
    must = lines(summarize(extract(text, locale="en")), "Must")
    assert len(must) == 2
    assert any(
        line.startswith("Licensor: return the data") and "Customer" not in line for _, line in must
    )


def test_a_date_with_two_readings_says_so():
    result = extract("The rent is due on 1/2/2027.", locale="en-GB")
    assert lines(summarize(result), "Dates") == [
        (None, "1/2/2027 (read as 1 February 2027, but could be 2 January 2027)")
    ]


def test_what_is_missing_is_named():
    summary = summarize(extract("The Buyer shall pay £500.", locale="en-GB"))
    assert "Parties" in summary.not_found
    assert "look for yourself: Parties" in str(summary)


def test_only_what_was_asked_for():
    # A subject that was not asked for is left out, and nothing breaks.
    summary = summarize(extract(TEXT, locale="en-GB", kinds=["money"]))
    assert [s.title for s in summary.sections] == ["Money"]


KEY_FACTS = """LICENCE AGREEMENT

This Agreement is made on 15 March 2027 between Alder Limited (the "Licensor") and Birch plc
(the "Customer").

1. Term
1.1 This Agreement starts on 15 March 2027 and continues for three years. It renews automatically
for successive periods of one year unless either party gives notice of non-renewal at least 90 days
before the end of the then-current term.
1.2 Either party may terminate this Agreement without cause by giving 60 days' written notice.
2. General
2.1 Neither party may assign this Agreement without the prior written consent of the other party.
2.2 Neither party shall be liable for any indirect or consequential loss or for loss of profits.
2.3 This Agreement is governed by the laws of England and Wales.
2.4 The Licensor grants the Customer an exclusive licence to use the Software in Ireland.
2.5 The Customer shall not compete with the Licensor for two years after the end of this Agreement.
2.6 The Licensor may audit the Customer's books and records once a year on 10 days' notice.
"""


def test_key_facts_come_first():
    summary = summarize(extract(KEY_FACTS, locale="en-GB"))
    assert summary.sections[0].title == "At a glance"
    found = dict(text.split(": ", 1) for _, text in lines(summary, "At a glance"))
    assert found["Title"] == "LICENCE AGREEMENT"
    assert found["Governing law"] == "England and Wales"
    assert found["Ends"].startswith("14 March 2030, counted as 3 years from 15 March 2027")
    assert found["Renews"] == "by itself, unless somebody stops it, for 1 year each time"
    assert found["Notice against renewal"].startswith("90 days before the end, so by ")
    assert found["Ending it without a reason"] == "any side may, with 60 days of notice"
    assert found["Passing it on"] == "only with consent, for every side"
    assert found["Exclusive"] == "somebody gets an exclusive right or role"
    assert found["Ban on competing"] == "binds the Customer, for 2 years after the end"
    assert (
        found["Right to inspect"]
        == "records, for the Licensor, with 10 days of notice, once a year"
    )
    assert "consequential" in found["Losses that cannot be claimed"]
    assert "Governing law" not in summary.not_found


def test_missing_key_facts_are_named():
    summary = summarize(extract("The Buyer shall pay £500.", locale="en-GB"))
    assert {"Governing law", "When it ends"} <= set(summary.not_found)


def test_review_points_are_shown_whole_with_a_warning():
    result = extract(KEY_FACTS + "2.7 The Customer shall follow Schedule 4.\n", locale="en-GB")
    summary = summarize(result)
    section = summary.section("Worth a closer look")
    expected = review(result).points
    assert [line.source for line in section.lines] == list(expected)
    assert "no legal advice" in section.note
    text = " ".join(summary.to_text(width=60).split())
    for point in expected:
        assert f"{point.title} {' '.join(point.why.split())}" in text


def test_drafting_faults_that_a_review_leaves_out_stay():
    text = KEY_FACTS + '2.7 "Widget" means a small part.\n'
    result = extract(text, locale="en-GB")
    shown = {
        line.source.id
        for s in summarize(result).sections
        for line in s.lines
        if s.title == "Drafting that may be wrong"
    }
    unused = {e.id for e in result.of_kind("finding") if e.value.fault == "unused_term"}
    assert unused
    assert unused <= shown


def test_no_review_without_the_kinds_it_reads():
    # With clauses not looked for, a review would call them missing.
    result = extract(KEY_FACTS, locale="en-GB", kinds=["finding", "party", "deadline"])
    assert summarize(result).section("Worth a closer look") is None


TERM = """Consulting Agreement

This Consulting Agreement is made on 1 March 2027 between Alder Ltd (the "Company") and Birch Ltd
(the "Consultant").

1. Term
1.1 This Agreement begins on 1 March 2027 and continues until 31 May 2028.
1.2 The Company may renew this Agreement for additional periods of six (6) months by giving
written notice to the Consultant at least thirty (30) days before the end of the current term.
1.3 The Company may terminate this Agreement for any reason upon thirty (30) days written notice.

2. General
2.1 The Consultant shall not assign this Agreement without the consent of the Company.
2.2 The Company may assign this Agreement without consent.
2.3 In no event shall the Consultant be liable for any indirect or consequential damages.
"""


def glance(text):
    return summarize(extract(text, locale="en-GB")).section("At a glance").lines


def test_a_rule_for_one_side_says_which():
    texts = [line.text for line in glance(TERM)]
    assert "Ending it without a reason: the Company may, with 30 days of notice" in texts
    assert "Passing it on: only with consent, for the Consultant" in texts
    assert "Passing it on: allowed, for the Company" in texts


def test_neither_nor_names_both():
    text = TERM.replace("The Consultant shall not", "Neither the Company nor the Consultant shall")
    texts = [line.text for line in glance(text)]
    assert "Passing it on: only with consent, for the Company and the Consultant" in texts


def test_notice_to_renew_is_told_from_notice_against_it():
    texts = [line.text for line in glance(TERM)]
    assert (
        "Notice to renew: 30 days before the end, so by 1 May 2028 (check how it is given)" in texts
    )
    text = TERM.replace("The Company may renew this Agreement", "This Agreement shall renew itself")
    assert not any(line.text.startswith("Notice to renew") for line in glance(text))


def test_the_contracts_own_words_stand_below_the_term():
    end = next(line for line in glance(TERM) if line.text.startswith("Ends: "))
    assert end.quote == "This Agreement begins on 1 March 2027 and continues until 31 May 2028."
    shown = summarize(extract(TERM, locale="en-GB")).to_text(width=60)
    assert "“This Agreement begins on 1 March 2027" in shown
    quotes = [line.quote for line in glance(TERM) if line.quote]
    assert len(quotes) == len(set(quotes))


def test_a_long_sentence_is_quoted_around_what_matters():
    long = "subject to the other terms of this Agreement and to every schedule, " * 6
    text = TERM.replace("and continues until 31 May", f"and, {long}continues until 31 May")
    end = next(line for line in glance(text) if line.text.startswith("Ends: "))
    assert len(end.quote) < 240
    assert end.quote.startswith("…")
    assert "31 May 2028" in end.quote


def test_an_end_before_the_contract_is_doubted():
    lines = [line.text for line in glance(TERM.replace("31 May 2028", "31 May 2025"))]
    assert "Ends: 31 May 2025 (but the contract is dated 1 March 2027, so check this)" in lines
    assert "Notice to renew: 30 days before the end" in lines


def test_a_role_is_no_party_of_its_own():
    text = (
        'This Agreement is made on 1 March 2027 between Alder Ltd ("Client") and Birch Ltd '
        '("Contractor").\n\nCLIENT: ______\nCONTRACTOR: ______\n'
    )
    parties = [line.text for line in summarize(extract(text)).section("Parties").lines]
    assert parties == ["Alder Ltd (Client)", "Birch Ltd (Contractor)"]


def test_insurance_ownership_and_the_rights_after_it():
    text = TERM + (
        "\n3. More\n"
        "3.1 The Consultant shall maintain commercial general liability insurance and shall name "
        "the Company as an additional insured.\n"
        "3.2 The Consultant hereby assigns to the Company all right, title and interest in the "
        "Inventions, including all intellectual property rights.\n"
        "3.3 The Company shall have a right of first refusal to buy the Shares.\n"
        "3.4 The Consultant shall not solicit any employee of the Company for a period of two (2) "
        "years after the termination of this Agreement.\n"
        "3.5 The Consultant warrants that the Goods will be free from defects for a warranty "
        "period of twelve (12) months.\n"
    )
    texts = [line.text for line in glance(text)]
    assert "Insurance to hold: general liability, for Consultant" in texts
    assert "Rights in what is made: handed over by this contract" in texts
    assert "First in line: a right of first refusal" in texts
    assert "Ban on winning over staff: binds the Consultant, for 2 years after the end" in texts
    assert "Warranty lasts: 12 months" in texts


def test_a_promise_not_to_dispute_rights():
    text = TERM + (
        "\n3. More\n3.1 The Consultant shall not contest the validity of the Trademarks.\n"
    )
    texts = [line.text for line in glance(text)]
    assert "Claims and disputes: not to dispute somebody's rights, binds the Consultant" in texts
