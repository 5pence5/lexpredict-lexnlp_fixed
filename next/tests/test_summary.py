from __future__ import annotations

from lexnext import extract, summarize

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
            assert line.source in result.extractions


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


def test_only_what_was_asked_for():
    # A subject that was not asked for is left out, and nothing breaks.
    summary = summarize(extract(TEXT, locale="en-GB", kinds=["money"]))
    assert [s.title for s in summary.sections] == ["Money"]
