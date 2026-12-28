# SPDX-License-Identifier: MIT
from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext.graph.amend_read import (
    Instruction,
    dates_in,
    join_label,
    labels_in,
    normal_label,
    read_amendment,
    read_amendments,
)
from tests.clock import check_growth, least_seconds

from . import score_amendments

UK = """DEED OF VARIATION

THIS DEED is made on 3 March 2021 between Alpha Limited ("Supplier") and Beta plc ("Customer").

This Deed amends the Services Agreement dated 1 June 2019 between the parties.

The parties agree as follows:

{}

In all other respects the Agreement shall continue in full force and effect.
"""
US = """FIRST AMENDMENT TO SUPPLY AGREEMENT

This First Amendment (this "Amendment") is entered into as of May 5, 2020 (the "Amendment Date")
by and between Alpha, Inc. ("Seller") and Beta LLC ("Buyer").

WHEREAS, the parties entered into that certain Supply Agreement dated as of January 2, 2018
(the "Agreement"); and

WHEREAS, the parties wish to amend Section 99 of the Agreement.

NOW, THEREFORE, the parties agree as follows:

{}

Except as expressly amended hereby, the Agreement remains in full force and effect.

IN WITNESS WHEREOF, the parties have signed this Amendment.
"""


def brief(text: str, i: Instruction) -> tuple[str | None, ...]:
    old, new, anchor = (text[slice(*r)] if r else None for r in (i.old, i.new, i.anchor))
    return i.op, i.target, old, new or anchor


def read(form: str, body: str) -> list[tuple[str | None, ...]]:
    text = form.format(body)
    found = read_amendment(text)
    for i in found.instructions:
        assert 0 <= i.confidence <= 1
        assert i.rule
        for r in (i.range, i.old, i.new, i.anchor):
            assert r is None or 0 <= r[0] < r[1] <= len(text)
    return [brief(text, i) for i in found.instructions]


@pytest.mark.parametrize("form", [UK, US])
@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        (
            '1. Section 4.2 is hereby deleted and replaced with the following:\n\n"4.2 Pay now."',
            [("replace_clause", "4.2", None, "4.2 Pay now.")],
        ),
        (
            "1. Clause 5.1 shall be deleted and replaced with the following:\n\n“5.1 Pay now.”\n\n"
            "2. Clause 7 shall be deleted.",
            [("replace_clause", "5.1", None, "5.1 Pay now."), ("delete_clause", "7", None, None)],
        ),
        (
            "1. Section 8.1 is amended and restated in its entirety to read as follows:\n\n"
            "8.1 Term. This Agreement continues until 2030.\n\n2. Section 9 is deleted.",
            [
                ("replace_clause", "8.1", None, "8.1 Term. This Agreement continues until 2030."),
                ("delete_clause", "9", None, None),
            ],
        ),
        (
            '1. In clause 5.1, the words "30 days" shall be deleted and replaced with "45 days".',
            [("replace_text", "5.1", "30 days", "45 days")],
        ),
        (
            "1. In clause 5.1(a), the words 'the Supplier's agents' shall be substituted for the "
            "words 'the Supplier'.",
            [("replace_text", "5.1(a)", "the Supplier", "the Supplier's agents")],
        ),
        (
            '1. In clause 5, for "ten" substitute "twenty".',
            [("replace_text", "5", "ten", "twenty")],
        ),
        (
            "1. Clauses 6, 7.2 and 8 shall be deleted in their entirety.",
            [("delete_clause", label, None, None) for label in ("6", "7.2", "8")],
        ),
        (
            '1. Section 3.2 is amended as follows:\n(a) by replacing "A" with "B";\n'
            '(b) by deleting the words "or not"; and\n'
            '(c) by adding the following at the end: "New text here."',
            [
                ("replace_text", "3.2", "A", "B"),
                ("delete_text", "3.2", "or not", None),
                ("append_text", "3.2", None, "New text here."),
            ],
        ),
        (
            '1. The following new Section 2.5 is hereby added:\n\n"2.5 Records. Keep them."',
            [("insert_clause", "2.5", None, "2.5 Records. Keep them.")],
        ),
        (
            '1. The definition of "Term" in Section 1.1 is replaced with the following: '
            '"Term" means five years.',
            [("replace_definition", "1.1", None, '"Term" means five years.')],
        ),
        (
            "1. Clause 4 shall be varied so that the Supplier may invoice monthly.",
            [("other", "4", None, None)],
        ),
        (
            '1. Section 10 currently reads as follows: "Old words." '
            'Section 10 is hereby amended to read as follows: "New words."',
            [("replace_clause", "10", "Old words.", "New words.")],
        ),
    ],
)
def test_instructions(form: str, body: str, wanted: list[tuple[str | None, ...]]) -> None:
    assert read(form, body) == wanted


def flat(form: str, body: str) -> str:
    """Give the same amendment as a text that has lost its line breaks."""
    return " ".join(form.format(body).split())


# Each group holds one drafting pattern in several phrasings.
PATTERNS: dict[str, list[tuple[str, list[tuple[str | None, ...]]]]] = {
    "substitution": [
        (
            '1. Clause 4 shall be amended by the substitution for "ten" of "six".',
            [("replace_text", "4", "ten", "six")],
        ),
        (
            '1. By the substitution of "six" for "ten" in clause 4.',
            [("replace_text", "4", "ten", "six")],
        ),
        (
            '1. The word "ten" in Section 4 is hereby deleted and "six" is inserted in its place.',
            [("replace_text", "4", "ten", "six")],
        ),
        (
            '1. Section 4 is amended by striking "ten" and inserting in lieu thereof "six".',
            [("replace_text", "4", "ten", "six")],
        ),
    ],
    "from old to new": [
        (
            "1. Section 4 is amended by changing the Price from $100 to $90.",
            [("replace_text", "4", "$100", "$90")],
        ),
        (
            "1. Clause 4 is varied by increasing the deposit from £500 to £600.",
            [("replace_text", "4", "£500", "£600")],
        ),
        (
            "1. The Royalty Rate set forth in Section 5.1 shall be reduced from 8% to 6%.",
            [("replace_text", "5.1", "8%", "6%")],
        ),
    ],
    "words between words": [
        (
            '1. Section 4 is amended by inserting "promptly" between the words "shall" and "pay".',
            [("insert_text", "4", None, "promptly")],
        ),
        (
            '1. In clause 4, insert the word "promptly" between "shall" and "pay".',
            [("insert_text", "4", None, "promptly")],
        ),
        (
            '1. The word "promptly" is inserted between the words "shall" and "pay" in clause 4.',
            [("insert_text", "4", None, "promptly")],
        ),
    ],
    "ranges and lists": [
        (
            "1. Sections 5.01 through 5.03 are hereby deleted.",
            [("delete_clause", f"5.0{n}", None, None) for n in (1, 2, 3)],
        ),
        (
            "1. Clauses 5.1 to 5.3 shall be deleted.",
            [("delete_clause", f"5.{n}", None, None) for n in (1, 2, 3)],
        ),
        (
            "1. Sections 5.1 (Price) and 5.2 (Tax) are hereby deleted in their entirety.",
            [("delete_clause", "5.1", None, None), ("delete_clause", "5.2", None, None)],
        ),
    ],
    "part of a clause named from inside": [
        (
            "1. Clause (y) of the proviso to Section 6.04(c) is hereby deleted.",
            [("delete_clause", "6.04(c)(y)", None, None)],
        ),
        (
            "1. Paragraph (b) of clause 6.4 shall be deleted.",
            [("delete_clause", "6.4(b)", None, None)],
        ),
        (
            "1. Paragraph 3 of Part 2 of Schedule 4 shall be deleted.",
            [("delete_clause", "Schedule 4 > 2 > 3", None, None)],
        ),
    ],
    "label before a colon": [
        (
            '1. Section 1.4: Delete "ten" and insert "six".',
            [("replace_text", "1.4", "ten", "six")],
        ),
        (
            "1. Section 3.3: Delete in its entirety.",
            [("delete_clause", "3.3", None, None)],
        ),
        (
            "1. Exhibit A: Replace with the attached Exhibit A.",
            [("replace_clause", "Exhibit A", None, None)],
        ),
        (
            '1. Clause 6.2: replace "ten" with "six".',
            [("replace_text", "6.2", "ten", "six")],
        ),
    ],
    "ordinal words as numbers": [
        (
            "FIRST: Section 4 is hereby deleted.\n\nSECOND: Section 6 is hereby deleted.",
            [("delete_clause", "4", None, None), ("delete_clause", "6", None, None)],
        ),
        (
            "First. Clause 4 shall be deleted.\n\nSecond. Clause 6 shall be deleted.",
            [("delete_clause", "4", None, None), ("delete_clause", "6", None, None)],
        ),
        (
            'FIRST: Section 4 shall read: "4. Pay."\n\nSECOND: Section 6 is hereby deleted.',
            [("replace_clause", "4", None, "4. Pay."), ("delete_clause", "6", None, None)],
        ),
    ],
    "deleted and the following inserted": [
        (
            "1. Section 4 is hereby deleted and the following inserted in lieu thereof: "
            '"4. Pay at once."',
            [("replace_clause", "4", None, "4. Pay at once.")],
        ),
        (
            '1. Clause 4 shall be deleted and the following clause substituted: "4. Pay at once."',
            [("replace_clause", "4", None, "4. Pay at once.")],
        ),
        (
            "1. The Agreement is amended by deleting Section 4 in its entirety and inserting the "
            'following in lieu thereof: "4. Pay at once."',
            [("replace_clause", "4", None, "4. Pay at once.")],
        ),
    ],
    "the amendment's own headings": [
        (
            "Article 1\nArticle 5 of the Agreement is cancelled.\n\n"
            "Article 2\nArticle 9 of the Agreement is cancelled.",
            [("delete_clause", "5", None, None), ("delete_clause", "9", None, None)],
        ),
        (
            "Section 1. Amendment of Section 4. Section 4 is hereby deleted.",
            [("delete_clause", "4", None, None)],
        ),
        (
            '1. Clause 4 - Fees. In clause 4, "ten" shall be replaced by "six".',
            [("replace_text", "4", "ten", "six")],
        ),
    ],
    "a date named after the amendment": [
        (
            "1. Effective on the Amendment No. 4 Effective Date, Section 6.1 is hereby deleted.",
            [("delete_clause", "6.1", None, None)],
        ),
        (
            '1. As of the Amendment No. 4 Date, Section 6.1 is amended to read "6.1 Pay."',
            [("replace_clause", "6.1", None, "6.1 Pay.")],
        ),
        (
            "1. With effect from the Amendment No. 4 Effective Date, clause 6.1 shall be deleted.",
            [("delete_clause", "6.1", None, None)],
        ),
    ],
    "a change in words only": [
        (
            "1. The parties agree that the Initial Term under Section 10.1 is extended through "
            "July 31, 2021.",
            [("other", "10.1", None, None)],
        ),
        (
            "1. Section 3 is hereby amended to provide for two deliveries each year.",
            [("other", "3", None, None)],
        ),
        (
            '1. The definition of "Territory" in Section 1.2 is hereby amended to include Canada.',
            [("other", "1.2", None, None)],
        ),
    ],
}


@pytest.mark.parametrize("form", [UK, US])
@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        pytest.param(*case, id=f"{name}-{n}")
        for name, x in PATTERNS.items()
        for n, case in enumerate(x)
    ],
)
def test_drafting_patterns(form: str, body: str, wanted: list[tuple[str | None, ...]]) -> None:
    assert read(form, body) == wanted
    text = flat(form, body)
    assert [brief(text, i) for i in read_amendment(text).instructions] == wanted


@pytest.mark.parametrize(
    "text",
    [
        "LEASE\n\n1. Changes. Any amendment to this Lease must be in writing. If Schedule 1 is "
        "amended, the new Schedule 1 shall replace the old one.\n\n2. Term. Five years.",
        "SERVICES AGREEMENT\n\n1. Data. The Supplier shall delete all data on termination.\n\n"
        "2. Severance. An invalid provision shall be deemed deleted.",
        "LOAN AGREEMENT\n\n1. The parties shall execute an amendment to this Agreement to confirm "
        "the Start Date, and Section 2 shall be amended accordingly.\n\n2. The Start Date is open.",
        "SUPPLY AGREEMENT\n\n1. Section 3 may be amended by notice.\n\n2. The Buyer shall pay.\n\n"
        "3. An address may be changed by notice.",
    ],
)
def test_an_ordinary_contract_has_no_instructions(text: str) -> None:
    assert read_amendment(text).instructions == ()


@pytest.mark.parametrize(
    "opening",
    [
        "Dear Sirs\n\nServices Agreement dated 1 June 2019\n\nWe write to confirm our agreement to "
        "amend the Services Agreement as follows:",
        "Ladies and Gentlemen:\n\nThis letter sets forth our agreement with respect to certain "
        "changes to the License Agreement dated June 1, 2010. We hereby agree as follows:",
        "THIS DEED is made on 3 March 2021 between A Limited and B Limited and varies the Lease "
        "dated 1 June 2019.\n\nThe parties agree as follows:",
    ],
)
def test_an_amendment_without_a_title(opening: str) -> None:
    text = f"{opening}\n\n1. the following shall be inserted as a new clause 21.5:\n\n" + (
        '"21.5 The Borrower shall supply its budget."\n\n2. clause 6 shall be deleted.'
    )
    assert [brief(text, i) for i in read_amendment(text).instructions] == [
        ("insert_clause", "21.5", None, "21.5 The Borrower shall supply its budget."),
        ("delete_clause", "6", None, None),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "AMENDED AND RESTATED SUPPLY AGREEMENT\n\nThis Amended and Restated Supply Agreement "
        "amends and restates in its entirety the Supply Agreement dated May 1, 2015.\n\n"
        "1. Section 4 shall be deleted if the Buyer asks.\n\n2. The Seller shall deliver.",
        "AMENDED & RESTATED LOAN AGREEMENT\n\nThe parties wish to amend and restate the Loan "
        "Agreement dated 1 May 2015 as set out here.\n\n1. The Lender shall lend.",
    ],
)
def test_a_restated_agreement_is_one_change(text: str) -> None:
    assert [i.op for i in read_amendment(text).instructions] == ["restate_agreement"]


def test_running_headers_are_not_part_of_the_wording() -> None:
    footer = "Source: Example Corp., 10-Q, 5/5/2020"
    body = (
        '1. Section 4 is hereby amended to read as follows:\n\n"4. Pay at once.\n\n'
        f'{footer}\n\nPay in dollars."\n\n{footer}\n\n2. Section 5 is hereby deleted.\n\n{footer}'
    )
    text = US.format(body)
    made = read_amendment(text).instructions
    assert [(i.op, i.target) for i in made] == [("replace_clause", "4"), ("delete_clause", "5")]


@pytest.mark.parametrize(
    "piece", [" ", "\n", " \n", "\t", ". ", "“ ", "(a) ", "Section 5, ", "a, "]
)
def test_time_does_not_explode_on_repeated_marks(piece: str) -> None:
    def took(characters: int) -> float:
        text = US.format("1. Section 4 is hereby deleted." + piece * (characters // len(piece)))
        return least_seconds(lambda: read_amendments(text), 1)

    # A slow machine is no fault. Four times the text may take four times as long, not sixteen.
    taken = took(100_000)
    assert taken < 3 or taken < 8 * took(25_000)


@pytest.mark.parametrize(
    ("body", "position", "anchor"),
    [
        ('1. In clause 9, after "the Fee" insert "and VAT".', "after text", "the Fee"),
        ('1. In clause 9, insert "and VAT" before the words "at once".', "before text", "at once"),
        (
            '1. In clause 9, after the words "the Fee" there shall be inserted "and VAT".',
            "after text",
            "the Fee",
        ),
    ],
)
def test_words_next_to_other_words(body: str, position: str, anchor: str) -> None:
    text = UK.format(body)
    (i,) = read_amendment(text).instructions
    assert (i.op, i.target, i.position) == ("insert_text", "9", position)
    assert i.anchor
    assert i.new
    assert text[slice(*i.anchor)] == anchor
    assert text[slice(*i.new)] == "and VAT"


def test_place_of_a_new_clause() -> None:
    text = UK.format("1. A new clause 5A shall be inserted after clause 5:\n\n5A. Audit\n\nYes.")
    (i,) = read_amendment(text).instructions
    assert (i.op, i.target, i.position) == ("insert_clause", "5A", "after 5")


def test_everywhere() -> None:
    text = US.format('1. All references to "Old Co" in the Agreement are replaced with "New Co".')
    (i,) = read_amendment(text).instructions
    assert i.everywhere
    assert i.target is None


def test_wording_in_an_attachment() -> None:
    text = US.format("1. Exhibit A is deleted and replaced with Exhibit A attached hereto.")
    (i,) = read_amendment(text).instructions
    assert (i.op, i.target, i.new, i.attached) == ("replace_clause", "Exhibit A", None, True)


def test_what_the_amendment_says_about_itself() -> None:
    text = US.format("1. Section 9 is deleted.")
    found = read_amendment(text)
    assert (found.base_title, found.base_date) == ("Supply Agreement", "2018-01-02")
    assert found.effective_date == "2020-05-05"
    assert found.base_range
    assert "Supply Agreement" in text[slice(*found.base_range)]
    assert found.keeps_rest
    assert text[slice(*found.keeps_rest)].startswith("Except as expressly amended")
    assert {"Alpha, Inc.", "Beta LLC", "Seller", "Buyer"} <= set(found.parties)


def test_a_recital_is_not_an_instruction() -> None:
    assert [
        i.target for i in read_amendment(US.format("1. Section 9 is deleted.")).instructions
    ] == ["9"]


@pytest.mark.parametrize("text", ["", " \n", "Hello.", "“", "1. Section", "The lease ended."])
def test_nothing_to_read(text: str) -> None:
    assert read_amendment(text).instructions == ()
    assert len(read_amendments(text)) <= 1


def test_labels_and_dates() -> None:
    assert normal_label("5.1 (b)") == normal_label("5.1. b)") == "5.1(b)"
    assert join_label("5.1", "(b)") == "5.1(b)"
    assert labels_in("subject to Sections 3.1 and 3.2(a)") == ("3.1", "3.2(a)")
    assert labels_in("no clause here") == ()
    assert dates_in("on 1 June 2019 and July 4, 2020") == {"2019-06-01", "2020-07-04"}


# skip-audit: issue=https://github.com/5pence5/lexpredict-lexnlp_fixed/pull/38 expires=2027-06-30
@pytest.mark.skipif(
    not (Path(__file__).parent / "gold_amendments" / "labels.json").exists(),
    reason="the real amendments name people, so they are not published: run restore.py first",
)
def test_scores_on_real_amendments_do_not_fall() -> None:
    found = wanted = right = 0
    for record, text in score_amendments.load("dev"):
        quotes = score_amendments.place_quotes(record, text)
        got = [i for a in read_amendments(text) for i in a.instructions]
        wanted += len(quotes)
        found += len(got)
        right += sum(any(score_amendments.overlap(q, i.range) for i in got) for q in quotes)
    assert right / wanted > 0.9
    assert found < wanted * 1.1


_BITS = st.sampled_from(
    [
        *('"', "“", "”", "'", "\n\n", "1. ", "(a) ", "word ", ". ", "; "),
        *("Section 5 ", "clause 2.1 ", "Exhibit A ", "insert ", "after "),
        *("is deleted ", "and replaced with ", "the following: "),
    ]
)


@given(st.lists(_BITS, max_size=60).map("".join))
@settings(max_examples=300, deadline=None)
def test_any_text_gives_ranges_inside_it(text: str) -> None:
    for form in ("{}", UK):
        read(form, text.replace("{", "").replace("}", ""))


@pytest.mark.parametrize(
    "body",
    [
        "Clause 2 (other than clause 2.1) is deleted.",
        "All of clause 2 except clause 2.1 is deleted.",
        "Clause 2.2 is deleted except for the first sentence.",
        "Clause 2.1 is deleted if the Customer fails to pay by 1 May 2021.",
        "If the Customer defaults, clause 2.1 is deleted.",
        "Upon receipt of £10,000, clause 2.1 shall be deleted.",
        "Subject to payment of £10,000, clause 2.1 is deleted.",
        "Clause 2.1 is deleted subject to closing.",
        "Clause 2.1 is deleted upon approval.",
        "Clause 2.1 is deleted following written consent.",
        "Clause 2.1 is deleted upon the Buyer's prior written approval.",
        "Clause 2.1 is deleted when the Buyer gives notice.",
        "Clause 2.1 is deleted after the completion of the sale.",
        "Clause 2.1 is deleted once both parties consent.",
        "Clause 2.1 is deleted contingent on the sale.",
        "Clause 2.1 is deleted subject to the terms of clause 4.",
        "Clause 2.2 is deleted for the period from 1 May 2021 to 1 July 2021.",
        "Clause 2.2 is deleted in respect of invoices issued after 1 May 2021.",
        "For the purposes of the Berlin site, clause 2.1 is deleted.",
        'Clause 2.1 is amended by deleting everything after "30 days".',
        'The words after "Fee" in clause 2.1 are deleted.',
        'Clause 2.1 is amended by replacing all words before "The Buyer" with "Pay."',
        'Clause 2.2 is amended by deleting the words "Invoices" through "resolution".',
        'Clause 2.2 is amended by deleting the words from "Invoices" to "resolution".',
        'In clause 2.2, replace the words beginning with "All" and ending with "due" with "A".',
        'In clause 2.1, the words "Fee" and "tax" are replaced with "Charge".',
        "Clause 2.1 and the last sentence of clause 2.2 are deleted.",
        "The first sentence of clause 2.1 and clause 2.2 are deleted.",
        "Clause 2.1 is amended by deleting the first sentence and the last sentence.",
        "All references to clause 2.2 are deleted.",
        "Clause 2.1 of the Loan Agreement dated 1 May 2018 is deleted.",
        "Clause 2.2 is moved to follow clause 4.1.",
        "Clause 2.1 is reinstated.",
    ],
)
def test_a_change_that_is_limited_or_unclear_is_left_to_a_person(body):
    found = read(UK, f"1. {body}")
    assert found
    assert {op for op, *_ in found} == {"other"}


@pytest.mark.parametrize(
    "body",
    [
        "Neither clause 2.1 nor clause 2.2 is deleted.",
        "No part of clause 2.1 is deleted.",
        "Clause 2.1 is in no way amended or deleted.",
    ],
)
def test_a_denied_change_is_no_change(body):
    assert read(UK, f"1. {body}") == []


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('In clause 2.1, "Fee" is replaced with "Charge" and "tax" is replaced with "VAT".',
         [("replace_text", "2.1", "Fee", "Charge"), ("replace_text", "2.1", "tax", "VAT")]),
        ('In clause 2.1, replace "Fee" by "Charge" and "tax" by "VAT".',
         [("replace_text", "2.1", "Fee", "Charge"), ("replace_text", "2.1", "tax", "VAT")]),
        ('In clause 2.1, "a" is replaced with "b", and in clause 4.1, "c" is replaced with "d".',
         [("replace_text", "2.1", "a", "b"), ("replace_text", "4.1", "c", "d")]),
        ('In clause 2.2, "4%" is replaced with "5%" and "30 days" is deleted.',
         [("replace_text", "2.2", "4%", "5%"), ("delete_text", "2.2", "30 days", None)]),
        ('In clause 2.1, insert "monthly" after "Fee" and insert "all" before "tax".',
         [("insert_text", "2.1", None, "monthly"), ("insert_text", "2.1", None, "all")]),
        ('Clause 2.2 is amended by deleting "It is fixed." and adding "Cap." at the end.',
         [("delete_text", "2.2", "It is fixed.", None), ("append_text", "2.2", None, "Cap.")]),
        ('For "30 days" in clause 4.1 substitute "60 days".',
         [("replace_text", "4.1", "30 days", "60 days")]),
        ("Clause 2.1 of the Services Agreement is deleted.",
         [("delete_clause", "2.1", None, None)]),
    ],
)  # fmt: skip
def test_each_change_in_a_sentence_is_read(body, expected):
    assert read(UK, f"1. {body}") == expected


def test_fewer_new_clauses_than_old_ones_delete_the_rest():
    body = '1. Clauses 2.1, 2.2 and 2.3 are deleted and replaced with:\n\n"2.1 One.\n\n2.2 Two."'
    assert read(UK, body) == [
        ("replace_clause", "2.1", None, "2.1 One."),
        ("replace_clause", "2.2", None, "2.2 Two."),
        ("delete_clause", "2.3", None, None),
    ]


@pytest.mark.parametrize(
    "closing",
    [
        "This Deed is governed by English law.",
        "Governing law. This Deed is governed by English law.",
        "The Agreement otherwise remains in full force and effect.",
        "The parties have signed this Deed on the date above.",
    ],
)
def test_the_amendments_own_last_words_are_not_contract_text(closing):
    body = f"1. Clause 2.1 is replaced with the following:\n\n2.1 Pay.\n\n{closing}"
    assert read(UK, body) == [("replace_clause", "2.1", None, "2.1 Pay.")]


def test_an_instruction_can_have_its_own_date():
    for body in (
        "Clause 2.2 is deleted effective 1 January 2030.",
        "Clause 2.2 of the Agreement is deleted effective 1 January 2030.",
        "With effect from 1 January 2030, clause 2.2 is deleted.",
    ):
        (found,) = read_amendment(UK.format(f"1. {body}")).instructions
        assert (found.op, found.effective) == ("delete_clause", "2030-01-01")


def test_a_titled_amendment_can_contain_just_one_change_to_a_definition():
    line = '1. The definition of "Bankrupt" is hereby deleted.'
    (found,) = read_amendment("AMENDMENT\n\n" + line).instructions
    assert (found.op, found.term) == ("delete_text", "Bankrupt")
    assert not read_amendment("LEASE\n\n" + line).instructions
    denied = line.replace("hereby", "not hereby")
    assert not read_amendment("AMENDMENT\n\n" + denied).instructions


def test_a_condition_on_an_edit_and_one_within_the_new_words_are_different():
    text = 'AMENDMENT\n\n1. The definition of "Fee" is hereby deleted upon approval.'
    (pending,) = read_amendment(text).instructions
    assert pending.op == "other"
    assert pending.rule == "qualified_change"
    body = '1. In clause 2.1 the words "on demand" are replaced by "upon approval".'
    assert read(UK, body) == [("replace_text", "2.1", "on demand", "upon approval")]


def test_a_date_in_the_new_wording_is_not_the_day_of_the_change():
    body = '1. Clause 2.2 is replaced by "2.2 This Agreement is effective 1 January 2030."'
    (found,) = read_amendment(UK.format(body)).instructions
    assert (found.op, found.effective) == ("replace_clause", None)


def test_renumbering_the_rest_is_reported():
    found = read(
        UK, "1. Clause 2.1 is deleted and the remaining clauses are renumbered accordingly."
    )
    assert [op for op, *_ in found] == ["delete_clause", "other"]


@pytest.mark.parametrize(
    ("said", "date"),
    [
        ("and takes effect on 1 January 2022", "2022-01-01"),
        ("and shall take effect from 1 January 2022", "2022-01-01"),
        ("and comes into force on 1 January 2022", "2022-01-01"),
        ("with effect from 1 January 2022", "2022-01-01"),
        ("and takes effect 30 days after signature", None),
        ("", "2021-03-03"),
    ],
)
def test_the_day_it_takes_effect_is_not_the_day_it_is_made(said, date):
    text = (
        f"AMENDMENT NO. 1\n\nThis Amendment is made on 3 March 2021 {said}. It amends the "
        "Services Agreement dated 1 June 2019.\n\nThe parties agree as follows:\n\n"
        "1. Clause 2.1 is deleted.\n"
    )
    assert read_amendment(text).effective_date == date


def test_an_addition_that_names_no_number_does_not_crash() -> None:
    found = read_amendment("This Amendment hereby add section in r entitled \u201cSe\u201d")
    assert [i.op for i in found.instructions] == ["other"]


@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        (  # the next instruction stands on the same line
            "1.01 The following definition is added to Section 1: \u201cNet Debt\u201d means all "
            "debt less cash. 2.02 Section 9 is hereby deleted and replaced with: "
            "\u201c9. Fees. None.\u201d",
            [
                ("add_definition", "1", None, "\u201cNet Debt\u201d means all debt less cash."),
                ("replace_clause", "9", None, "9. Fees. None."),
            ],
        ),
        (  # the amendment's own headings and closing parts
            "A. The following definitions are hereby added to Section 1:\n"
            "\u201cNet Debt\u201d means all debt less cash.\n"
            "     2.02 Amendment to Section 9. Fees.\n"
            "     Effective today, Section 9 of the Agreement is hereby deleted in its entirety "
            "and replaced with the following:\n"
            "     \u201c9. Fees. None.\u201d\n"
            "ARTICLE III\nConditions Precedent\n"
            "     The effectiveness of this Amendment is subject to payment.",
            [
                ("add_definition", "1", None, "\u201cNet Debt\u201d means all debt less cash."),
                ("replace_clause", "9", None, "9. Fees. None."),
            ],
        ),
        (  # a number that has run into the word after it
            "Section 1 is hereby amended by:\n\n1.1deleting the definition of "
            "\u201cOld Rate\u201d;\n\n"
            "1.2adding the following definition: \u201cNew Rate\u201d means five percent.\n\n"
            "1.3deleting the definition of \u201cCap\u201d in its entirety and replacing it with "
            "the following:\n\n\u201cCap\u201d means ten.",
            [
                ("delete_text", "1", None, None),
                ("add_definition", "1", None, "\u201cNew Rate\u201d means five percent."),
                ("replace_definition", "1", None, "\u201cCap\u201d means ten."),
            ],
        ),
    ],
)
def test_new_wording_stops_where_the_next_instruction_starts(body, wanted):
    assert read(US, body) == wanted


def test_a_line_that_is_repeated_can_still_be_part_of_the_new_wording():
    terms = ("Late Fee", "Loan Paper", "Loan Side", "Owed Sums")
    lines = "\n\n".join(
        f"\u201c{t}\u201d means such term as defined in each of the Loan\n"
        "Agreement and the Side Letter."
        for t in terms
    )
    found = read(US, f"1. The following defined terms are added to Section 1:\n\n{lines}")
    assert [new for *_, new in found] == lines.split("\n\n")


@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        (
            'Section 8 is amended by deleting Section 8(c) in its entirety and substituting: "(c) '
            'Pay now."',
            [("replace_clause", "8(c)", None, "(c) Pay now.")],
        ),
        (
            "Section 8 is hereby amended by deleting Section 8(c) and Section 8(d).",
            [("delete_clause", "8(c)", None, None), ("delete_clause", "8(d)", None, None)],
        ),
        (
            'Section 8 is hereby amended by adding the words "or fax" at the end of Section 8(c).',
            [("append_text", "8(c)", None, "or fax")],
        ),
        (
            'Exhibit C is hereby amended by (i) replacing "10" with "20" in Item 2 and (ii) '
            'replacing Item 4 with the following: "4. None."',
            [
                ("replace_text", "Exhibit C > 2", "10", "20"),
                ("replace_clause", "Exhibit C > 4", None, "4. None."),
            ],
        ),
        (  # another section, or only what is said about one, is not the section itself
            "Section 8 is hereby amended by deleting Section 9(c) in its entirety.",
            [("other", "8", None, None)],
        ),
        (
            "Section 8 is hereby amended by deleting all references to Section 8(c).",
            [("other", "8", None, None)],
        ),
    ],
)
def test_the_deepest_part_that_is_named_is_the_target(body, wanted):
    assert read(US, f"1. {body}") == wanted


@pytest.mark.parametrize(
    ("body", "op"),
    [
        (
            "Section 7(b) is hereby amended by deleting the fee grid contained therein and "
            "inserting the following in lieu thereof:\n\nYear 1: 5%",
            "replace_text",
        ),
        (
            'Clause (b) of the definition of "Rate" in Section 1.1 is hereby amended and restated '
            'as follows: "(b) five percent;"',
            "other",
        ),
        (
            'The first sentence of the definition of "Rate" in Section 1.1 is hereby replaced with '
            'the following: "Rate means five."',
            "other",
        ),
        (
            'The provisions of Section 2 under the heading "Rate Reset" are hereby deleted in '
            "their entirety.",
            "other",
        ),
    ],
)
def test_a_part_is_not_taken_for_the_whole(body, op):
    text = US.format(f"1. {body}")
    (found,) = read_amendment(text).instructions
    assert found.op == op
    assert op == "other" or found.unit  # the applier refuses a part it cannot find


@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        (
            'Section 4 is hereby amended by inserting "or email" after the words "by fax" and '
            'before the words "to the Seller".',
            [("insert_text", "4", None, "or email")],
        ),
        (
            'Section 4(c) is hereby amended by replacing the period at the end thereof with "; '
            'and".',
            [("replace_text", "4(c)", None, "; and")],
        ),
        (
            'Section 4 is hereby amended by (i) deleting the word "and" at the end of Section '
            '4(b), (ii) deleting the period at the end of 4(c) and substituting "; and" and '
            '(iii) adding the following new Section 4(d): "(d) by email."',
            [
                ("delete_text", "4(b)", "and", None),
                ("replace_text", "4(c)", None, "; and"),
                ("insert_clause", "4(d)", None, "(d) by email."),
            ],
        ),
        (
            'Section 4 is hereby amended to insert "May 1, 2031" in lieu of "June 1, 2030".',
            [("replace_text", "4", "June 1, 2030", "May 1, 2031")],
        ),
        (
            'Section 4 is amended, effective as of the "Start Date" as defined in the Merger Plan, '
            'to read as follows: "4. Pay by email."',
            [("replace_clause", "4", None, "4. Pay by email.")],
        ),
    ],
)
def test_a_clear_change_of_words_is_read(body, wanted):
    assert read(US, f"1. {body}") == wanted


def test_the_end_mark_that_goes_is_named():
    text = US.format('1. Section 4(c) is amended by replacing the period at the end with "; and".')
    (found,) = read_amendment(text).instructions
    assert (found.op, found.old, found.unit) == ("replace_text", None, "period at the end")


@pytest.mark.parametrize(
    "body",
    [
        "Exhibit F is deleted and the attached Exhibit F substituted.",
        "Exhibit F is hereby deleted in its entirety and Exhibit F attached hereto substituted in "
        "lieu thereof.",
    ],
)
def test_an_attached_replacement_is_not_a_deletion(body):
    (found,) = read_amendment(US.format(f"1. {body}")).instructions
    assert (found.op, found.target, found.attached) == ("replace_clause", "Exhibit F", True)


@pytest.mark.parametrize(
    "body",
    [
        "In Section 7.2, the words “twenty (20) are deleted and replaced by “ten (10)”.",
        "Section 7 is hereby amended: to delete the definition of “Old Rate” in its entirety.",
        "Section 8 is hereby deleted and replaced with the following: “(c) Notices go by post.”",
        "Section 9 shall be revised to delete the language highlighted below: Red hats are free.",
    ],
)
def test_a_sign_that_only_a_part_is_meant_leaves_the_clause_alone(body):
    found = read_amendment(US.format(f"1. {body}")).instructions
    assert not {i.op for i in found} & {"replace_clause", "delete_clause"}


@pytest.mark.parametrize(
    ("body", "target"),
    [
        ("Section 8 is hereby deleted and replaced with the word “Reserved”.", "8"),
        ("Section 8 is hereby deleted and replaced with the following: “(a) A cat. (b) A dog.”",
         "8"),
        ("Section 8(c) is hereby deleted and replaced with the following: “(c) A cat.”", "8(c)"),
    ],
)  # fmt: skip
def test_a_whole_clause_is_still_replaced(body, target):
    found = read_amendment(US.format(f"1. {body}")).instructions
    assert [(i.op, i.target) for i in found] == [("replace_clause", target)]


@pytest.mark.parametrize(
    "words",
    [
        "Section 5.1 is amended to replace all references to “Blue” with “Red”.",
        "Section 5.1 is amended by replacing each reference to “Blue” with “Red”.",
        "All references to “Blue” in Section 5.1 are replaced with references to “Red”.",
    ],
)
def test_replacing_every_reference_keeps_old_and_new_apart(words):
    text = US.format(f"1. {words}")
    (item,) = read_amendment(text).instructions
    assert (item.op, item.target) == ("replace_text", "5.1")
    assert item.old
    assert text[slice(*item.old)] == "Blue"
    assert item.new
    assert text[slice(*item.new)] == "Red"


def test_two_sections_that_each_name_the_contract_both_go():
    words = (
        "1. Section 7 of the Supply Agreement and Section 8 of the Supply Agreement are deleted."
    )
    items = read_amendment(US.format(words)).instructions
    assert [(i.op, i.target) for i in items] == [("delete_clause", "7"), ("delete_clause", "8")]


def _replacements(count: int) -> str:
    return "".join(
        f'{n}. Section {n}.1 is deleted and replaced with the following:\n\n"{n}.1 Pay."\n\n'
        for n in (1 + k % 90 for k in range(count))
    )


@pytest.mark.parametrize(
    "piece",
    ["“ ", "'a ", "Section 5, ", "is hereby amended ", "(a) ", " ", "\n", "replacements"],
)
def test_time_grows_with_the_length_of_an_amendment(piece: str) -> None:
    def text(size: int) -> str:
        if piece == "replacements":
            return _replacements(size // 78 + 1)
        return piece * (size // len(piece) + 1)

    check_growth(read_amendment, text, 40_000, repr(piece))


@pytest.mark.parametrize(
    "unit",
    [
        "Amendment to Agreement\n",
        '1. Clause 2.1 is replaced with the following: "Pay the Fee."\n\n',
        "clause 2.1 is deleted and ",
        '"a" is replaced with "b" and ',
    ],
)
def test_time_grows_with_the_length_of_several_amendments(unit: str) -> None:
    # Between 3000 and 5000 characters the cost takes a step, so the shorter text is past that.
    check_growth(
        read_amendments,
        lambda size: UK.format(unit * (size // len(unit) + 1)),
        30_000,
        repr(unit),
        times=6,
    )
