"""Clauses and sentences from plain text and from documents with structure."""

from __future__ import annotations

import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext import Candidate, Document, Engine, ExtractorSpec, Registry
from lexnext.core.document import Block, Label
from lexnext.structure import outline, segments, sentences
from lexnext.structure.mentions import find_mentions
from lexnext.structure.numbering import outline_text
from lexnext.structure.plugin import register
from tests.clock import least_seconds

CONTRACT = """SERVICES AGREEMENT

1. Definitions
1.1 In this Agreement, "Fees" means the sums in Schedule 1.

2. Services
2.1 The Supplier shall:
(a) deliver the Services;
(b) keep records of
    all work done; and
(c) report to the Buyer.
2.2 Section 2.1 survives termination. Acme Inc. may waive it.

SCHEDULE 1
The Fees are £5,000.
"""


def shown(document: Document, spans) -> list[str]:
    return [" ".join(document.text[s.start : s.end].split()) for s in spans]


def test_outline_of_plain_text():
    document = Document(CONTRACT)
    result = outline(document)
    assert result.text == document.text
    labels = [b.label.full for b in result.blocks if b.label]
    assert labels == ["1", "1.1", "2", "2.1", "2.1(a)", "2.1(b)", "2.1(c)", "2.2", "Schedule 1"]
    place = CONTRACT.index("all work")
    trail = []
    block = result.block_at(place)
    while block is not None:
        trail.append(block.kind if block.label is None else block.label.full)
        block = result.block(block.parent) if block.parent else None
    assert trail == ["paragraph", "2.1(b)", "2.1", "2"]
    titles = [CONTRACT[b.start : b.end] for b in result.blocks_of("heading")]
    assert titles[:2] == ["Definitions", "Services"]


def test_outline_is_worked_out_once():
    document = Document(CONTRACT)
    assert outline(document) is outline(document)


def test_text_without_numbers_is_left_alone():
    document = Document("The Supplier shall pay within 5 days.")
    assert outline(document) is document


def test_a_readers_clauses_are_used_as_they_are():
    text = "1.\tThe Supplier shall pay."
    document = Document(text, blocks=[Block("p1", "clause", 0, len(text), label=Label("1.", "1"))])
    assert outline(document) is document
    assert shown(document, sentences(document)) == ["The Supplier shall pay."]


def test_a_readers_paragraphs_go_inside_the_clauses():
    first, second = "1. Fees. The Fees are due.", "2. Term. The term is a year."
    text = f"{first}\n{second}\n"
    start = len(first) + 1
    document = Document(
        text,
        blocks=[
            Block("a", "paragraph", 0, len(first)),
            Block("b", "paragraph", start, start + len(second)),
        ],
    )
    result = outline(document)
    assert [b.id for b in result.blocks_of("paragraph")] == ["a", "b"]
    parent = result.block("b").parent
    assert parent is not None
    assert result.block(parent).label.full == "2"


def test_numbers_in_tables_are_not_clauses():
    table = "1. Apples\n2. Pears\n3. Plums\n"
    text = table + "The parties agree."
    document = Document(text, blocks=[Block("t", "table", 0, len(table))])
    assert not outline(document).blocks_of("clause")


def test_a_table_of_contents_is_one_block():
    rows = "8.7 Severability 55\n8.8 Counterparts ..... 56\n8.9 Notices\t57\nARTICLE IX TERM  58\n"
    text = f"CONTENTS\n{rows}\n8.7 Severability. If any.\n8.8 Counterparts. Many.\n"
    result = outline(Document(text))
    (block,) = result.blocks_of("contents")
    assert text[block.start : block.end] == rows.strip()
    assert [b.start > block.end for b in result.blocks if b.label] == [True, True]


def test_contents_with_each_cell_on_its_own_line():
    rows = "".join(f"1.{n}\n\nTitle of it\n\n\xa0 {n + 3} \xa0\n\n" for n in range(1, 6))
    text = f"{rows}1.1 Duty. The Supplier shall deliver.\n\n1.2 Price. The Buyer shall pay."
    result = outline(Document(text))
    (block,) = result.blocks_of("contents")
    assert text[block.start : block.end].rstrip().endswith("8")
    assert [b.label.full for b in result.blocks_of("clause") if b.label] == ["1.1", "1.2"]


def test_page_numbers_between_clauses_are_not_contents():
    text = "\n\n".join(f"{n}. The Buyer shall pay sum {n} on time.\n\n{n}" for n in range(1, 7))
    found = [b.label.full for b in outline(Document(text)).blocks_of("clause") if b.label]
    assert found == ["1", "2", "3", "4", "5", "6"]


def test_a_list_inside_a_sentence_does_not_take_the_next_letter():
    text = (
        "1. Term.\n\n2. Pay.\n\n(a) Bonus. The Company shall pay the higher of (a) two times "
        "salary and (b) one million dollars.\n\n(b) Notice. The Company shall give notice."
    )
    found = [b.label.full for b in outline(Document(text)).blocks_of("clause") if b.label]
    assert found == ["1", "2", "2(a)", "2(a)(a)", "2(a)(b)", "2(b)"]


DUTY = "The Contractor shall act in good time."


def numbers(text):
    clauses = outline(Document(text)).blocks_of("clause")
    names = {b.id: b.label.full for b in clauses if b.label}
    return [(b.label.full, names.get(b.parent)) for b in clauses if b.label]


def test_a_count_goes_on_after_a_gap():
    text = f"4. Loss\n\n4.1 {DUTY}\n\n(i) direct loss; or\n\n(ii) other loss.\n\n4.15 {DUTY}"
    assert numbers(f"1. A\n\n2. B\n\n3. C\n\n{text}")[-2:] == [("4.1(ii)", "4.1"), ("4.15", "4")]


def test_stray_numbers_do_not_end_a_count():
    text = f"1. Terms\n\n1.1 {DUTY}\n\n1.2 {DUTY}\n\n2. {DUTY}\n\n1.9 {DUTY}\n\n1.10 {DUTY}"
    assert numbers(text)[-2:] == [("1.9", "1"), ("1.10", "1")]


def test_a_wrapped_citation_does_not_go_on_with_the_count():
    text = f"1. Terms\n\n1.1 {DUTY}\n\n1.2 This does not limit clauses 1.1 and\n1.9 The end."
    assert numbers(text)[-1] == ("1.2", "1")


def test_clauses_do_not_belong_to_the_last_party():
    text = f"BETWEEN\n\n(1) A Ltd; and\n\n(2) B Ltd.\n\n3.1 {DUTY}\n\n(a) Costs.\n\n3.2 {DUTY}"
    assert numbers(text)[2:] == [("3.1", None), ("3.1(a)", "3.1"), ("3.2", None)]


def test_a_titled_count_may_start_again():
    text = f"15. Law\n\n15.1 {DUTY}\n\n15.2 {DUTY}\n\n2 Secrecy\n\n2.1 {DUTY}\n\n2.2 {DUTY}"
    text = "".join(f"{n}. T\n\n" for n in range(1, 15)) + text
    assert numbers(text)[-3:] == [("2", None), ("2.1", "2"), ("2.2", "2")]


def test_letters_after_a_dot_count_like_numbers():
    text = f"1. Term\n\n1.A {DUTY}\n\n1.B {DUTY}\n\n2. Law\n\n2.A {DUTY}\n\n2.B {DUTY}"
    assert numbers(text)[-3:] == [("2", None), ("2.A", "2"), ("2.B", "2")]


def test_run_on_sections_and_letters_are_split():
    text = f"Section 1.Terms. {DUTY} Section 2.Transfer. a) {DUTY} b) {DUTY} Section 3.Law. {DUTY}"
    found = numbers(text)
    assert found == [("1", None), ("2", None), ("2(a)", "2"), ("2(b)", "2"), ("3", None)]


def test_a_page_footer_does_not_hide_a_section():
    text = (
        f"Section 1.Terms. {DUTY} Section 2.Use. a) Use Rights. {DUTY} Page C1 b) Exercise Price. "
        f"{DUTY} Page C2 Section 3.Transfer of Rights. {DUTY}"
    )
    assert [n for n, _ in numbers(text)] == ["1", "2", "2(a)", "2(b)", "3"]


def test_paragraphs_of_an_article_carry_its_number():
    text = (
        f"Article 1\nTerm\n\n(1) {DUTY}\n\n(2) {DUTY}\n\nArticle 2\nLaw\n\n(1) {DUTY}\n\n(2) {DUTY}"
    )
    assert numbers(text)[-2:] == [("Article 2(1)", "Article 2"), ("Article 2(2)", "Article 2")]


def test_a_lone_number_that_opens_a_paragraph_goes_on_with_the_count():
    text = f"1. Terms\n\n1.1 {DUTY}\n\n14.5 {DUTY}\n\nThe rate is\n30.5 per cent of the price."
    assert numbers(text) == [("1", None), ("1.1", "1"), ("14.5", None)]


@pytest.mark.parametrize("unit", [" ", "\t", "\n", "\n ", ".", ". ", "(", "1.", "-"])
@pytest.mark.parametrize("start", ["as set out in clause 5.2(a)", "Schedule 1 Fees", "1.\nTitle"])
def test_long_runs_of_filler_are_fast(start, unit):
    text = start + unit * (10_000 // len(unit)) + " x"
    assert least_seconds(lambda: sentences(Document(text)), 1) < 1


def test_a_price_list_is_not_a_table_of_contents():
    text = "1 Apples 1.00\n2 Pears 2.00\n3 Plums 3.00\n4 Figs 4.00\n5 Limes 5.00\n"
    assert not outline(Document(text)).blocks_of("contents")


def test_items_inside_a_loose_sentence_are_not_clauses():
    text = "The holder gets the (i) excess paid per share and (ii) the fee."
    assert not outline(Document(text)).blocks_of("clause")


def test_a_list_stays_with_its_introduction():
    document = Document(CONTRACT)
    assert (
        "The Supplier shall: (a) deliver the Services; (b) keep records of all work done; and"
        " (c) report to the Buyer."
    ) in shown(document, sentences(document))
    pieces = shown(document, segments(document))
    for piece in ("The Supplier shall:", "deliver the Services;", "report to the Buyer."):
        assert piece in pieces


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Acme Inc. shall pay. It may appeal.", ["Acme Inc. shall pay.", "It may appeal."]),
        ("See No. 5 of Dr. Smith. Then go.", ["See No. 5 of Dr. Smith.", "Then go."]),
        ("Paid to J. Smith at 5 p.m. The end.", ["Paid to J. Smith at 5 p.m.", "The end."]),
        ("The U.S. Government paid. We agreed.", ["The U.S. Government paid.", "We agreed."]),
        ('He said "Stop." Then he left.', ['He said "Stop."', "Then he left."]),
        ("It costs 3.50 now. Pay it.", ["It costs 3.50 now.", "Pay it."]),
        ("Is it due? Yes! Pay.", ["Is it due?", "Yes!", "Pay."]),
        ("Paid by the\n\n- 12 -\n\nBuyer today.", ["Paid by the - 12 - Buyer today."]),
        ("FIRST TITLE\n\nThe Buyer pays.", ["FIRST TITLE", "The Buyer pays."]),
        ("We sell:\n• apples;\n• pears.\nWe buy.", ["We sell: • apples; • pears.", "We buy."]),
        (
            "“Effect” means a change that (i) is material or (ii) delays the Closing. It ends.",
            [
                "“Effect” means a change that (i) is material or (ii) delays the Closing.",
                "It ends.",
            ],
        ),
        (
            "The Supplier shall: (a) deliver; and (b) invoice.",
            ["The Supplier shall: (a) deliver; and (b) invoice."],
        ),
        (
            "The Supplier shall:\n(a) pay; and\n(b) go.",
            ["The Supplier shall: (a) pay; and (b) go."],
        ),
        ("1. As used\nin this Agreement, it is so.", ["As used in this Agreement, it is so."]),
        (
            "1. Such Party (i) shall pay and (ii) may go.",
            ["Such Party (i) shall pay and (ii) may go."],
        ),
        (
            "1. Term. It ends.\n2. Fees\nThe fee is due.",
            ["Term", "It ends.", "Fees", "The fee is due."],
        ),
        ("", []),
        (" \n\n ", []),
    ],
)
def test_sentences(text, expected):
    document = Document(text)
    assert shown(document, sentences(document)) == expected


def test_wrapped_lines_are_one_sentence():
    text = (
        "The Supplier shall deliver the goods to the place named by the\n"
        "Buyer, and shall not leave them with anyone else unless the\n"
        "Buyer agrees in writing.\n"
        "Signed by both\n"
        "The Buyer accepts this.\n"
    )
    document = Document(text)
    assert len(sentences(document)) == 3


@given(st.lists(st.sampled_from([*CONTRACT.split(" "), "\n", "\n\n", ". ", "(a) ", "• "])))
@settings(max_examples=150, deadline=None)
def test_layers_are_in_order_and_inside_the_text(words):
    document = Document(" ".join(words))
    for spans in (sentences(document), segments(document)):
        last = 0
        for span in spans:
            assert last <= span.start < span.end <= len(document.text)
            piece = document.text[span.start : span.end]
            assert piece == piece.strip()
            last = span.end
    outline(document)


class Reads:
    """Reports every sentence, in a view with other spacing."""

    spec = ExtractorSpec(
        id="test.reads",
        version="1",
        kinds=frozenset({"sentence"}),
        locales=frozenset({"en"}),
        view="whitespace",
        layers=frozenset({"sentences"}),
    )

    def extract(self, view, context):
        for span in context.layer("sentences"):
            yield Candidate(kind="sentence", start=span.start, end=span.end)


def test_extractors_get_the_layer_in_their_own_view():
    registry = Registry()
    register(registry)
    registry.add(Reads())
    text = "The  Buyer\n   pays.   The Supplier\ndelivers."
    result = Engine(registry).extract(text, locale="en-GB")
    assert [e.text for e in result] == ["The  Buyer\n   pays.", "The Supplier\ndelivers."]


def test_a_schedule_heading_may_begin_with_a_name():
    text = (
        "1. Terms. The Buyer shall pay.\n\n2. Law. English law applies.\n\n"
        "Acme Co., Schedule C—Depositories\n\nFirst Bank.\n\n"
        "Under Acme Co., Schedule C the Buyer pays.\n"
    )
    found = [
        text[b.start : b.end] for b in outline(Document(text)).blocks if b.kind == "attachment"
    ]
    assert len(found) == 1
    assert found[0].endswith("the Buyer pays.")


def _labels(text):
    return [b.label.full for b in outline(Document(text)).blocks if b.kind == "clause"]


def test_dotted_letters_inside_a_line_need_a_second_one():
    start = "1. Term. It lasts a year.\n\n2. End. It ends if: "
    assert len(_labels(start + "a. the Term expires; or\n\nb. a party dies.\n")) == 4
    assert len(_labels(start + "a. the Term expires.\n")) == 2


def test_a_cited_number_alone_on_its_line_is_no_clause():
    text = (
        "5. Accounts\n\n5.1 They show:\n\n5.1.1 costs under Schedule\n\n5.1;\n\n"
        "5.1.2 notes; and\n\n5.1.3 take-up.\n\n5.2 They are audited.\n"
    )
    assert _labels(text) == ["5", "5.1", "5.1.1", "5.1.2", "5.1.3", "5.2"]


def test_a_schedule_title_may_stand_in_square_brackets():
    text = (
        "1. Terms. The Buyer pays.\n\n2. Law. English law.\n\n"
        "[Schedule 1: Changes]\n\nClause 3 goes.\n"
    )
    assert [b.kind for b in outline(Document(text)).blocks if b.label][-1] == "attachment"


def test_a_schedule_title_printed_on_each_page_does_not_break_a_list():
    head = "Schedule 16: Invoicing and Payment\n\n"
    text = (
        f"{head}1.1 Invoices are monthly.\n\n2.1 Each shows:\n\n(A) the fee;\n\n(B) the tax;\n\n"
        f"{head}(C) the total; and\n\n(D) the date.\n\n2.2 Late ones are void.\n\n"
        f"{head}3.1 Disputes go to the board.\n"
    )
    blocks = [b for b in outline(Document(text)).blocks if b.label]
    assert sum(b.kind == "attachment" for b in blocks) == 1
    letters = [b.label.full for b in blocks if "(" in b.label.full]
    assert [x[-3:] for x in letters] == ["(A)", "(B)", "(C)", "(D)"]


def test_long_text_takes_time_in_proportion():

    def seconds(times):
        document = Document(CONTRACT * times)
        start = time.process_time()  # other programs on the machine do not count
        sentences(document)
        return time.process_time() - start

    seconds(5)
    # Linear cost gives 4, quadratic gives 16.
    assert min(seconds(400) for _ in range(3)) < 9 * min(seconds(100) for _ in range(3))


def _clauses(text: str) -> list[tuple[str, str | None]]:
    found = outline_text(text, find_mentions(text))
    return [(c.full, found.by_id[c.parent].full if c.parent else None) for c in found.clauses]


def test_roman_titles_over_numbered_clauses():
    text = (
        "I. BACKGROUND\n\nThe parties disagree.\n\n"
        "II. TERMS\n\n1. The Buyer shall pay.\n\n2. The Seller shall deliver.\n\n"
        "III. GENERAL\n\n3. This Agreement is governed by the laws of Ohio.\n\n"
        "A. It is binding.\n\nB. It is final.\n"
    )
    assert _clauses(text) == [
        ("(I)", None),
        ("(II)", None),
        ("1", "(II)"),
        ("2", "(II)"),
        ("(III)", None),
        ("3", "(III)"),
        ("3(A)", "3"),
        ("3(B)", "3"),
    ]
    kinds = {c.kind for c in outline_text(text, find_mentions(text)).clauses}
    assert kinds == {"clause"}


def test_roman_titles_whose_clauses_start_again():
    text = (
        "I. Sale\n\nA. Price\n\n1. Buyer pays.\n\n2. The Seller shall deliver.\n\nB. Time\n\n"
        "II. Lease\n\nA. Rent\n\n1. Tenant pays.\n\n2. The Landlord shall repair.\n\nB. Term\n"
    )
    assert [full for full, _ in _clauses(text)] == [
        "(I)", "(I)(A)", "1", "2", "(I)(B)", "(II)", "(II)(A)", "1", "2", "(II)(B)",
    ]  # fmt: skip
    assert _clauses(text)[7] == ("1", "(II)(A)")


def test_added_clauses_with_one_bracket():
    text = "1) The Buyer shall pay.\n\n1A) The Seller shall wait.\n\n2) The end.\n"
    assert [full for full, _ in _clauses(text)] == ["1)", "1A", "2)"]


def test_footnotes_of_a_web_page_are_no_clauses():
    text = (
        "1. The Buyer shall pay.\n\n2. The Seller shall deliver.\n\n"
        "1. See the guide. \u21a9\n\n2. See the Act. \u21a9\n"
    )
    assert [full for full, _ in _clauses(text)] == ["1", "2"]


def test_sections_start_the_main_count_after_a_numbered_list():
    text = (
        "The Employer wishes to:\n\n1. Employ the Executive.\n\n2. Protect its secrets.\n\n"
        "The parties agree:\n\nSECTION 1. DEFINITIONS. In this Agreement:\n\n"
        "1. Cause means fraud.\n\n2. Term means one year.\n\n"
        "SECTION 2. EMPLOYMENT PERIOD. The Employer employs the Executive.\n\n"
        "SECTION 3. DUTIES. The Executive serves as president.\n"
    )
    found = outline(Document(text))
    tops = [b for b in found.blocks if b.label and text.startswith("SECTION", b.start)]
    assert [b.label.full for b in tops if b.label] == ["1", "2", "3"]
    assert [b.parent for b in tops] == [None] * 3


def test_a_ratio_is_not_a_clause():
    text = (
        "7.1 Leverage. The ratio of debt to income must not be more than\n\n"
        "7.60 to 1.00 at any time.\n\n7.2 Reports. The Borrower shall report.\n"
    )
    assert [n for n, _ in numbers(text)] == ["7.1", "7.2"]


def test_a_number_that_repeats_a_word_is_not_a_clause():
    text = (
        "3. Term. The term of this lease shall be for four\n(4) years from May 1, 2020, and notice"
        " takes ninety\n(90) days or thirty-six\n(36) weeks.\n\n4. Rent. The Tenant pays rent.\n"
    )
    assert [n for n, _ in numbers(text)] == ["3", "4"]
    words = [text[s.start : s.end] for s in sentences(Document(text))]
    assert any("four\n(4) years from May 1, 2020" in s and "weeks" in s for s in words)


def test_a_section_sign_heads_a_clause() -> None:
    text = (
        "ARTICLE 2 FUNDING\n\n§ 2.1 Funding: The Plan has no fund. See\n§ 2.2 for more.\n\n"
        "§ 2.2 Costs: The Company pays them.\n\n§ 457.139 Tomatoes are insured.\n"
    )
    clauses = outline_text(text, find_mentions(text)).clauses
    assert [(c.full, c.number) for c in clauses] == [
        ("Article 2", (2,)),
        ("2.1", (2, 1)),
        ("2.2", (2, 2)),
    ]


def test_a_roman_number_before_the_dot() -> None:
    text = (
        "ARTICLE II TRUST\n\nSECTION II.1 Creation. It is created.\n\n"
        "SECTION II.2 Acceptance. The Trustee accepts, as Section II.1 says.\n"
    )
    clauses = outline_text(text, find_mentions(text)).clauses
    assert [c.number for c in clauses] == [(2,), (2, 1), (2, 2)]


def test_a_list_inside_a_section_does_not_end_the_count() -> None:
    text = "".join(
        f"Section 2.0{n}{dot} Title {n}. {n + 1}. The Bank may ask for note {n} at any time.\n\n"
        for n, dot in ((1, "."), (2, " ."), (3, "."), (4, "."), (5, "."))
    )
    found = {c.number for c in outline_text(text, find_mentions(text)).clauses}
    assert {(2, n) for n in range(1, 6)} <= found


def test_a_title_that_starts_with_a_year() -> None:
    text = "SECTION 8.1. Notices. By post.\n\nSECTION 8.2. 2004 Indenture. It stays in force.\n"
    assert [c.number for c in outline_text(text, find_mentions(text)).clauses] == [(8, 1), (8, 2)]
