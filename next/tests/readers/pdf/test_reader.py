"""The reader on small PDF files made by the tests."""

from __future__ import annotations

import io
import re
import sys
from importlib.util import find_spec
from typing import Any

import pytest

from lexnext import extract
from lexnext.core.document import Block, Document
from lexnext.portfolio.reading import read_row

from .makepdf import paragraph, pdf, rule, text

pytest.importorskip("pypdfium2")

from lexnext.readers.pdf import Limits, OcrMissingError, PdfReadError, read_pdf


def kinds(doc: Document, kind: str) -> list[str]:
    return [doc.text[b.start : b.end] for b in doc.blocks if b.kind == kind]


def labels(doc: Document) -> list[str]:
    return [b.label.full or "" for b in doc.blocks if b.label and b.kind.startswith("clause")]


def attributes(doc: Document, words: str) -> dict[str, object]:
    at = doc.text.index(words)
    origins = doc.origins_of(at, at + len(words))
    assert len(origins) == 1
    return dict(origins[0].attributes)


A = [
    "The Supplier shall deliver every item listed in the order to the site named",
    "by the Customer, and shall bear the cost of carriage until the items arrive",
    "at that site.",
]
SIMPLE = (
    text(230, 80, "SUPPLY AGREEMENT", size=14, font="F2")
    + text(72, 120, "1. Delivery", font="F2")
    + text(72, 140, "1.1")
    + paragraph(108, 140, *A)
    + text(108, 184, "(a)")
    + text(144, 184, "by road; or")
    + text(108, 204, "(b)")
    + text(144, 204, "by rail.")
    + text(72, 224, "2. Price", font="F2")
    + text(72, 244, "2.1")
    + text(108, 244, "The price is fixed.")
)


def test_clauses_and_titles() -> None:
    doc = read_pdf(pdf(SIMPLE))
    assert labels(doc) == ["1", "1.1", "1.1(a)", "1.1(b)", "2", "2.1"]
    assert " ".join(A) in doc.text
    headings = kinds(doc, "heading")
    assert headings == ["SUPPLY AGREEMENT", "Delivery", "Price"]
    by_label = {b.label.full: b for b in doc.blocks if b.label}
    assert by_label["1.1(a)"].parent == by_label["1.1"].id
    assert by_label["1.1"].parent == by_label["1"].id


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_positions_point_at_the_page_as_shown(rotate: int) -> None:
    doc = read_pdf(pdf(SIMPLE, rotate=rotate))
    assert labels(doc) == ["1", "1.1", "1.1(a)", "1.1(b)", "2", "2.1"]
    place = attributes(doc, "carriage")
    x, y = (
        (float(place["x0"]) + float(place["x1"])) / 2,
        (  # type: ignore[arg-type]
            float(place["y0"]) + float(place["y1"])  # type: ignore[arg-type]
        )
        / 2,
    )
    # Where the middle of the word is before the page is turned
    upright = {0: (x, y), 90: (y, 792 - x), 180: (612 - x, 792 - y), 270: (612 - y, x)}[rotate]
    assert 108 < upright[0] < 420
    assert 138 < upright[1] < 154
    assert place["page"] == 1


def test_page_box_that_does_not_start_at_zero() -> None:
    whole = attributes(read_pdf(pdf(SIMPLE)), "carriage")
    moved = attributes(read_pdf(pdf(SIMPLE, box=(50, 20, 612, 742))), "carriage")
    assert float(moved["x0"]) == pytest.approx(float(whole["x0"]) - 50, abs=0.2)  # type: ignore[arg-type]
    assert float(moved["y0"]) == pytest.approx(float(whole["y0"]) - 50, abs=0.2)  # type: ignore[arg-type]


def test_every_word_has_a_place() -> None:
    doc = read_pdf(pdf(SIMPLE))
    covered = set()
    for origin in doc.origins:
        covered |= set(range(origin.start, origin.end))
    assert all(i in covered for i, c in enumerate(doc.text) if not c.isspace())


WORDS = ["goods", "price", "site", "order", "carriage", "notice"]
WORDS += ["fault", "buyer", "seller", "invoice", "delivery", "policy"]


def _long(page: int, end: str = "") -> str:
    pick = [WORDS[(page * 5 + i * i + i // 7) % 12] for i in range(48 * 3)]
    lines = [
        f"and the {a} that comes with each {b} is kept apart from the {c} at all times,"
        for a, b, c in zip(pick[::3], pick[1::3], pick[2::3], strict=True)
    ]
    lines[-1] = end or lines[-1]
    return (
        text(72, 40, "Confidential draft")
        + paragraph(72, 80, *lines)
        + text(290, 760, f"Page {page} of 3")
    )


def test_headers_and_footers_leave_the_running_text() -> None:
    doc = read_pdf(pdf(_long(1), _long(2), _long(3, "and that is all.")))
    assert kinds(doc, "header") == ["Confidential draft"] * 3
    assert kinds(doc, "footer") == [f"Page {n} of 3" for n in (1, 2, 3)]
    paragraphs = kinds(doc, "paragraph")
    assert len(paragraphs) == 1  # one block, although it runs over three pages
    assert "Confidential" not in paragraphs[0]


LEFT = [
    "1. The Seller shall keep the goods",
    "insured against every risk that a",
    "careful trader would insure, and",
    "shall show the policy to the Buyer",
    "within five days of being asked to",
    "do so in writing by the Buyer.",
]
RIGHT = [
    "2. The Buyer shall inspect the goods",
    "when they arrive, and shall report",
    "any fault that can be seen within",
    "ten days. A fault that cannot be",
    "seen shall be reported as soon as",
    "the Buyer learns of that fault.",
]


def test_two_columns_are_read_one_after_the_other() -> None:
    doc = read_pdf(pdf(paragraph(72, 100, *LEFT) + paragraph(330, 100, *RIGHT)))
    assert labels(doc) == ["1", "2"]
    assert "every risk that a careful trader" in doc.text
    assert doc.text.index("by the Buyer.") < doc.text.index("shall inspect")


def test_ruled_table() -> None:
    xs, ys = (72, 200, 330, 460), (200, 220, 240, 260)
    cells = [["Part", "Quantity", "Price"], ["Bolt", "40", "$4.00"], ["Nut", "", "$1.00"]]
    page = text(72, 180, "The prices are as follows:")
    page += "".join(rule(xs[0], y, xs[-1], y) for y in ys)
    page += "".join(rule(x, ys[0], x, ys[-1]) for x in xs)
    page += "".join(
        text(x + 4, y + 13, c)
        for y, row in zip(ys, cells, strict=False)
        for x, c in zip(xs, row, strict=False)
        if c
    )
    doc = read_pdf(pdf(page))
    (table,) = [b for b in doc.blocks if b.kind == "table"]

    def words(block: Block) -> str:
        return doc.text[block.start : block.end]

    rows = [[words(c) for c in doc.children(r.id)] for r in doc.children(table.id)]
    assert rows == cells


def test_hyphen_at_the_end_of_a_line() -> None:
    lines = [
        "The Supplier shall keep the information safe and shall not pass the infor-",
        "mation to anyone. It shall act in good faith, use a third-party auditor each year,",
        "and it accepts that this is a long-term agreement that is meant to be a long-",
        "term agreement for both of them.",
    ]
    doc = read_pdf(pdf(paragraph(72, 100, *lines)))
    assert "pass the information to anyone" in doc.text
    assert "be a long-term agreement for" in doc.text


def test_footnote() -> None:
    page = (
        paragraph(72, 100, "The Buyer shall pay the price")
        + text(208, 97, "1", size=6)
        + text(214, 100, "on delivery of the goods to the site.")
        + paragraph(72, 112, "The Seller shall give a receipt for every payment that it receives.")
        + rule(72, 690, 200, 690)
        + text(72, 702, "1", size=5)
        + text(77, 705, "Subject to approval by the board.", size=8)
    )
    doc = read_pdf(pdf(page))
    (note,) = [b for b in doc.blocks if b.kind == "footnote"]
    assert note.label is not None
    assert note.label.text == "1"
    assert "Subject to approval by the board." in doc.text[note.start : note.end]
    (mark,) = [a for a in doc.annotations if a.kind == "footnote.ref"]
    assert dict(mark.attributes)["target"] == note.id
    assert doc.text[mark.start : mark.end] == "1"


def test_bold_is_kept() -> None:
    doc = read_pdf(pdf(SIMPLE))
    bold = [doc.text[a.start : a.end] for a in doc.annotations if a.kind == "emphasis.bold"]
    assert any("Delivery" in b for b in bold)


def test_chosen_pages() -> None:
    doc = read_pdf(pdf(_long(1), _long(2), _long(3)), pages=[2])
    assert {dict(o.attributes)["page"] for o in doc.origins} == {2}
    assert dict(doc.metadata)["pages"] == 3
    with pytest.raises(ValueError, match="page numbers"):
        read_pdf(pdf(SIMPLE), pages=[2])


def _invoices(middle: str) -> bytes:
    first = paragraph(72, 120, "1. Invoices", "The Client shall pay the invoice within")
    last = text(72, 120, "ninety days from delivery. The Seller may terminate for good cause.")
    return pdf(first, middle, last)


def test_a_missing_page_cannot_turn_warranty_terms_into_a_payment_deadline() -> None:
    file = _invoices(text(72, 110, "five days of receipt. The warranty runs for"))
    adjacent = read_pdf(file, pages=[1, 2], limits=None)
    assert "pay the invoice within five days" in adjacent.text
    assert not adjacent.issues
    doc = read_pdf(file, pages=[1, 3])
    assert doc == read_pdf(file, pages=[1, 3], limits=None)
    assert "within\n\n[…]\n\nninety days" in doc.text
    (gap,) = (a for a in doc.annotations if a.kind == "reading.gap")
    assert doc.text[gap.start : gap.end] == "[…]"
    assert dict(gap.attributes) == {"before": 1, "after": 3}
    assert not doc.origins_of(gap.start, gap.end)
    assert [issue.code for issue in doc.issues] == ["pdf.page_gap"]
    assert all(b.end <= gap.start or b.start >= gap.end for b in doc.blocks)
    assert attributes(doc, "ninety")["page"] == 3
    found = extract(doc, locale="en", kinds=["obligation", "permission", "deadline"])
    assert all(e.end <= gap.start or e.start >= gap.end for e in found)
    assert any("Seller may terminate" in e.text for e in found)
    row = read_row(found, "sample.pdf")
    assert row.status == "partly"
    assert not row.cell("payment").shown
    complete = extract(adjacent, locale="en", kinds=["deadline"])
    assert read_row(complete, "sample.pdf").cell("payment").shown == "five days of receipt"


def test_no_body_text_on_a_middle_page_also_breaks_the_paragraph() -> None:
    doc = read_pdf(_invoices(""), limits=None, ocr="never")
    assert "within\n\n[…]\n\nninety days" in doc.text
    assert [issue.code for issue in doc.issues] == ["pdf.page_gap"]


def test_reordered_pages_keep_the_chosen_order_and_all_the_breaks() -> None:
    file = _invoices(text(72, 110, "five days of receipt. The warranty runs for"))
    doc = read_pdf(file, pages=[3, 2, 1], limits=None)
    assert doc.text.index("ninety") < doc.text.index("five") < doc.text.index("invoice")
    assert [dict(a.attributes) for a in doc.annotations if a.kind == "reading.gap"] == [
        {"before": 3, "after": 2},
        {"before": 2, "after": 1},
    ]


def test_headers_and_footers_stay_with_the_pages_they_came_from() -> None:
    doc = read_pdf(pdf(_long(1), _long(2), _long(3)), pages=[3, 1], limits=None)
    (gap,) = (a for a in doc.annotations if a.kind == "reading.gap")
    assert len(kinds(doc, "footer")) == 2
    assert {dict(o.attributes)["page"] for o in doc.origins if o.end <= gap.start} == {3}
    assert {dict(o.attributes)["page"] for o in doc.origins if o.start >= gap.end} == {1}


@pytest.mark.parametrize("number", [True, 1.0, 1.5, None, "1"])
@pytest.mark.parametrize("limits", [None, Limits()])
def test_bad_page_numbers_are_not_reported_as_damaged_pdfs(
    number: Any, limits: Limits | None
) -> None:
    with pytest.raises(ValueError, match="page numbers"):
        read_pdf(pdf(SIMPLE, SIMPLE), pages=[number], limits=limits)


def test_contents_page_without_numbers() -> None:
    titles = ["Definitions", "Term", "Rent", "Repairs", "Notices", "Governing law"]
    first = text(280, 80, "CONTENTS", font="F2")
    first += "".join(text(72, 110 + 16 * i, f"{i + 1} {t}") for i, t in enumerate(titles))
    second = ""
    for i, t in enumerate(titles):
        second += text(72, 80 + 60 * i, f"{i + 1} {t}", font="F2")
        second += text(72, 98 + 60 * i, f"The rules about this are in part {i + 1} of the annex.")
    doc = read_pdf(pdf(first, second))
    assert labels(doc) == ["1", "2", "3", "4", "5", "6"]
    assert len(kinds(doc, "contents")) == 6


def test_page_number_in_the_middle_of_a_sheet() -> None:
    lines = ["The Buyer shall pay the whole price to the Seller at once and"]
    after = ["shall not hold back any part of it for any reason at all, and"]
    page = paragraph(72, 100, *lines) + text(300, 130, "4") + paragraph(72, 160, *after)
    page += text(300, 190, "5") + paragraph(72, 220, "it shall give notice of the payment to")
    page += text(300, 250, "6") + text(72, 280, "every other party.")
    doc = read_pdf(pdf(page))
    assert kinds(doc, "footer") == ["4", "5", "6"]
    assert "at once and shall not hold" in doc.text


def test_typed_underline() -> None:
    page = text(72, 100, "1. Term. This Agreement lasts for one year.")
    page += text(85, 108, "-----") + text(72, 130, "2. Price. The price is fixed for that year.")
    doc = read_pdf(pdf(page))
    assert "---" not in doc.text
    assert any(i.code == "pdf.typed_rule_removed" for i in doc.issues)


def test_ordinals_stay_whole() -> None:
    page = text(72, 100, "It ends on the 15") + text(147, 96, "th", size=6)
    page += text(158, 100, "day of May.")
    assert "15th day" in read_pdf(pdf(page)).text


def test_blank_page() -> None:
    doc = read_pdf(pdf(""))
    assert doc.text == ""
    assert doc.blocks == ()


@pytest.mark.parametrize("data", [b"", b"not a pdf", pdf(SIMPLE)[:300]])
def test_damaged_file(data: bytes) -> None:
    with pytest.raises(PdfReadError) as caught:
        read_pdf(data)
    assert caught.value.code == "pdf.damaged"


def test_same_file_gives_the_same_document() -> None:
    data = pdf(SIMPLE)
    assert read_pdf(data) == read_pdf(data)


def test_issues_never_hold_words_of_the_document() -> None:
    doc = read_pdf(pdf(_long(1), _long(2), _long(3)))
    assert not any("carriage" in i.message for i in doc.issues)


# Text that must not be taken for headers, footers, line numbers or notes

LINE = "The parties agree that the rules on this matter are set out here in full."
TITLES = ["Definitions", "Term", "Rent", "Repairs", "Notices", "Law", "Insurance", "Transfer"]


def _figures(first: int, *, ruled: bool) -> str:
    edges = (72, 200, 330, 460)
    heights = [72 + 18 * i for i in range(37)]
    page = ""
    if ruled:
        page += "".join(rule(72, y, 460, y) for y in heights)
        page += "".join(rule(x, 72, x, heights[-1]) for x in edges)
    for i in range(36):
        n = first + i
        cells = (f"Month {n}", f"{1000 + 7 * n}.00", f"{50000 - 13 * n}.00")
        page += "".join(text(x + 4, heights[i] + 13, c) for x, c in zip(edges, cells, strict=False))
    return page


@pytest.mark.parametrize("ruled", [True, False])
def test_table_rows_at_the_edge_of_a_page_stay(ruled: bool) -> None:
    doc = read_pdf(pdf(_figures(1, ruled=ruled), _figures(37, ruled=ruled)))
    assert len(kinds(doc, "table.row")) == 72
    assert not kinds(doc, "header") + kinds(doc, "footer")


def test_matching_columns_across_an_omitted_page_do_not_extend_the_table() -> None:
    file = pdf(_figures(1, ruled=True), "", _figures(73, ruled=True))
    doc = read_pdf(file, pages=[1, 3], limits=None)
    assert len(kinds(doc, "table")) == 2
    assert len(kinds(doc, "table.row")) == 72


def test_like_clauses_at_the_edge_of_a_page_stay() -> None:
    def page(first: int) -> str:
        lines = [f"{first + i}. The Buyer shall pay for item {i % 9} in cash." for i in range(50)]
        return "".join(text(72, 60 + 14 * i, line) for i, line in enumerate(lines))

    doc = read_pdf(pdf(page(1), page(51), page(101)))
    assert labels(doc) == [str(n) for n in range(1, 151)]


def test_signature_lines_on_two_pages_stay() -> None:
    ends = ["Signature: ____________", "Name of signatory:", "Position held in company:"]
    lines = "".join(text(72, 640 + 30 * i, t) for i, t in enumerate(ends))
    doc = read_pdf(pdf(text(72, 100, "First page.") + lines, text(72, 100, "Second.") + lines))
    assert not kinds(doc, "footer")
    assert doc.text.count("Name of signatory:") == 2


def test_bare_clause_numbers_are_not_line_numbers() -> None:
    page = ""
    for i, title in enumerate(TITLES):
        page += text(72, 90 + 80 * i, str(i + 1)) + text(108, 90 + 80 * i, title, font="F2")
        page += paragraph(108, 104 + 80 * i, LINE, LINE)
    assert labels(read_pdf(pdf(page))) == [str(n) for n in range(1, 9)]


def test_small_print_with_bare_numbers_is_not_notes() -> None:
    small = text(72, 60, "TERMS")
    for i, title in enumerate(TITLES[:5]):
        small += text(72, 90 + 34 * i, str(i + 1), size=8)
        small += text(92, 90 + 34 * i, f"{title} apply to all orders.", size=8)
        small += text(92, 100 + 34 * i, LINE, size=8)
    doc = read_pdf(pdf(paragraph(72, 100, *[LINE] * 30, size=11), small))
    assert labels(doc) == ["1", "2", "3", "4", "5"]
    assert not kinds(doc, "footnote")


def test_total_alone_in_the_last_row_stays_in_the_table() -> None:
    page = text(72, 100, LINE) + "".join(rule(72, y, 460, y) for y in (640, 662, 684, 706, 728))
    page += "".join(rule(x, 640, x, 728) for x in (72, 300, 460))
    for i in range(3):
        page += text(76, 655 + 22 * i, "Item") + text(310, 655 + 22 * i, str(20 + i))
    doc = read_pdf(pdf(page + text(310, 721, "42")))
    assert "42" in kinds(doc, "table.row")[-1]


def test_number_above_a_centred_title_is_a_label() -> None:
    page = text(300, 80, "II.") + text(260, 110, "DEFINITIONS") + paragraph(72, 140, LINE, LINE)
    assert labels(read_pdf(pdf(page))) == ["II"]


def test_list_that_fills_every_line() -> None:
    lines = [f"{i + 1}. The Buyer shall pay for item {chr(97 + i)}a in cash" for i in range(20)]
    doc = read_pdf(pdf("".join(text(72, 60 + 24 * i, line) for i, line in enumerate(lines))))
    assert len(labels(doc)) == 20


# Odd files


def test_sideways_text_is_kept() -> None:
    side = "BT /F1 10 Tf 0 1 -1 0 300 492 Tm (Maximum liability 5,000,000) Tj ET\n"
    doc = read_pdf(pdf(text(72, 100, LINE) + side))
    assert kinds(doc, "stamp") == ["Maximum liability 5,000,000"]
    assert [i.code for i in doc.issues] == ["pdf.stamp_removed"]


def test_filled_form_field() -> None:
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    file = io.BytesIO()
    page = canvas.Canvas(file, pagesize=(612, 792))
    page.drawString(72, 700, "The price is")
    page.acroForm.textfield(name="price", value="USD 45,000", x=150, y=690, width=100, height=20)
    page.save()
    doc = read_pdf(file.getvalue())
    assert doc.text == "The price is USD 45,000\n"
    assert float(attributes(doc, "45,000")["x0"]) > 150  # type: ignore[arg-type]


def test_damaged_page_does_not_lose_the_others() -> None:
    file = pdf(text(72, 100, LINE), text(72, 100, LINE))
    doc = read_pdf(re.sub(rb"(/Kids \[\d+ 0 R) \d+ 0 R", rb"\1 99 0 R", file))
    assert doc.text == LINE + "\n"
    assert [i.code for i in doc.issues] == ["pdf.page_damaged"]


def test_odd_digits_and_tiny_type() -> None:
    column = "".join(text(72, 100 + 20 * i, c) for i, c in enumerate("12345678\xb2"))
    tiny = "".join(text(72, 400 + 12 * i, LINE, size=0.01) for i in range(9))
    assert "\xb2" in read_pdf(pdf(column + text(100, 100, "words") + tiny)).text


def test_page_that_is_only_a_drawing_is_reported() -> None:
    shapes = "".join(
        f"{72 + 9 * i} 500 m {78 + 9 * i} 510 l {75 + 9 * i} 520 l f\n" for i in range(9)
    )
    doc = read_pdf(pdf(shapes), ocr="never")
    assert [i.code for i in doc.issues] == ["pdf.no_text"]


@pytest.mark.parametrize("wrong", [{"ocr": False}, {"pages": [1, 1]}])
def test_wrong_arguments(wrong: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"ocr must be|twice"):
        read_pdf(pdf(SIMPLE), **wrong)


# Files made to do harm


def test_line_of_endless_width() -> None:
    page = text(72, 100, LINE) + "BT /F1 10 Tf 99999999999 0 0 1 50 300 Tm (one two three) Tj ET\n"
    doc = read_pdf(pdf(page).replace(b"/MediaBox", b"/Rotate 90 /MediaBox"))
    assert doc.text.startswith(LINE)


def test_reading_apart_gives_the_same_document() -> None:
    file = pdf(SIMPLE)
    assert read_pdf(file) == read_pdf(file, limits=None)
    with pytest.raises(PdfReadError, match="damaged"):
        read_pdf(b"no pdf")
    with pytest.raises(ValueError, match="page numbers"):
        read_pdf(file, pages=[9])


def _greedy() -> bytes:
    """Make a file with forms inside forms, a billion in all."""
    forms = b""
    count = 9
    for i in range(count):
        calls = b"/A Do " * 10 if i < count - 1 else b"0 0 1 1 re f "
        inner = b"/Resources << /XObject << /A %d 0 R >> >> " % (101 + i) if i < count - 1 else b""
        forms += b"%d 0 obj << /Type /XObject /Subtype /Form /BBox [0 0 9 9] " % (100 + i)
        forms += inner + b"/Length %d >> stream\n%s\nendstream endobj\n" % (len(calls), calls)
    page = b"/Resources << /XObject << /A 100 0 R >> >> /Contents 4 0 R"
    file = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    file += b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    file += b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] " + page + b" >> endobj\n"
    file += b"4 0 obj << /Length 60 >> stream\n" + b"/A Do " * 10 + b"\nendstream endobj\n"
    file += forms + b"trailer << /Root 1 0 R >>\n%%EOF\n"
    return file


class _Seen:
    """An engine that notes whether it was used."""

    name = "seen"
    used = False

    def read(self, picture: Any) -> list[Any]:
        self.used = True
        return []


def test_file_that_uses_up_the_memory() -> None:
    # Only Linux can limit the memory. Elsewhere the time runs out first.
    seconds = 60 if sys.platform == "linux" else 3
    with pytest.raises(PdfReadError) as caught:
        read_pdf(_greedy(), limits=Limits(page_seconds=seconds, memory=700_000_000))
    assert caught.value.code in {"pdf.crashed", "pdf.too_slow"}


def test_clause_one_is_not_inside_the_parties_or_recitals() -> None:
    page = paragraph(
        72,
        90,
        "This agreement dated 15 November 2013 is made between:",
        "(1) Alpha Limited, a company registered in England; and",
        "(2) Beta Limited, a company registered in England.",
    )
    page += text(72, 140, "BACKGROUND", font="F2")
    page += paragraph(72, 160, "(A) Alpha makes pumps.", "(B) Beta wishes to buy pumps.")
    page += text(72, 200, "1. DEFINITIONS", font="F2")
    page += text(72, 220, "1.1 In this agreement the following words have these meanings.")
    page += text(72, 240, "2. LIABILITY", font="F2")
    page += text(72, 260, "2.1 Alpha warrants that it may enter into this agreement.")
    page += text(72, 280, "OR", font="F2")
    page += text(72, 300, "2.1 Neither party gives any warranty about its powers.")
    page += text(72, 320, "3. TERM", font="F2")
    doc = read_pdf(pdf(page))
    assert [b.label.full for b in doc.blocks if b.label] == [
        "(1)", "(2)", "(A)", "(B)", "1", "1.1", "2", "2.1", "2.1", "3",
    ]  # fmt: skip


def test_date_is_not_a_clause() -> None:
    page = text(200, 90, "15 November 2013", font="F2") + text(72, 120, "1. The Seller sells.")
    assert [b.label.full for b in read_pdf(pdf(page)).blocks if b.label] == ["1"]


def test_numbers_with_a_letter() -> None:
    page = text(72, 90, "2. RUNNING OF THE ACADEMY", font="F2")
    page += text(72, 110, "2.A     The Trust must run the Academy.")
    page += text(72, 130, "2.B     If the Trust receives a notice, it must:")
    page += text(108, 150, "a)      send a copy of it to the Secretary of State;")
    page += text(108, 170, "b)      promptly give the information asked for.")
    page += text(72, 190, "2.B.1  This applies to free schools only.")
    doc = read_pdf(pdf(page))
    assert [b.label.full for b in doc.blocks if b.label] == [
        "2", "2.A", "2.B", "2.B(a)", "2.B(b)", "2.B.1",
    ]  # fmt: skip


_FILLER = (
    "Deliveries arrive before noon.", "Invoices list every order.", "Goods must match samples.",
    "Risk passes on collection.", "Notices go by courier.", "Interest runs at four percent.",
    "Auditors may inspect records.", "Insurance covers fire damage.", "Staff wear badges on site.",
    "Tools remain with their owner.", "Waste leaves in sealed bins.", "Keys return at expiry.",
)  # fmt: skip


def test_footer_that_names_the_annex() -> None:
    pages = [
        text(72, 90, f"{n}. {_FILLER[n]}")
        + text(72, 110, _FILLER[n + 6])
        + text(72, 760, f"Annex 2 (Terms and Conditions) {40 + n}")
        for n in range(1, 6)
    ]
    doc = read_pdf(pdf(*pages))
    assert len([b for b in doc.blocks if b.kind == "footer"]) == 5
    assert not [b for b in doc.blocks if b.kind == "attachment"]


def test_clause_at_the_top_of_distant_pages_is_not_a_header() -> None:
    clause = "If the Trust receives a Property Notice, it must tell the Secretary of State."

    def page(n: int) -> str:
        filler = [f"{_FILLER[(n + i) % 12]} {_FILLER[(5 * n + 7 * i) % 12]}" for i in range(7)]
        return paragraph(72, 60, *([clause] if n % 5 == 0 else []), *filler)

    doc = read_pdf(pdf(*map(page, range(12))))
    headers = [doc.text[b.start : b.end] for b in doc.blocks if b.kind == "header"]
    assert doc.text.count("Property Notice") == 3
    assert not [h for h in headers if "Property" in h]


@pytest.mark.parametrize("space", [1, 2.5, 4])
def test_letters_set_wide_apart(space: float) -> None:
    lines = ("COLLABORATION AGREEMENT", "THIS AGREEMENT is dated 21 May 2018", "NAME")
    page = f"{space} Tc " + "".join(text(72, 90 + 30 * i, t) for i, t in enumerate(lines))
    assert read_pdf(pdf(page)).text.split() == " ".join(lines).split()


def _full_numbers(page: str) -> list[str]:
    return [b.label.full for b in read_pdf(pdf(page)).blocks if b.label]


def test_numbered_notes_on_the_cover_do_not_hold_the_contract() -> None:
    page = text(72, 60, "Notes:", font="F2")
    page += text(72, 80, "1. This form is intended for use by lawyers.")
    page += text(72, 100, "2. Please check the website for changes before using it.")
    page += text(72, 130, "10 Queen Street Place")
    page += text(72, 160, "BETWEEN", font="F2")
    page += text(72, 180, "(1) Alpha Limited; and") + text(72, 200, "(2) Beta Limited.")
    page += text(72, 220, "WHEREAS", font="F2")
    page += text(72, 240, "A   The Seller makes pumps.") + text(
        72, 260, "B   [The Buyer needs them.]"
    )
    page += text(72, 280, "IT IS AGREED as follows:", font="F2")
    page += text(72, 300, "1. DEFINITIONS", font="F2") + text(72, 320, "1.1 Words have a meaning.")
    assert _full_numbers(page) == ["1", "2", "(1)", "(2)", "A", "B", "1", "1.1"]


def test_section_that_holds_clauses_is_not_part_of_their_number() -> None:
    page = text(72, 60, "Section 1: Notes", font="F2") + text(72, 80, "Read these with care.")
    page += text(72, 100, "Section 2: Model Tenancy", font="F2")
    page += text(72, 120, "1. RENT", font="F2") + text(72, 140, "The tenant pays the rent.")
    page += text(72, 160, "2. REPAIRS", font="F2") + text(72, 180, "The landlord repairs.")
    assert _full_numbers(page) == ["1", "2", "1", "2"]


def test_section_with_a_few_points_is_a_clause() -> None:
    page = "".join(text(72, 60 + 40 * n, f"SECTION {n}. WORK", font="F2") for n in range(1, 5))
    page += text(72, 240, "1. Notices go by post.") + text(72, 260, "2. Oregon law applies.")
    assert _full_numbers(page) == ["1", "2", "3", "4", "4.1", "4.2"]


def test_title_right_after_the_contents_is_a_clause() -> None:
    rows = ["1. Definitions", "2. Term", "3. Price", "4. Delivery", "5. Notices", "6. Law"]
    page = text(72, 60, "CONTENTS", font="F2")
    page += "".join(text(72, 80 + 14 * i, f"{t} {'.' * 40} {i + 2}") for i, t in enumerate(rows))
    page += "".join(
        text(72, 190 + 40 * i, t, font="F2")
        + text(72, 210 + 40 * i, f"{_FILLER[i]} {_FILLER[i + 6]}")
        for i, t in enumerate(rows)
    )
    assert _full_numbers(page) == ["1", "2", "3", "4", "5", "6"]


def test_gap_for_the_date_does_not_make_a_table() -> None:
    page = text(72, 60, "THIS AGREEMENT is made on") + text(400, 60, "2013")
    page += text(72, 74, "BETWEEN:")
    page += text(72, 88, "(1) Alpha Limited, whose office is in Leeds;") + text(400, 88, "and")
    page += text(72, 102, "(2) Beta Limited, whose registered office") + text(400, 102, "is at")
    page += text(72, 116, "Hull.")
    doc = read_pdf(pdf(page))
    assert not [b for b in doc.blocks if b.kind == "table"]
    assert _full_numbers(page) == ["(1)", "(2)"]


def test_letters_stored_out_of_order() -> None:
    # Helvetica: N and A are 7.22 and 6.67 wide at size 10, M is 8.33.
    page = text(72, 90, "N") + text(94.22, 90, "E") + text(79.22, 90, "A") + text(85.89, 90, "M")
    assert read_pdf(pdf(page)).text.strip() == "NAME"


@pytest.mark.parametrize("size", [6, 6.8])
def test_high_mark_of_a_footnote(size: float) -> None:
    page = text(
        72, 90, "1.1 The Buyer pays the price in full on the first day of every month.", size=12
    )
    page += text(108, 110, "(a) any person who visits the school;", size=12)
    page += text(72, 696, "7", size=size) + text(
        78, 700, "Income under the agreement is meant.", size=8.5
    )
    page += text(72, 716, "8", size=size) + text(78, 720, "Funding bodies may differ.", size=8.5)
    doc = read_pdf(pdf(page))
    notes = [b.label.text for b in doc.blocks if b.kind == "footnote" and b.label]
    assert notes == ["7", "8"]


def test_file_is_tried_out_before_an_engine_of_the_caller_sees_it() -> None:
    engine = _Seen()
    limits = Limits(page_seconds=60 if sys.platform == "linux" else 3, memory=700_000_000)
    with pytest.raises(PdfReadError):
        read_pdf(_greedy(), ocr="always", engine=engine, limits=limits)
    assert not engine.used


def test_missing_package_is_not_blamed_on_the_file() -> None:
    engine = _Seen()
    if find_spec("cv2"):
        read_pdf(pdf(SIMPLE), ocr="always", engine=engine)
        assert engine.used
    else:
        with pytest.raises(OcrMissingError, match=r"cv2|numpy"):
            read_pdf(pdf(SIMPLE), ocr="always", engine=engine)


def test_time_limits() -> None:
    for limits in (Limits(page_seconds=0.001), Limits(seconds=0.001)):
        with pytest.raises(PdfReadError) as caught:
            read_pdf(pdf(SIMPLE), limits=limits)
        assert caught.value.code == "pdf.too_slow"


def test_text_that_a_person_cannot_see_is_reported() -> None:
    def codes(more: str) -> set[str]:
        page = paragraph(72, 100, "1. Payment. The Buyer shall pay $500.") + more
        return {i.code for i in read_pdf(pdf(page)).issues}

    words = text(72, 300, "The Buyer pays nothing")
    ground = "0 0 0 rg 60 480 300 30 re f "
    assert "pdf.unseen_text" not in codes(words)
    assert "pdf.unseen_text" in codes("1 1 1 rg " + words + "0 0 0 rg ")
    assert "pdf.unseen_text" not in codes(ground + "1 1 1 rg " + words + "0 0 0 rg ")
    assert "pdf.unseen_text" in codes(words.replace("Tf", "Tf 3 Tr"))
    assert "pdf.unseen_text" in codes(text(72, 300, "The Buyer pays nothing", size=0.4))


_LINES = (
    "The Buyer shall pay the price of the goods",
    "within ten days of the notice that the Seller",
    "sends to the address given in the Schedule and",
    "bears the cost of any transfer to the account.",
)


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_a_font_that_states_a_wrong_height_does_not_mix_lines(rotate: int) -> None:
    document = read_pdf(pdf(paragraph(72, 100, *_LINES), rotate=rotate, ascent=6800))
    assert document.text.split() == " ".join(_LINES).split()
    assert not document.issues


def test_lines_that_are_mixed_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lexnext.readers.pdf._digital._TALLEST", 100)
    document = read_pdf(pdf(paragraph(72, 100, *_LINES), ascent=6800), limits=None)
    assert document.text.split() != " ".join(_LINES).split()
    assert [i.code for i in document.issues] == ["pdf.mixed_lines"]


def test_raised_note_marks_are_not_mixed_lines() -> None:
    marks = "".join(
        text(72, 100 + 14 * i, "Signature of the witness") + text(190, 95 + 14 * i, "12", size=6)
        for i in range(12)
    )
    assert not read_pdf(pdf(marks)).issues
