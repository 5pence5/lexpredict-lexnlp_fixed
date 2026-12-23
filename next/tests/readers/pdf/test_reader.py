"""The reader on small PDF files made by the tests."""

from __future__ import annotations

import pytest

from lexnext.core.document import Block, Document

from .makepdf import paragraph, pdf, rule, text

pytest.importorskip("pypdfium2")

from lexnext.readers.pdf import PdfReadError, read_pdf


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
    page += text(300, 190, "5") + text(72, 220, "it shall give notice of the payment.")
    doc = read_pdf(pdf(page))
    assert kinds(doc, "footer") == ["4", "5"]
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
