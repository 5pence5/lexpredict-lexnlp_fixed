"""The path for scanned pages, with a stand-in for the OCR engine."""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from .makepdf import paragraph, pdf, text

pytest.importorskip("pypdfium2")
cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from lexnext.readers.pdf import OcrWord, RapidOcr, read_pdf, reading_risk  # noqa: E402
from lexnext.readers.pdf._bent import flatten  # noqa: E402
from lexnext.readers.pdf.ocr import _bend, read_picture  # noqa: E402
from lexnext.readers.pdf.second import _png  # noqa: E402

SCALE = 200 / 72


def test_picture_sent_to_the_second_reader_keeps_rgb_order_and_row_boundaries() -> None:
    picture = np.arange(17 * 19 * 3, dtype=np.uint8).reshape((17, 19, 3))
    for page in (picture, picture[:, ::-1]):
        data = np.frombuffer(_png(page), np.uint8)
        decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
        assert np.array_equal(decoded[:, :, ::-1], page)


class FakeEngine:
    """Says what is on the page without looking at it."""

    def __init__(self, *lines: tuple[float, float, str]) -> None:
        self.lines = lines

    def read(self, picture: Any) -> list[OcrWord]:
        out = []
        for number, (left, y, line) in enumerate(self.lines):
            x = left
            for word in line.split():
                end = x + 5 * len(word)
                box = (x, y - 7), (end, y - 7), (end, y + 2), (x, y + 2)
                corners = tuple((a * SCALE, b * SCALE) for a, b in box)
                out.append(OcrWord(word, 0.98, corners, number))
                x = end + 3
        return out


LINES = (
    (72, 100, "1. The Seller shall deliver the goods to the Buyer without delay."),
    (72, 130, "l.1 The Buyer shall pay for them within thirty days of the invoice."),
    (72, 160, "1.2 Interest runs from the day after that day until payment is made."),
)
PAGE = "".join(text(x, y, t) for x, y, t in LINES)


def test_words_keep_their_place_and_confidence() -> None:
    doc = read_pdf(pdf(PAGE), ocr="always", engine=FakeEngine(*LINES))
    at = doc.text.index("Buyer")
    (origin,) = doc.origins_of(at, at + 5)
    place = dict(origin.attributes)
    assert place["confidence"] == pytest.approx(0.98)
    assert float(place["y0"]) == pytest.approx(93, abs=1.5)  # type: ignore[arg-type]
    assert dict(doc.metadata)["page.1.source"] == "ocr"


@pytest.mark.parametrize("interleaved", [False, True])
def test_repeated_words_keep_their_own_bold_type_after_dropping_a_speck(interleaved: bool) -> None:
    picture = np.full((150, 400, 3), 255, dtype=np.uint8)

    def box(word: str, x: int, y: int, width: int, thickness: int, line: int = 1) -> OcrWord:
        picture[y + 4 : y + 18, x + 2 : x + 2 + thickness] = 0
        corners = (x, y), (x + width, y), (x + width, y + 20), (x, y + 20)
        return OcrWord(word, 0.55, corners, line)

    words = [
        box("Fees", 0, 30, 8, 1),  # speck at the edge
        box("Fees", 35, 30, 55, 7),
        box("paid", 100, 30, 55, 1),
        box("today", 165, 30, 55, 1),
    ]
    words.insert(2 if interleaved else 4, box("Buyer", 35, 73, 55, 1, 2))
    page = read_picture(picture, words, 1, 1)
    assert [(w.text, w.x0) for w in page.words if w.bold] == [("Fees", 35)]


def test_numeric_scalars_from_an_ocr_engine_keep_their_risk_and_positions() -> None:
    class Numeric(FakeEngine):
        def read(self, picture: Any) -> list[OcrWord]:
            out = []
            for w in super().read(picture):
                corners = tuple((np.float32(x), np.float32(y)) for x, y in w.corners)
                score = np.float32(0.6) if w.text == "thirty" else w.confidence
                out.append(replace(w, confidence=score, corners=corners))
            return out

    doc = read_pdf(pdf(PAGE), ocr="always", engine=Numeric(*LINES), limits=None)
    at = doc.text.index("thirty")
    assert reading_risk(doc, at, at + 6) == 0.38
    marked = [a for a in doc.annotations if a.kind == "reading.doubtful"]
    assert [doc.text[a.start : a.end] for a in marked] == ["thirty"]
    (origin,) = doc.origins_of(at, at + 6)
    assert isinstance(dict(origin.attributes)["x0"], float)


def test_misread_label_is_mended_in_the_label_not_in_the_text() -> None:
    doc = read_pdf(pdf(PAGE), ocr="always", engine=FakeEngine(*LINES))
    clauses = [b.label for b in doc.blocks if b.label]
    assert [c.full for c in clauses] == ["1", "1.1", "1.2"]
    assert clauses[1].text == "l.1"
    assert clauses[1].origin == "inferred"
    assert "l.1\t" in doc.text


@pytest.mark.parametrize(
    ("numbers", "indent", "expected"),
    [
        (["1.", "2.1", "3.", "4."], 0, "2"),
        (["1.", "2.1", "3.", "4."], 24, "2.1"),
        (["2.", "2.1", "2.2", "3."], 0, "2.1"),
        (["1.", "2.1", "2.2", "3."], 0, "2.1"),
        (["1.", "2.1", "4.", "5."], 0, "2.1"),
    ],
)
def test_disputed_clause_numbers_need_support_from_both_neighbours(
    numbers: list[str], indent: int, expected: str
) -> None:
    class Two(FakeEngine):
        def read(self, picture: Any) -> list[OcrWord]:
            return [
                replace(w, confidence=0.6, other="2.") if w.text == "2.1" else w
                for w in super().read(picture)
            ]

    lines = [
        (
            72 + (indent if n == "2.1" else 0),
            100 + 35 * i,
            f"{n} The Supplier must return the goods.",
        )
        for i, n in enumerate(numbers)
    ]
    doc = read_pdf(pdf(PAGE), ocr="always", engine=Two(*lines), limits=None)
    label = next(b.label for b in doc.blocks if b.label and b.label.text == "2.1")
    assert label.full == expected
    assert label.origin == ("inferred" if expected == "2" else "typed")
    start = doc.text.index("2.1")
    (origin,) = doc.origins_of(start, start + 3)
    assert dict(origin.attributes)["other_reading"] == "2."


def test_digital_pages_are_not_sent_to_ocr() -> None:
    class Never:
        def read(self, picture: Any) -> list[OcrWord]:
            raise AssertionError

    assert "deliver the goods" in read_pdf(pdf(PAGE), engine=Never()).text


def test_page_where_nothing_is_found() -> None:
    doc = read_pdf(pdf(PAGE), ocr="always", engine=FakeEngine())
    assert doc.text == ""


def test_real_engine() -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    lines = [t for _, _, t in LINES]
    page = paragraph(72, 100, lines[0].replace("Seller", "Supplier"), size=11, font="F3")
    doc = read_pdf(pdf(page), ocr="always")
    assert "The Supplier shall deliver the goods to the Buyer" in doc.text
    assert [b.label.full for b in doc.blocks if b.label] == ["1"]


def test_engine_may_read_files_itself() -> None:
    class Reading(FakeEngine):
        def read(self, picture: Any) -> list[OcrWord]:
            read_pdf(pdf(PAGE))
            return super().read(picture)

    done: list[str] = []
    task = threading.Thread(
        target=lambda: done.append(read_pdf(pdf(PAGE), ocr="always", engine=Reading(*LINES)).text),
        daemon=True,
    )
    task.start()
    task.join(20)
    assert done


def test_text_of_the_file_is_kept_if_the_picture_gives_less() -> None:
    cover = "q 612 0 0 792 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \xff EI Q\n"
    long = PAGE + "".join(text(x, y + 100, t) for x, y, t in LINES)
    doc = read_pdf(pdf(long + cover), engine=FakeEngine())
    assert "deliver the goods" in doc.text
    assert "pdf.old_text_layer" in [i.code for i in doc.issues]


def _typed_page() -> Any:
    """Draw 24 lines of words on white."""
    page = np.full((1400, 1000, 3), 255, np.uint8)
    for i in range(24):
        words = "The Buyer shall pay the price in full on time"
        cv2.putText(page, words, (90, 120 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return page


def test_straight_page_is_left_alone() -> None:
    assert _bend(_typed_page()) is None


def test_bent_page_is_flattened() -> None:
    page = _typed_page()
    across, down = np.meshgrid(np.arange(1000, dtype=np.float32), np.arange(1400, dtype=np.float32))
    drop = 60 * np.exp(-across / 250)  # the left side hangs down, as near a binding
    bent = cv2.remap(page, across, down - drop, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    found = _bend(bent)
    assert found is not None
    assert _bend(flatten(bent, found)) is None
    # Between the start and the middle of a line, the paper drops by this much.
    at = found.drop(np.array([100.0, 600.0]), np.array([700.0, 700.0]))
    assert at[0] - at[1] == pytest.approx(60 * (np.exp(-0.4) - np.exp(-2.4)), abs=6)


class _Lines:
    """Stands in for RapidOCR: it misses one line, and reads it when shown where it is."""

    def __call__(self, picture: Any, *, use_det: bool = True, **_: Any) -> Any:
        if not use_det:
            word = SimpleNamespace(
                words=[list("4.2")], word_cols=[[1, 3, 4]], char_confs=[[0.99, 0.98, 0.99]]
            )
            word.line_txt_len = 6
            return SimpleNamespace(txts=("4.2",), word_results=(word,))
        box = [(200, 90), (900, 90), (900, 130), (200, 130)]
        line = [("shall", 0.99, box)]
        return SimpleNamespace(boxes=[box], txts=("shall",), word_results=(line,))


def test_number_that_was_passed_over_is_read() -> None:
    page = np.full((400, 1000, 3), 255, np.uint8)
    cv2.putText(page, "4.2", (90, 122), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(page, "shall", (210, 122), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    engine = RapidOcr.__new__(RapidOcr)
    engine._engine = _Lines()
    words = engine.read(page)
    assert [w.text for w in words] == ["shall", "4.2"]
    left, right = words[1].corners[0][0], words[1].corners[1][0]
    assert 60 < left < 100
    assert 130 < right < 180


def test_doubtful_words_are_marked() -> None:
    class Unsure(FakeEngine):
        def read(self, picture: Any) -> list[OcrWord]:
            words = super().read(picture)
            return [replace(w, confidence=0.6) if w.text == "thirty" else w for w in words]

    doc = read_pdf(pdf(PAGE), ocr="always", engine=Unsure(*LINES))
    marked = [a for a in doc.annotations if a.kind == "reading.doubtful"]
    assert [doc.text[a.start : a.end] for a in marked] == ["thirty"]
    at = doc.text.index("thirty")
    risk, sure = reading_risk(doc, at, at + 11), reading_risk(doc, at + 7, at + 11)
    assert risk is not None
    assert sure is not None
    assert risk > 0.3 > sure > 0
    assert reading_risk(read_pdf(pdf(PAGE)), 0, 20) is None


ROWS = (
    ("SL1", "Priority one incidents fixed", "95%", "5%"),
    ("SL2", "Calls answered in time", "90%", "2%"),
    ("SL3", "Portal is available", "99%", "4%"),
    ("SL4", "Monthly report delivered", "98%", "1%"),
)


def _table_lines(top: float, head: tuple[tuple[float, str], ...]) -> list[tuple[float, float, str]]:
    lines = [(x, top, word) for x, word in head]
    for index, row in enumerate(ROWS, 1):
        lines += [(x, top + 16 * index, c) for x, c in zip((72, 110, 300, 360), row, strict=True)]
    return lines


def _rows_read(lines: list[tuple[float, float, str]]) -> list[list[str]]:
    page = "".join(text(x, y, t) for x, y, t in lines)
    doc = read_pdf(pdf(page), ocr="always", engine=FakeEngine(*lines))
    (table,) = [b for b in doc.blocks if b.kind == "table"]
    return [
        [doc.text[c.start : c.end].strip() for c in doc.children(row.id)]
        for row in doc.children(table.id)
    ]


def test_table_without_rules_in_a_scan() -> None:
    head = ((72, "Ref"), (110, "Service level"), (300, "Target"), (360, "Credit"))
    rows = _rows_read([*LINES, *_table_lines(240, head)])
    assert rows == [["Ref", "Service level", "Target", "Credit"], *map(list, ROWS)]


def test_misread_line_numbers_stay_out_of_a_table() -> None:
    head = ((72, "Ref"), (110, "Service level"), (300, "Target"), (360, "Credit"))
    wrapped = ("The Contractor shall meet the levels", "that are set out in the table below.")
    prose = [(72, 100 + 16 * i, wrapped[i % 2]) for i in range(6)]
    lines = [*prose, *_table_lines(196, head)]
    seen = ["1", "2", "3", "4", "11", "6", "7", "14", "9", "10", "11"]  # 5 and 8 are misread
    lines += [(50, 100 + 16 * i, n) for i, n in enumerate(seen)]
    assert [r[0] for r in _rows_read(lines)] == ["Ref", "SL1", "SL2", "SL3", "SL4"]


def test_the_page_is_handed_over_in_one_piece() -> None:
    """OpenCV would copy a mirrored view of the page again for each line that it cuts out."""
    seen: list[Any] = []

    def recognise(picture: Any, **_: Any) -> Any:
        seen.append(picture)
        return SimpleNamespace(boxes=None, word_results=None)

    engine = object.__new__(RapidOcr)
    engine._engine = recognise
    page = np.zeros((40, 30, 3), np.uint8)
    page[:, :, 0] = 200
    assert engine.read(page) == []
    assert all(p.flags["C_CONTIGUOUS"] and p[0, 0].tolist() == [0, 0, 200] for p in seen)
    assert seen
