"""The path for scanned pages, with a stand-in for the OCR engine."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from .makepdf import paragraph, pdf, text

pytest.importorskip("pypdfium2")
pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from lexnext.readers.pdf import OcrWord, read_pdf  # noqa: E402

SCALE = 200 / 72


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


def test_misread_label_is_mended_in_the_label_not_in_the_text() -> None:
    doc = read_pdf(pdf(PAGE), ocr="always", engine=FakeEngine(*LINES))
    clauses = [b.label for b in doc.blocks if b.label]
    assert [c.full for c in clauses] == ["1", "1.1", "1.2"]
    assert clauses[1].text == "l.1"
    assert clauses[1].origin == "inferred"
    assert "l.1\t" in doc.text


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
