"""The path for scanned pages, with a stand-in for the OCR engine."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from .makepdf import paragraph, pdf, text

pytest.importorskip("pypdfium2")
cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from lexnext.readers.pdf import OcrWord, RapidOcr, read_pdf  # noqa: E402
from lexnext.readers.pdf._bent import flatten  # noqa: E402
from lexnext.readers.pdf.ocr import _bend  # noqa: E402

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
