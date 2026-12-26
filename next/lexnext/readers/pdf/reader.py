# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
"""The entry point of the PDF reader."""

from __future__ import annotations

import os
import re
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import chain, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from lexnext.core.document import DocScalar, Document
from lexnext.core.model import Issue
from lexnext.readers._apart import CRASHED, TOO_SLOW, document_from

from ._apart import Limits, read_pdf_apart
from ._build import build
from ._columns import read_regions
from ._digital import PageFacts, read_digital
from ._flow import read_flows
from ._furniture import take_furniture
from ._page import Line, Page, Table
from ._tables import open_tables, ruled_tables, words_in_tables

if TYPE_CHECKING:
    from .ocr import OcrEngine


class PdfMissingError(ImportError, RuntimeError):
    """The library that opens PDF files is not installed."""


class PdfReadError(ValueError):
    """The file cannot be opened. ``code`` says why, such as ``pdf.password``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


_PASSWORD_ERROR: Final = 4
_PDFIUM: Final = threading.Lock()
"""PDFium must not be called by two threads at once. OCR runs without this lock."""

_LIMITS: Final = Limits()

type OcrMode = Literal["auto", "never", "always"]

_LABEL_LIKE: Final = re.compile(
    r"(?:(?:article|section|clause|part|schedule|exhibit|annex|appendix|stage|phase|step|item|lot|option)\s+)?"
    r"(?:\(?[A-Za-z0-9]{1,5}\)|[\dA-Za-z]{1,4}\.?|(?:[A-Za-z]\.?)?\d+(?:\s?\.\s?(?:\d+|[A-Za-z]))*[.:]?|[\u2022\u25cf\u25aa\u2013*-])",
    re.IGNORECASE,
)


_INSTALL: Final = (
    'reading PDF files needs one more package: pip install "pypdfium2>=5.0" (the extra "pdf")'
)


def read_pdf(
    source: str | os.PathLike[str] | bytes,
    *,
    password: str | None = None,
    ocr: OcrMode = "auto",
    engine: OcrEngine | None = None,
    pages: Sequence[int] | None = None,
    limits: Limits | None = _LIMITS,
) -> Document:
    """Read a contract from a PDF file.

    The text comes back in reading order, without headers and footers in the
    middle. Clauses, headings, tables and notes are blocks. Every word has an
    origin with its page and its box from the top left of the page, in points
    unless the file sets a user unit of its own.

    Args:
        source: A path, or the bytes of the file.
        password: For files that need one to open.
        ocr: ``auto`` reads pages from their picture when they have no text that
            can be trusted. ``never`` uses only the text in the file. ``always``
            reads every page from its picture.
        engine: What reads pictures. The default is RapidOCR, if it is installed.
        pages: Page numbers to read in the given order, from 1, each once. The
            default is all of them. A gap in the body is marked with […].
        limits: A file can be made to freeze or crash what reads it. So each file is
            read in a process of its own, which is stopped when it uses too much
            time or memory. With an ``engine`` of your own, the file is first tried
            out in such a process without OCR. ``None`` turns this off, for files
            that you trust. It saves a fraction of a second a file, and more for scans.

    Raises:
        PdfReadError: The file is damaged, needs a password, or went over a limit.
    """
    try:
        import pypdfium2  # noqa: F401, PLC0415
    except ImportError as error:
        raise PdfMissingError(_INSTALL) from error

    if ocr not in {"auto", "never", "always"}:
        raise ValueError("ocr must be 'auto', 'never' or 'always'")
    selected = None if pages is None else list(pages)
    if selected is not None:
        if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in selected):
            raise ValueError("page numbers must be positive integers")
        if len(set(selected)) < len(selected):
            raise ValueError("a page number is given twice")
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    name = None if isinstance(source, bytes) else Path(source).name
    options: dict[str, Any] = {
        "password": password,
        "ocr": ocr,
        "pages": selected,
    }
    if limits is not None:
        answer = read_pdf_apart(data, {**options, "only_try": engine is not None}, limits)
        document = _checked(answer, name)
        if document is not None:
            return document
    return read_here(data, **options, engine=engine, name=name)


def read_here(
    data: bytes,
    *,
    password: str | None,
    ocr: OcrMode,
    pages: Sequence[int] | None,
    engine: OcrEngine | None,
    name: str | None = None,
    page_done: Callable[[], None] = lambda: None,
) -> Document:
    """Read a file in this process, without limits."""
    import pypdfium2  # noqa: PLC0415

    with _PDFIUM:
        try:
            document = pypdfium2.PdfDocument(data, password=password)
        except pypdfium2.PdfiumError as error:
            if getattr(error, "err_code", None) == _PASSWORD_ERROR:
                state = "needs a password" if password is None else "has another password"
                raise PdfReadError("pdf.password", f"the file {state}") from error
            raise PdfReadError("pdf.damaged", "the file is damaged or is not a PDF") from error
        count = len(document)
    try:
        wanted = range(count) if pages is None else [n - 1 for n in pages]
        if any(not 0 <= n < count for n in wanted):
            raise ValueError(f"page numbers must be from 1 to {count}")
        issues: list[Issue] = []
        page_done()
        read = []
        for n in wanted:
            read.append(_read_page(document, n, ocr, engine, issues))
            page_done()
    finally:
        with _PDFIUM:
            document.close()
    return assemble(read, issues, source_id=name, page_count=count)


_FAILURES: Final = {
    TOO_SLOW: "reading the file took longer than the limit",
    CRASHED: "the file broke the PDF library, or needed more memory than the limit",
}


def _checked(answer: dict[str, Any], name: str | None) -> Document | None:
    """Turn the answer of the other process into a document, an error, or nothing to report."""
    if "tried" in answer:
        return None
    if "document" in answer:
        return document_from(answer["document"], name)
    code = answer["error"]
    if code in _FAILURES:
        raise PdfReadError(f"pdf.{code}", _FAILURES[code])
    message = answer["message"]
    if code == "ValueError":
        raise ValueError(message)
    if code == "PdfMissingError":
        raise PdfMissingError(message)
    if code == "OcrMissingError":
        from .ocr import OcrMissingError  # noqa: PLC0415

        raise OcrMissingError(message)
    raise PdfReadError(code, message)


def _read_page(
    document: Any, index: int, mode: OcrMode, engine: OcrEngine | None, issues: list[Issue]
) -> Page:
    from pypdfium2 import PdfiumError  # noqa: PLC0415

    where = f"page {index + 1}"
    try:
        with _PDFIUM:
            page, facts = read_digital(document, index)
    except PdfiumError:
        issues.append(Issue("pdf.page_damaged", f"{where} is damaged and was left out"))
        return Page(index + 1, 595.0, 842.0)
    if mode == "always" or (mode == "auto" and not _trusted(page, facts)):
        page = _read_picture(document, index, page, facts, mode, engine, issues)
    elif facts.image_share > 0.3 and page.words:
        issues.append(Issue("pdf.picture_not_read", f"{where} has a large picture"))
    if page.source != "ocr":
        if facts.unshown_fields:
            message = f"{where} has a form field whose value is not shown, and was left out"
            issues.append(Issue("pdf.unshown_field", message))
        if facts.foreign:
            message = f"{where} has text written from right to left, and its order may be wrong"
            issues.append(Issue("pdf.right_to_left", message))
        if facts.unseen >= _UNSEEN and page.source == "digital":
            message = f"{where} has text that a person cannot see, and it is in the result"
            issues.append(Issue("pdf.unseen_text", message))
        if facts.cut_short:
            issues.append(Issue("pdf.too_complex", f"{where} has too many drawings to look at"))
    if not page.words and not page.stray and _has_marks(facts):
        issues.append(Issue("pdf.no_text", f"{where} is not empty, but no text was read from it"))
    return page


def _read_picture(
    document: Any,
    index: int,
    page: Page,
    facts: PageFacts,
    mode: OcrMode,
    engine: OcrEngine | None,
    issues: list[Issue],
) -> Page:
    from .ocr import OcrMissingError, default_engine, draw, read_scan  # noqa: PLC0415

    try:
        engine = engine or default_engine()
    except OcrMissingError:
        if mode == "always":
            raise
        code = "pdf.old_text_layer" if page.words else "pdf.ocr_missing"
        message = f"page {index + 1} is a scan, and no OCR engine is installed to read it"
        issues.append(Issue(code, message))
        return page
    with _PDFIUM:
        sheet = draw(document, index)
    # The engine runs without the lock, so other threads can read files meanwhile.
    found: list[Issue] = []
    scan = read_scan(sheet, index, engine, found)
    if (
        mode == "auto"
        and facts.broken_share <= _BROKEN
        and _letters(scan) < 0.5 * _letters(page)
        and _letters(page) >= _STAMP
    ):
        message = f"page {index + 1} could not be read from its picture, so its own text was used"
        issues.append(Issue("pdf.old_text_layer", message))
        return page
    issues += found
    return scan


_UNSEEN: Final = 4
"""Fewer letters than this that cannot be seen are left without a word."""
_BROKEN: Final = 0.1
_STAMP: Final = 200
"""Fewer characters than this on a page with a large picture are only a stamp on a scan."""


def _letters(page: Page) -> int:
    return sum(len(w.text) for w in page.words)


def _has_marks(facts: PageFacts) -> bool:
    return facts.characters > 0 or facts.image_share > 0.01 or facts.drawings > 0


def _trusted(page: Page, facts: PageFacts) -> bool:
    if facts.characters == 0:
        # A page of letters drawn as shapes is as unreadable as a picture.
        return facts.image_share < 0.05 and facts.drawings < 40
    if facts.broken_share > _BROKEN or page.source == "text-layer":
        return False
    return not (facts.image_share > 0.4 and facts.characters < _STAMP)


_STEP: Final = 4.0
"""Words of one line stand on one height, in points."""


def _mixed_pages(pages: Sequence[Page], regions: Sequence[Sequence[Line | Table]]) -> list[int]:
    """Return the pages where many words stand higher or lower than the next one in their line."""
    pairs: Counter[int] = Counter()
    steps: Counter[int] = Counter()
    for item in chain.from_iterable(regions):
        if isinstance(item, Line):
            words = [w for w in item.words if not w.raised]
            pairs[item.page] += max(0, len(words) - 1)
            steps[item.page] += sum(abs(a.base - b.base) > _STEP for a, b in pairwise(words))
    own = {page.number for page in pages if page.source != "ocr"}
    return sorted(n for n in own if pairs[n] >= 20 and steps[n] > 0.2 * pairs[n])


def assemble(
    pages: Sequence[Page],
    issues: Sequence[Issue] = (),
    *,
    source_id: str | None = None,
    page_count: int | None = None,
) -> Document:
    """Turn pages of words into a document. This is the part that OCR and digital pages share."""
    notes = list(issues)
    fixed = {i for page in pages for i in words_in_tables(page)}
    furniture = take_furniture(pages, fixed)
    regions: list[list[Line | Table]] = []
    for page in pages:
        tables = ruled_tables(page)
        regions += [open_tables(r.items, _LABEL_LIKE) for r in read_regions(page.words, tables)]
    notes += [
        Issue("pdf.mixed_lines", f"page {n} may have the words of different lines mixed together")
        for n in _mixed_pages(pages, regions)
    ]
    flows = read_flows(regions)
    left_out = {
        k: sorted({f.page for f in furniture if f.kind == k})
        for k in ("stamp", "line_number", "typed_rule")
    }
    for kind, where in left_out.items():
        if where:
            action = "moved to the end" if kind == "stamp" else "left out"
            notes.append(
                Issue(f"pdf.{kind}_removed", f"{action}, on page {', '.join(map(str, where))}")
            )
    metadata: dict[str, DocScalar] = {"format": "pdf", "pages": page_count or len(pages)}
    for page in pages:
        metadata[f"page.{page.number}.source"] = page.source
    return build(pages, flows, furniture, notes, source_id=source_id, metadata=metadata)
