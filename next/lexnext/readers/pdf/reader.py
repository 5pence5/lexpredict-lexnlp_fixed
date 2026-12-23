# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
"""The entry point of the PDF reader."""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from lexnext.core.document import DocScalar, Document
from lexnext.core.model import Issue

from ._build import build
from ._columns import read_regions
from ._digital import PageFacts, read_digital
from ._flow import read_flow
from ._furniture import take_furniture
from ._page import Line, Page, Table
from ._tables import open_tables, ruled_tables

if TYPE_CHECKING:
    from .ocr import OcrEngine


class PdfMissingError(RuntimeError):
    """The library that opens PDF files is not installed."""


class PdfReadError(ValueError):
    """The file cannot be opened. ``code`` is ``pdf.damaged`` or ``pdf.password``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


_PASSWORD_ERROR: Final = 4
_PDFIUM: Final = threading.Lock()
"""PDFium must not be called by two threads at once. Use processes to read files side by side."""

type OcrMode = Literal["auto", "never", "always"]

_LABEL_LIKE: Final = re.compile(
    r"(?:(?:article|section|clause|part|schedule|exhibit|annex|appendix|stage|phase|step|item|lot|option)\s+)?"
    r"(?:\(?[A-Za-z0-9]{1,5}\)|[\dA-Za-z]{1,4}\.?|(?:[A-Za-z]\.?)?\d+(?:\s?\.\s?\d+)*[.:]?|[\u2022\u25cf\u25aa\u2013*-])",
    re.IGNORECASE,
)


def read_pdf(
    source: str | os.PathLike[str] | bytes,
    *,
    password: str | None = None,
    ocr: OcrMode = "auto",
    engine: OcrEngine | None = None,
    pages: Sequence[int] | None = None,
) -> Document:
    """Read a contract from a PDF file.

    The text comes back in reading order, without headers and footers in the
    middle. Clauses, headings, tables and notes are blocks. Every word has an
    origin with its page and its box in points from the top left of the page.

    Args:
        source: A path, or the bytes of the file.
        password: For files that need one to open.
        ocr: ``auto`` reads pages from their picture when they have no text that
            can be trusted. ``never`` uses only the text in the file. ``always``
            reads every page from its picture.
        engine: What reads pictures. The default is RapidOCR, if it is installed.
        pages: Page numbers to read, from 1. The default is all of them.
    """
    try:
        import pypdfium2  # noqa: PLC0415
    except ImportError as error:
        raise PdfMissingError("install the extra 'pdf' to read PDF files") from error

    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    name = None if isinstance(source, bytes) else Path(source).name
    with _PDFIUM:
        try:
            document = pypdfium2.PdfDocument(data, password=password)
        except pypdfium2.PdfiumError as error:
            if getattr(error, "err_code", None) == _PASSWORD_ERROR:
                raise PdfReadError("pdf.password", "the file needs a password") from error
            raise PdfReadError("pdf.damaged", "the file is damaged or is not a PDF") from error
        try:
            wanted = range(len(document)) if pages is None else [n - 1 for n in pages]
            if any(not 0 <= n < len(document) for n in wanted):
                raise ValueError(f"page numbers must be from 1 to {len(document)}")
            issues: list[Issue] = []
            read = [_read_page(document, n, ocr, engine, issues) for n in wanted]
            count = len(document)
        finally:
            document.close()
    return assemble(read, issues, source_id=name, page_count=count)


def _read_page(
    document: Any, index: int, mode: OcrMode, engine: OcrEngine | None, issues: list[Issue]
) -> Page:
    page, facts = read_digital(document, index)
    if mode == "never" or (mode == "auto" and _trusted(page, facts)):
        if not page.words and facts.image_share > 0.3:
            issues.append(Issue("pdf.no_text", f"page {index + 1} is a picture and was not read"))
        return page
    from .ocr import OcrMissingError, read_scan  # noqa: PLC0415

    try:
        return read_scan(document, index, engine, issues)
    except OcrMissingError:
        if mode == "always":
            raise
        code = "pdf.ocr_missing" if not page.words else "pdf.old_text_layer"
        issues.append(
            Issue(code, f"page {index + 1} is a scan, and no OCR engine is installed to read it")
        )
        return page


def _trusted(page: Page, facts: PageFacts) -> bool:
    if facts.characters == 0:
        return facts.image_share < 0.3
    if facts.broken_share > 0.1:
        return False
    if page.source == "text-layer":
        return False
    # A stamp or a page number on top of a scan is not the text of the page.
    return not (facts.image_share > 0.7 and facts.characters < 200)


def assemble(
    pages: Sequence[Page],
    issues: Sequence[Issue] = (),
    *,
    source_id: str | None = None,
    page_count: int | None = None,
) -> Document:
    """Turn pages of words into a document. This is the part that OCR and digital pages share."""
    notes = list(issues)
    furniture = take_furniture(pages)
    regions: list[list[Line | Table]] = []
    for page in pages:
        tables = ruled_tables(page)
        regions += [open_tables(r.items, _LABEL_LIKE) for r in read_regions(page.words, tables)]
    flow = read_flow(regions)
    left_out = {
        k: sorted({f.page for f in furniture if f.kind == k})
        for k in ("stamp", "line_number", "typed_rule")
    }
    for kind, where in left_out.items():
        if where:
            notes.append(
                Issue(f"pdf.{kind}_removed", f"left out on pages {', '.join(map(str, where))}")
            )
    metadata: dict[str, DocScalar] = {"format": "pdf", "pages": page_count or len(pages)}
    for page in pages:
        metadata[f"page.{page.number}.source"] = page.source
    return build(pages, flow, furniture, notes, source_id=source_id, metadata=metadata)
