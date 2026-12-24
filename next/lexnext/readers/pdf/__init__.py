"""Reads contracts from PDF files, digital or scanned."""

from __future__ import annotations

from ._apart import Limits
from .doubt import reading_risk
from .ocr import OcrEngine, OcrMissingError, OcrWord, RapidOcr
from .reader import PdfMissingError, PdfReadError, read_pdf
from .second import LocalModel, PageModel, SecondOpinion, SecondReaderError

__all__ = [
    "Limits",
    "LocalModel",
    "OcrEngine",
    "OcrMissingError",
    "OcrWord",
    "PageModel",
    "PdfMissingError",
    "PdfReadError",
    "RapidOcr",
    "SecondOpinion",
    "SecondReaderError",
    "read_pdf",
    "reading_risk",
]
