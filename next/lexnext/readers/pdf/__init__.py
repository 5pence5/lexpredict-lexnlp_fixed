"""Reads contracts from PDF files, digital or scanned."""

from __future__ import annotations

from ._apart import Limits
from .doubt import reading_risk
from .ocr import OcrEngine, OcrMissingError, OcrWord, RapidOcr
from .reader import PdfMissingError, PdfReadError, read_pdf

__all__ = [
    "Limits",
    "OcrEngine",
    "OcrMissingError",
    "OcrWord",
    "PdfMissingError",
    "PdfReadError",
    "RapidOcr",
    "read_pdf",
    "reading_risk",
]
