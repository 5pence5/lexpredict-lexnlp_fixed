"""What reading a PDF in a process of its own needs beyond :mod:`lexnext.readers._apart`.

PDFium is written in C++. A file made to break it can use up all memory, or end the process.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from lexnext.readers._apart import Answer, as_json, read_apart


@dataclasses.dataclass(frozen=True, slots=True)
class Limits:
    """What reading one file may use, at most."""

    seconds: float = 3600
    """For the whole file. A scan can take several seconds a page."""
    page_seconds: float = 120
    """For opening the file, and then for each page."""
    memory: int = 4_000_000_000
    """In bytes. It has no effect on Windows and macOS, which offer no such limit."""


class _Blind:
    """Stands in for an OCR engine when a file is only tried out."""

    name = "none"

    def read(self, picture: Any) -> list[Any]:  # noqa: ARG002
        """See nothing."""
        return []


def read_pdf_apart(data: bytes, options: dict[str, Any], limits: Limits) -> Answer:
    """Read a file in a new process. Return its answer, or the reason why there is none."""
    return read_apart(
        f"{__name__}:work",
        data,
        options,
        seconds=limits.seconds,
        memory=limits.memory,
        pause=limits.page_seconds,
    )


def work(data: bytes, options: dict[str, Any], alive: Callable[[], None]) -> Answer:
    """Read the file, in the other process."""
    from .ocr import OcrMissingError  # noqa: PLC0415
    from .reader import PdfMissingError, PdfReadError, read_here  # noqa: PLC0415

    only_try = options.pop("only_try")
    try:
        engine = _Blind() if only_try else None
        document = read_here(data, **options, engine=engine, page_done=alive)
    except PdfReadError as error:
        return {"error": error.code, "message": str(error)}
    except (PdfMissingError, OcrMissingError, ValueError) as error:
        return {"error": type(error).__name__, "message": str(error)}
    except ImportError as error:
        message = f"install the extra 'ocr' to read scanned pages ({error})"
        return {"error": "OcrMissingError", "message": message}
    return {"tried": True} if only_try else {"document": as_json(document)}
