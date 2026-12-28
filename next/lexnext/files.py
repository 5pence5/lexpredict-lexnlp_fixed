"""Opens a file as a :class:`~lexnext.Document`, whatever its format."""

from __future__ import annotations

import codecs
import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

from lexnext.core.document import Document
from lexnext.core.errors import CoreError

ROOT_PACKAGE: Final = __name__.split(".", maxsplit=1)[0]

# Suffix, module below ``readers`` and function. Modules load when first needed.
READERS: Final = {
    ".docx": ("word", "read_docx"),
    ".pdf": ("pdf", "read_pdf"),
    ".html": ("html", "read_html"),
    ".htm": ("html", "read_html"),
}
_SAVE_AS: Final = "; open it in a word processor and save it as .docx"
_ADVICE: Final = dict.fromkeys((".doc", ".rtf", ".odt", ".pages"), _SAVE_AS)
TEXT_SUFFIXES: Final = frozenset({".txt", ".text", ".md", ""})


class UnreadableFileError(CoreError, ValueError):
    """The file is not in a format that can be read."""


def readable_suffixes() -> tuple[str, ...]:
    """Return the file name endings that :func:`open_document` accepts."""
    found = [suffix for suffix, (name, _) in READERS.items() if _find_reader(name)]
    return tuple(sorted({*found, *TEXT_SUFFIXES} - {""}))


def _find_reader(name: str) -> bool:
    return importlib.util.find_spec(f"{ROOT_PACKAGE}.readers.{name}") is not None


def open_document(path: str | Path, *, encoding: str = "utf-8") -> Document:
    """Read a text, Word, PDF or HTML file. The path becomes the document's ``source_id``.

    Line endings are kept, so positions match the file.

    Args:
        path: The file. Its ending says what it is.
        encoding: How a text file was saved. Older Windows programs often used
            ``cp1252``. Word and PDF files say it themselves.

    Raises:
        UnreadableFileError: The format is not supported, or a text file has another encoding.
        ImportError: A PDF file needs a package that is not installed. The message names it.
    """
    file = Path(path)
    suffix = file.suffix.lower()
    if file.is_dir():
        raise UnreadableFileError(f"{file.name} is a folder; open the files in it one by one")
    if suffix in READERS:
        name, function = READERS[suffix]
        if not _find_reader(name):
            raise UnreadableFileError(f"this installation has no reader for {suffix} files")
        module = importlib.import_module(f"{ROOT_PACKAGE}.readers.{name}")
        read = cast("Callable[[Path], Document]", getattr(module, function))
        document = read(file)  # readers name the file without its folder
        return Document(
            document.text,
            str(path),
            blocks=document.blocks,
            annotations=document.annotations,
            origins=document.origins,
            issues=document.issues,
            metadata=document.metadata,
        )
    if suffix not in TEXT_SUFFIXES:
        raise UnreadableFileError(
            f"cannot read {suffix} files; supported: {', '.join(readable_suffixes())}"
            f"{_ADVICE.get(suffix, '')}"
        )
    return Document(_read_text(file.read_bytes, file.name, encoding), str(path))


def _read_text(read: Callable[[], bytes], source: str, encoding: str) -> str:
    """Apply the same encoding, byte positions and checks to files and standard input."""
    try:
        # A mark at the start of a UTF-8 file is not part of its text.
        used = "utf-8-sig" if codecs.lookup(encoding).name == "utf-8" else encoding
        data = read()
        text = data.decode(used)
    except LookupError:
        # Some registered codecs, such as base64, do not decode bytes to text.
        raise UnreadableFileError(f"unknown encoding {encoding!r} for text") from None
    except UnicodeDecodeError as error:
        name = "UTF-8" if used == "utf-8-sig" else encoding
        utf16 = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        likely = "utf-16" if utf16 else "cp1252"
        advice = f"; try the encoding {likely!r}" if likely != encoding else ""
        raise UnreadableFileError(
            f"{source} is not {name} text (first problem at byte {error.start}){advice}"
        ) from None
    if "\0" in text:
        raise UnreadableFileError(f"{source} looks like a binary file, not text")
    return text
