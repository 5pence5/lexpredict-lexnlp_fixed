"""Opens a file as a :class:`~lexnext.Document`, whatever its format."""

from __future__ import annotations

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
}
TEXT_SUFFIXES: Final = frozenset({".txt", ".text", ".md", ""})


class UnreadableFileError(CoreError, ValueError):
    """The file is not in a format that can be read."""


def readable_suffixes() -> tuple[str, ...]:
    """Return the file name endings that :func:`open_document` accepts."""
    found = [suffix for suffix, (name, _) in READERS.items() if _find_reader(name)]
    return tuple(sorted({*found, *TEXT_SUFFIXES} - {""}))


def _find_reader(name: str) -> bool:
    return importlib.util.find_spec(f"{ROOT_PACKAGE}.readers.{name}") is not None


def open_document(path: str | Path) -> Document:
    """Read a text, Word or PDF file. The path becomes the document's ``source_id``.

    Text files must be UTF-8. Line endings are kept, so positions match the file.
    """
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix in READERS:
        name, function = READERS[suffix]
        if not _find_reader(name):
            raise UnreadableFileError(f"this installation has no reader for {suffix} files")
        module = importlib.import_module(f"{ROOT_PACKAGE}.readers.{name}")
        read = cast("Callable[[Path], Document]", getattr(module, function))
        document = read(file)
        if document.source_id is not None:
            return document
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
        )
    try:
        text = file.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UnreadableFileError(
            f"{file.name} is not UTF-8 text (first problem at byte {error.start})"
        ) from None
    if "\0" in text:
        raise UnreadableFileError(f"{file.name} looks like a binary file, not text")
    return Document(text, str(path))
