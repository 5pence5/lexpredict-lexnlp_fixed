"""Errors raised by the Word reader. No message contains document text."""

from __future__ import annotations

from lexnext import CoreError


class WordReadError(CoreError, ValueError):
    """The file cannot be read as a Word document. ``code`` says why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return self.message
