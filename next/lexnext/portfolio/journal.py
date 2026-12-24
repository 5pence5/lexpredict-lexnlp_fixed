# SPDX-License-Identifier: MIT
"""Remembers finished contracts, so that a run that was stopped goes on where it was.

One line of JSON for each contract, added the moment it is finished. A contract is known
by its content, so a file that was moved or renamed is not read again, and one that was
changed is. The file holds passages of the contracts: keep it where they may be kept.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Collection
from pathlib import Path
from typing import IO, Any, Final, Self, final

from .cells import Row, row_from_json, row_to_json

_MARK: Final = "contract-progress/1"


class NotAJournalError(ValueError):
    """The file exists and is something else, so it is left alone."""


@final
class Journal:
    """Finished rows by content. Without a path it only remembers them for this run."""

    def __init__(self, path: Path | None, settings: str) -> None:
        """Read what is there.

        Args:
            path: The file. Its folder must exist.
            settings: Rows made with other settings, or another version, are not used.
        """
        self.path: Final = path
        self._settings: Final = settings
        self._rows: Final[dict[str, Row]] = {}
        self._out: IO[str] | None = None
        if path is None:
            return
        kept = self._read(path)
        if kept is None:
            write_whole(path, self._header().encode())
        # Whoever stopped in the middle of a line left it without an end.
        self._out = _open_private(path, "a")
        self._out.write("\n")

    def _header(self) -> str:
        return json.dumps({"format": _MARK, "settings": self._settings}) + "\n"

    def _read(self, path: Path) -> bool | None:
        """Load the rows. Return ``None`` when the file has to be started afresh."""
        try:
            with path.open(encoding="utf-8", errors="replace") as lines:
                first = lines.readline()
                if not first.strip():
                    return None
                head = _load(first)
                if head is None or head.get("format") != _MARK:
                    raise NotAJournalError(f"{path} is not a progress file; it was left alone")
                if head.get("settings") != self._settings:
                    return None
                for line in lines:
                    data = _load(line)
                    with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):
                        if data:
                            self._rows[data["content"]] = row_from_json(data["row"])
        except FileNotFoundError:
            return None
        return True

    def get(self, content: str) -> Row | None:
        """Return the row of a file with this content, if it was read before."""
        return self._rows.get(content)

    def add(self, content: str, row: Row) -> None:
        """Remember a row, on disk at once."""
        self._rows[content] = row
        if self._out is not None:
            self._out.write(_line(content, row))
            self._out.flush()

    def close(self, keep: Collection[str] | None = None) -> None:
        """Stop writing. With ``keep``, forget every other content, also on disk."""
        if self._out is None or self.path is None:
            return
        self._out.close()
        self._out = None
        if keep is not None:
            lines = [_line(content, self._rows[content]) for content in keep]
            write_whole(self.path, (self._header() + "".join(lines)).encode())

    def __enter__(self) -> Self:
        """Return the journal itself."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the file and keep everything in it."""
        self.close()


def _line(content: str, row: Row) -> str:
    return json.dumps({"content": content, "row": row_to_json(row)}) + "\n"


def _load(line: str) -> dict[str, Any] | None:
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _open_private(path: Path, mode: str) -> IO[str]:
    """Open a file that only its owner can read, where the system knows owners."""

    def opener(name: str, flags: int) -> int:
        return os.open(name, flags, 0o600)

    return open(path, mode, encoding="utf-8", opener=opener)


def write_whole(path: Path, data: bytes) -> None:
    """Write a file so that a crash leaves either the old one or the new one."""
    draft = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        with open(draft, "wb", opener=lambda n, f: os.open(n, f, 0o600)) as out:
            out.write(data)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


__all__ = ["Journal", "NotAJournalError", "write_whole"]
