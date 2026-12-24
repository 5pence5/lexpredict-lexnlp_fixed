"""Decides which files may be read: contracts inside the folders a person named."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final, final

from .show import file_name

SUFFIXES: Final = (".docx", ".md", ".pdf", ".text", ".txt")
MOST_BYTES: Final = 60_000_000
_MOST_SEEN: Final = 50_000
"""Files looked at in one listing, so that a huge folder cannot keep the server busy."""


class RefusedError(ValueError):
    """The request cannot be met. The message is written for the assistant to act on."""


@final
class Folders:
    """The folders a person allowed. Nothing outside them is ever opened.

    Links are followed first and checked afterwards, so a link inside a folder cannot
    lead out of it. Hidden files are left alone.
    """

    def __init__(self, folders: Iterable[str | os.PathLike[str]]) -> None:
        """Take the allowed folders. Each must exist.

        A whole disk or home folder is refused, because it holds far more than contracts.
        """
        roots: list[Path] = []
        given: list[Path] = []
        for folder in folders:
            path = Path(os.path.abspath(Path(folder).expanduser()))
            if not path.is_dir():
                raise RefusedError(f"{path} is not a folder")
            real = path.resolve()
            if real == Path(real.anchor) or Path.home().resolve().is_relative_to(real):
                raise RefusedError(
                    f"{path} holds far more than contracts; name a folder further down"
                )
            if real not in roots:
                roots.append(real)
            given.append(path)
        if not roots:
            raise RefusedError("name at least one folder with contracts")
        self.roots: Final = tuple(roots)
        self._given: Final = tuple(dict.fromkeys((*roots, *given)))

    def find(self, name: str) -> Path:
        """Return the file that a name or path stands for, or raise ``RefusedError``."""
        if not name.strip() or "\0" in name:
            raise RefusedError("give the name of a contract, as list_contracts shows it")
        if "\ufffd" in name:  # as shown, but perhaps not as the file is really called
            return self._only([p for p in self._walk() if self.name(p) == name])
        asked = Path(name)
        if asked.is_absolute() or asked.drive or asked.root:
            found = self._inside(asked)
            if found is None:
                raise RefusedError("that file is not there, or not in the folders allowed here")
            return found
        places = [p for root in self.roots if (p := self._inside(root / asked)) is not None]
        if not places and len(asked.parts) == 1:
            wanted = name.casefold()
            places = [p for p in self._walk() if p.name.casefold() == wanted]
        return self._only(places)

    def _only(self, places: list[Path]) -> Path:
        places = list(dict.fromkeys(places))
        if not places:
            raise RefusedError(
                "no contract of that name in the folders allowed here; list_contracts shows them"
            )
        if len(places) > 1:
            names = dict.fromkeys(self.name(p) for p in places)
            if len(names) < len(places):
                raise RefusedError(
                    "several files have names that look the same; ask the person to rename them"
                )
            shown = "; ".join([*names][:5])
            raise RefusedError(f"several files have that name, so give one of these: {shown}")
        return places[0]

    def name(self, path: Path) -> str:
        """Return the shortest name that :meth:`find` takes for a file.

        Characters that a person cannot see, or that are not UTF-8, are shown as U+FFFD.
        """
        one = len(self.roots) == 1
        return file_name(path.relative_to(self.roots[0]).as_posix() if one else str(path))

    def files(self) -> list[Path]:
        """Return the contracts in the folders, in a fixed order."""
        return sorted(dict.fromkeys(self._walk()))

    def _inside(self, path: Path) -> Path | None:
        """Return the real path of a readable file in the folders, or ``None``."""
        # First by its words alone. On Windows, only looking at a path such as
        # \\server\share\x.txt already sends the person's sign-in to that server.
        plain = Path(os.path.normpath(path))
        if not any(plain.is_relative_to(root) for root in self._given):
            return None
        try:
            real = plain.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return None
        return real if self._allowed(real) else None

    def _allowed(self, real: Path) -> bool:
        root = next((r for r in self.roots if real.is_relative_to(r)), None)
        if root is None or real.suffix.lower() not in SUFFIXES:
            return False
        if any(part.startswith((".", "~$")) for part in real.relative_to(root).parts):
            return False
        return real.is_file()

    def _walk(self) -> Iterator[Path]:
        seen = 0
        for root in self.roots:
            for folder, inner, names in os.walk(root, followlinks=False):
                inner[:] = sorted(n for n in inner if not n.startswith("."))
                for name in sorted(names):
                    seen += 1
                    if seen > _MOST_SEEN:
                        return
                    if name.lower().endswith(SUFFIXES):
                        found = self._inside(Path(folder, name))
                        if found is not None:
                            yield found
