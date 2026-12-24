# SPDX-License-Identifier: MIT
"""Lists the contracts in folders, and says which files were passed over."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from lexnext.files import readable_suffixes

LOOKS_LIKE_A_CONTRACT: Final = {
    ".doc": "save it as .docx in Word",
    ".docm": "save it as .docx in Word",
    ".dot": "save it as .docx in Word",
    ".dotx": "save it as .docx in Word",
    ".rtf": "save it as .docx in Word",
    ".odt": "save it as .docx",
    ".wpd": "save it as .docx",
    ".pages": "export it as .docx",
    ".html": "save it as .txt or PDF",
    ".htm": "save it as .txt or PDF",
    ".eml": "save the attached contract as a file",
    ".msg": "save the attached contract as a file",
    ".zip": "unpack it first",
    ".tif": "save the scan as PDF",
    ".tiff": "save the scan as PDF",
    ".jpg": "save the scan as PDF",
    ".jpeg": "save the scan as PDF",
    ".png": "save the scan as PDF",
}
"""Files that may well hold a contract but cannot be read, and what to do about it."""


@dataclass(frozen=True, slots=True)
class Listed:
    """One file to read, or the reason why it is not read."""

    path: Path
    name: str
    """The path below the folder it was found in, with forward slashes."""
    problem: str | None = None


@dataclass(slots=True)
class Listing:
    """What stands in the folders."""

    files: list[Listed] = field(default_factory=list)
    passed_over: Counter[str] = field(default_factory=Counter)
    """How many files have an ending that no contract has, by ending."""
    closed: list[str] = field(default_factory=list)
    """Folders that could not be opened."""


def list_contracts(paths: Sequence[str | Path]) -> Listing:
    """List the files below ``paths`` in a fixed order. Links to folders are not followed."""
    listing = Listing()
    known = frozenset(readable_suffixes())
    several = len(paths) > 1
    seen: set[str] = set()
    for given in map(Path, paths):
        if not given.is_dir():
            _add(listing, known, seen, given, given.name, named=True)
            continue

        def cannot_open(error: OSError) -> None:
            listing.closed.append(f"{error.filename}: {error.strerror}")

        prefix = f"{given.resolve().name}/" if several else ""
        for folder, inside, names in os.walk(given, onerror=cannot_open):
            inside[:] = sorted(n for n in inside if not n.startswith("."))
            for name in sorted(names):
                path = Path(folder, name)
                shown = prefix + path.relative_to(given).as_posix()
                _add(listing, known, seen, path, shown, named=False)
    return listing


def _add(
    listing: Listing, known: frozenset[str], seen: set[str], path: Path, name: str, *, named: bool
) -> None:
    """Sort one file into those to read, those to report and those to count."""
    # Word leaves lock files such as ~$contract.docx next to open documents.
    if not named and path.name.startswith(("~$", ".")):
        return
    while name in seen:
        name += " (again)"
    suffix = path.suffix.lower()
    problem = None
    if suffix not in known:
        if advice := LOOKS_LIKE_A_CONTRACT.get(suffix):
            problem = f"{suffix} files cannot be read: {advice}"
        elif named:
            problem = f"{suffix or 'such'} files cannot be read"
        else:
            listing.passed_over[suffix or "(none)"] += 1
            return
    elif not path.is_file():
        problem = "there is no such file" if not path.exists() else "not an ordinary file"
    seen.add(name)
    listing.files.append(Listed(path, name, problem))
