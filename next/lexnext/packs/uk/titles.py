"""The table of UK legislation titles, numbers and paths."""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from importlib.resources import files

from lexnext import LazyResource

TOKEN = re.compile(r"\(?[Nn]os?\.(?=[0-9])|\(?[^\s(]+|\(")
_REGNAL_PATH_PARTS = 4
# The same instrument is listed under both types. The site treats the first as canonical.
_CANONICAL = {"nisi": "uksi", "wsi": "uksi"}


def normalise(token: str) -> str:
    """Reduce a word to the form used for comparing titles."""
    if token == "&":  # noqa: S105
        return "and"
    word = "".join(c for c in token.lower() if c.isalnum())
    return "northern ireland" if word == "ni" else word


def normalise_title(title: str) -> str:
    """Reduce a whole title to the form used for comparing titles."""
    words = [normalise(t) for t in TOKEN.findall(title)]
    if words and words[0] == "the":
        del words[0]
    return " ".join(w for w in words if w)


@dataclass(frozen=True, slots=True)
class Work:
    """One Act or instrument."""

    path: str
    """The path on legislation.gov.uk, such as ``ukpga/2006/46``."""
    title: str | None
    year: str | None
    ended: bool = False
    """True when the site marked it repealed or revoked on the day of the snapshot."""

    @property
    def type(self) -> str:
        """The type code, such as ``ukpga``."""
        return self.path.partition("/")[0]


class TitleTable:
    """Finds works by title, by number and by path."""

    def __init__(self, body: str) -> None:
        self._works: dict[str, Work] = {}
        self._by_title: dict[str, str | tuple[str, ...]] = {}
        self._regnal: dict[tuple[str, str, str], tuple[str, ...]] = {}
        last_words = set()
        for line in body.splitlines():
            path, year, ended, title = line.split("\t")
            parts = path.split("/")
            self._works[path] = Work(path, title or None, year or parts[1], bool(ended))
            if len(parts) == _REGNAL_PATH_PARTS:
                key = (parts[0], year, parts[-1])
                self._regnal[key] = (*self._regnal.get(key, ()), path)
            if not title:
                continue
            # Welsh instruments give the title in both languages.
            for name in title.split(" / "):
                norm = normalise_title(name)
                known = self._by_title.get(norm)
                if known is None:
                    self._by_title[norm] = path
                elif isinstance(known, str):
                    self._by_title[norm] = (known, path)
                else:
                    self._by_title[norm] = (*known, path)
                stem = norm.split(" ")
                if len(stem) > 1 and stem[-1].isdigit():
                    last_words.add(stem[-2])
        self.last_words = frozenset(last_words)
        """Every word that comes right before the year in some title."""

    def __len__(self) -> int:
        return len(self._works)

    def get(self, path: str) -> Work | None:
        """Return the work at a path, or ``None``."""
        return self._works.get(path)

    def by_title(self, norm: str) -> tuple[str, ...]:
        """Return the paths of the works with this normalised title."""
        found = self._by_title.get(norm)
        if found is None:
            return ()
        if isinstance(found, str):
            return (found,)
        shadowed = {
            path.replace(kind, other, 1)
            for path in found
            for kind, other in _CANONICAL.items()
            if path.startswith(f"{kind}/")
        }
        return tuple(p for p in dict.fromkeys(found) if p not in shadowed)

    def by_number(self, kind: str, year: str, number: str) -> tuple[str, ...]:
        """Return the paths for a type, calendar year and number.

        A year before 1963 can hold two sessions, so there can be two answers.
        """
        found = self._regnal.get((kind, year, number), ())
        direct = f"{kind}/{year}/{number}"
        return (*found, direct) if direct in self._works else found


def _load() -> TitleTable:
    packed = files(__package__).joinpath("data", "titles.tsv.gz").read_bytes()
    return TitleTable(gzip.decompress(packed).decode("utf-8"))


TITLES = LazyResource(_load)
