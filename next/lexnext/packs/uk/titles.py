"""The table of UK legislation titles, numbers and paths."""

from __future__ import annotations

import gzip
import re
import string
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


_PLAIN = str.maketrans(dict.fromkeys(string.punctuation) | {"(": " "})
_NUMBER_GLUED = re.compile(r"[Nn]os?\.[0-9]")


def _normalise_fast(title: str) -> str:
    """Do what ``normalise_title`` does, much faster for the titles that allow it."""
    if title.isascii() and "&" not in title and not _NUMBER_GLUED.search(title):
        norm = " ".join(title.lower().translate(_PLAIN).split())
        if " ni" not in norm:
            return norm.removeprefix("the ")
    return normalise_title(title)


_SMALL_WORDS = frozenset(
    {"the", "of", "and", "etc", "for", "in", "to", "a", "at", "on", "by", "act"}
)
_LEAST_WORDS = 4  # three words and the year


def loose_title(norm: str) -> str | None:
    """Reduce a title further, so that "Right of Third Parties" meets "Rights of Third Parties".

    Short titles give ``None``: too many of them would meet by accident.
    """
    words = [
        w.removesuffix("s").replace("dependent", "dependant")
        for w in norm.split(" ")
        if w not in _SMALL_WORDS
    ]
    return " ".join(words) if len(words) >= _LEAST_WORDS else None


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
        self._works: dict[str, str] = {}
        self._by_title: dict[str, str | tuple[str, ...]] = {}
        self._regnal: dict[tuple[str, str, str], tuple[str, ...]] = {}
        self._loose: dict[str, str | None] | None = None
        self._stems: dict[str, list[str]] | None = None
        last_words = set()
        for line in body.splitlines():
            path, year, _, title = line.split("\t")
            parts = path.split("/")
            self._works[path] = line
            if len(parts) == _REGNAL_PATH_PARTS:
                key = (parts[0], year, parts[-1])
                self._regnal[key] = (*self._regnal.get(key, ()), path)
            if not title:
                continue
            # Welsh instruments give the title in both languages.
            for name in title.split(" / "):
                norm = _normalise_fast(name)
                known = self._by_title.get(norm)
                if known is None:
                    self._by_title[norm] = path
                elif isinstance(known, str):
                    self._by_title[norm] = (known, path)
                else:
                    self._by_title[norm] = (*known, path)
                stem = norm.rsplit(" ", 2)
                if len(stem) > 1 and stem[-1].isdigit():
                    last_words.add(stem[-2])
        self.last_words = frozenset(last_words)
        """Every word that comes right before the year in some title."""

    def __len__(self) -> int:
        return len(self._works)

    def get(self, path: str) -> Work | None:
        """Return the work at a path, or ``None``."""
        line = self._works.get(path)
        if line is None:
            return None
        _, year, ended, title = line.split("\t")
        return Work(path, title or None, year or path.split("/")[1], bool(ended))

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

    def by_loose_title(self, norm: str) -> tuple[str, ...]:
        """Return the one law whose title differs only in small words or a plural."""
        if self._loose is None:
            self._loose = {}
            for title, paths in self._by_title.items():
                if (key := loose_title(title)) is not None:
                    # Two laws under one loose title cancel each other out.
                    alone = isinstance(paths, str) and key not in self._loose
                    self._loose[key] = paths if alone and isinstance(paths, str) else None
        loose = loose_title(norm)
        path = self._loose.get(loose) if loose else None
        return (path,) if path else ()

    def by_stem(self, stem: str) -> tuple[str, ...]:
        """Return the works with this normalised title and any year, newest first.

        Only Acts and Regulations are covered.
        """
        if self._stems is None:
            self._stems = {}
            for norm in self._by_title:
                name, _, year = norm.rpartition(" ")
                if name.endswith((" act", " regulations")) and len(year) == 4 and year.isdigit():
                    self._stems.setdefault(name, []).append(year)
        years = sorted(self._stems.get(stem, ()), reverse=True)
        return tuple(p for year in years for p in self.by_title(f"{stem} {year}"))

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
