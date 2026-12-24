"""The table of UK legislation titles, numbers and paths."""

from __future__ import annotations

import gzip
import re
import string
import struct
import sys
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from zlib import crc32

from lexnext import LazyResource

TOKEN = re.compile(r"\(?[Nn]os?\.(?=[0-9])|\(?[^\s(]+|\(")
_REGNAL_PATH_PARTS = 4
# The same instrument is listed under both types. The site treats the first as canonical.
_CANONICAL = {"nisi": "uksi", "wsi": "uksi"}


@lru_cache(maxsize=1 << 14)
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


class HashIndex:
    """Maps a 32-bit checksum of a name to the lines that may carry it.

    Two names can share a checksum, so whoever asks has to compare the names as well.
    """

    def __init__(self, keys: array[int], lines: array[int]) -> None:
        self._keys = keys
        self._lines = lines

    @classmethod
    def build(cls, names: Iterable[tuple[str, int]]) -> HashIndex:
        """Make an index of (name, line number) pairs."""
        pairs = sorted((crc32(name.encode()), line) for name, line in names)
        return cls(array("I", (k for k, _ in pairs)), array("I", (n for _, n in pairs)))

    def find(self, name: str) -> array[int]:
        """Return the numbers of the lines that may carry this name, in order."""
        key = crc32(name.encode())
        first = bisect_left(self._keys, key)
        return self._lines[first : bisect_right(self._keys, key, first)]

    def pack(self) -> bytes:
        """Return the index as bytes. Equal bytes of the numbers stand together, to pack well."""
        body = struct.pack("<I", len(self._keys))
        for column in (self._keys, self._lines):
            raw = struct.pack(f"<{len(column)}I", *column)
            body += b"".join(raw[n::4] for n in range(4))
        return body

    @classmethod
    def unpack(cls, body: bytes, start: int) -> tuple[HashIndex, int]:
        """Read what ``pack`` wrote. Return the index and where the next one starts."""
        (count,) = struct.unpack_from("<I", body, start)
        start += 4
        columns = []
        for _ in range(2):
            raw = bytearray(4 * count)
            for n in range(4):
                raw[n::4] = body[start : start + count]
                start += count
            column = array("I", bytes(raw))
            if sys.byteorder == "big":
                column.byteswap()
            columns.append(column)
        return cls(*columns), start


def _split_year(norm: str) -> tuple[str, str]:
    """Split "companies act 2006" into its name and year. The year is empty without one."""
    name, _, year = norm.rpartition(" ")
    return (name, year) if name and year.isdigit() else (norm, "")


def pack_index(lines: list[str]) -> bytes:
    """Work out the lookup file for the lines of the title table."""
    names: list[tuple[str, int]] = []
    loose: dict[str, int | None] = {}
    titles: dict[str, int] = {}
    last_words = set()
    for number, line in enumerate(lines):
        for norm in _names(line):
            name, year = _split_year(norm)
            names.append((name, number))
            if year:
                last_words.add(name.rpartition(" ")[2])
            titles[norm] = -1 if norm in titles else number
    for norm, number in titles.items():
        if (key := loose_title(norm)) is not None:
            # Two laws under one loose title cancel each other out.
            loose[key] = None if number < 0 or key in loose else number
    alone = ((key, number) for key, number in loose.items() if number is not None)
    words = " ".join(sorted(last_words)).encode()
    return (
        struct.pack("<I", len(words))
        + words
        + HashIndex.build(names).pack()
        + HashIndex.build(alone).pack()
    )


def _names(line: str) -> list[str]:
    """Return the normalised titles on a line. Welsh instruments have one in each language."""
    title = line.rpartition("\t")[2]
    return [_normalise_fast(name) for name in title.split(" / ")] if title else []


class TitleTable:
    """Finds works by title, by number and by path.

    ``lines`` are those of the title table, in order, and ``index`` is what ``pack_index`` makes
    of them. Titles are normalised only when a name may be theirs.
    """

    def __init__(self, lines: list[str], index: bytes) -> None:
        self._lines = lines
        self._known: dict[int, list[str]] = {}
        self._regnal: dict[tuple[str, str, str], tuple[str, ...]] | None = None
        (size,) = struct.unpack_from("<I", index)
        self.last_words = frozenset(index[4 : 4 + size].decode().split(" "))
        """Every word that comes right before the year in some title."""
        self._names, end = HashIndex.unpack(index, 4 + size)
        self._loose, _ = HashIndex.unpack(index, end)

    def __len__(self) -> int:
        return len(self._lines)

    def _titles_of(self, number: int) -> list[str]:
        known = self._known.get(number)
        if known is None:
            known = self._known[number] = _names(self._lines[number])
        return known

    def _path(self, number: int) -> str:
        return self._lines[number].partition("\t")[0]

    def _line(self, path: str) -> str | None:
        number = bisect_left(self._lines, f"{path}\t")
        line = self._lines[number] if number < len(self._lines) else ""
        return line if line.startswith(f"{path}\t") else None

    def paths(self) -> Iterator[str]:
        """Yield the path of every work."""
        return (line.partition("\t")[0] for line in self._lines)

    def get(self, path: str) -> Work | None:
        """Return the work at a path, or ``None``."""
        line = self._line(path)
        if line is None:
            return None
        _, year, ended, title = line.split("\t")
        return Work(path, title or None, year or path.split("/")[1], bool(ended))

    def by_title(self, norm: str) -> tuple[str, ...]:
        """Return the paths of the works with this normalised title."""
        lines = self._names.find(_split_year(norm)[0])
        found = [self._path(n) for n in lines if norm in self._titles_of(n)]
        if len(found) < 2:
            return tuple(found)
        shadowed = {
            path.replace(kind, other, 1)
            for path in found
            for kind, other in _CANONICAL.items()
            if path.startswith(f"{kind}/")
        }
        return tuple(p for p in dict.fromkeys(found) if p not in shadowed)

    def by_loose_title(self, norm: str) -> tuple[str, ...]:
        """Return the one law whose title differs only in small words or a plural."""
        loose = loose_title(norm)
        if not loose:
            return ()
        lines = self._loose.find(loose)
        return tuple(self._path(n) for n in lines if loose in map(loose_title, self._titles_of(n)))[
            :1
        ]

    def by_stem(self, stem: str) -> tuple[str, ...]:
        """Return the works with this normalised title and any year, newest first.

        Only Acts and Regulations are covered.
        """
        if not stem.endswith((" act", " regulations")):
            return ()
        years = {
            year
            for number in self._names.find(stem)
            for name, year in map(_split_year, self._titles_of(number))
            if name == stem and len(year) == 4
        }
        return tuple(p for y in sorted(years, reverse=True) for p in self.by_title(f"{stem} {y}"))

    def by_number(self, kind: str, year: str, number: str) -> tuple[str, ...]:
        """Return the paths for a type, calendar year and number.

        A year before 1963 can hold two sessions, so there can be two answers.
        """
        if self._regnal is None:
            self._regnal = {}
            for path in self.paths():
                if path.count("/") == _REGNAL_PATH_PARTS - 1:
                    work = self.get(path)
                    key = (
                        path.partition("/")[0],
                        work.year or "" if work else "",
                        path.rpartition("/")[2],
                    )
                    self._regnal[key] = (*self._regnal.get(key, ()), path)
        found = self._regnal.get((kind, year, number), ())
        direct = f"{kind}/{year}/{number}"
        return (*found, direct) if self._line(direct) else found


def _load() -> TitleTable:
    data = files(__package__).joinpath("data")
    body, index = (
        gzip.decompress(data.joinpath(name).read_bytes())
        for name in ("titles.tsv.gz", "titles.index.gz")
    )
    return TitleTable(body.decode("utf-8").rstrip("\n").split("\n"), index)


TITLES = LazyResource(_load)
