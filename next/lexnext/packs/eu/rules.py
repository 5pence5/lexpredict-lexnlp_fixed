# ruff: noqa: RUF001
"""Load one language's rules from its data file and compile them.

Everything that differs between languages lives in ``data/lang/<code>.toml``.
``README.md`` describes the file. Nothing in this module names a language.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache, cached_property
from importlib.resources import files
from typing import Any, Final

from lexnext.scanning import Scanner

_TOKEN: Final = re.compile(r"\w+|[^\w\s]")
MACRO: Final = re.compile(r"(?<!\?P)<([a-z_]+)>")
_GROUP: Final = re.compile(r"\(([^()|]*\|[^()]*)\)")  # "(Oder)" without a bar is part of the name
_QUOTES: Final = str.maketrans({"’": "'", "ʼ": "'", "‑": "-", "\u2010": "-", "–": "-"})
_SPACE: Final = r"\s{1,8}"
_SPACES: Final = re.compile(r"\\.|\[\^?\]?(?:\\.|[^\]\\])*\]| \??", re.DOTALL)


def languages() -> tuple[str, ...]:
    """Return the codes of every language that has a data file."""
    folder = files(__package__) / "data" / "lang"
    return tuple(sorted(f.name.removesuffix(".toml") for f in folder.iterdir()))


def expand(pattern: str) -> Iterator[str]:
    """List every spelling of a name: ``Gesetzbuch(|s|es)`` gives three."""
    match = _GROUP.search(pattern)
    if match is None:
        yield " ".join(pattern.split())
        return
    for choice in match[1].split("|"):
        yield from expand(pattern[: match.start()] + choice + pattern[match.end() :])


def fold(text: str) -> str:
    """Return a form for comparing words: one kind of quote and dash, no case, one space."""
    return " ".join(text.translate(_QUOTES).casefold().split())


def any_of(words: Mapping[str, Any] | list[str] | tuple[str, ...]) -> str:
    """Return a pattern for a list of literal words, longest first."""
    spellings = {spelling for word in words for spelling in expand(word)}
    ordered = sorted(spellings, key=lambda w: (-len(w), w))
    return "(?:" + "|".join(literal(word) for word in ordered) + ")" if ordered else "(?!)"


def literal(word: str) -> str:
    """Escape a word, letting any white space and either kind of apostrophe or hyphen match."""
    out = []
    for char in word:
        if char.isspace():
            out.append(_SPACE)
        elif char in "'’ʼ":
            out.append("['’ʼ]")
        elif char in "-‑\u2010–":
            out.append("[-‑\u2010–]")
        else:
            out.append(re.escape(char))
    # "nº2": digits may follow an ordinal sign directly.
    tail = r"(?!\w)" if word and word[-1].isalnum() and word[-1] not in "ºª" else ""
    return "".join(out) + tail


@dataclass(slots=True)
class _Node:
    next: dict[str, _Node] = field(default_factory=dict)
    entries: list[tuple[tuple[str, ...] | None, tuple[str, ...], Any]] = field(default_factory=list)


class Words:
    """The words and signs of one text, for looking up several sets of names in it."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.tokens = _TOKEN.findall(text)
        if not text.isascii():
            self.tokens = [t if t.isascii() else t.translate(_QUOTES) for t in self.tokens]
        self.folded = [*map(str.casefold, self.tokens)]

    @cached_property
    def starts(self) -> list[int]:
        """The position of each word. Only needed when a name is found."""
        return [m.start() for m in _TOKEN.finditer(self._text)]


class Names[T]:
    """Finds many fixed names in one pass over the text."""

    def __init__(self, *, capitals: bool = False) -> None:
        """With ``capitals``, a word listed with a capital needs one in the text as well."""
        self._root = _Node()
        self._capitals = capitals

    def add(self, name: str, entry: T, *, exact: bool | None = None) -> None:
        """Add a name. Abbreviations must match in case, longer names need not."""
        for spelling in expand(name):
            self._put(spelling, entry, exact=exact)

    def add_found(self, name: str, entry: T, *, exact: bool = True) -> None:
        """Add a name taken from a text. In it ``(a|b)`` means nothing special."""
        self._put(name, entry, exact=exact)

    def _put(self, spelling: str, entry: T, *, exact: bool | None) -> None:
        tokens = tuple(_TOKEN.findall(spelling.translate(_QUOTES)))
        if exact is None:
            exact = sum(c.isupper() for c in tokens[0]) > 1 or len(tokens) == 1
        node = self._root
        for token in tokens:
            node = node.next.setdefault(token.casefold(), _Node())
        node.entries.append((tokens if exact else None, tokens, entry))

    def find(self, text: str, words: Words | None = None) -> Iterator[tuple[int, int, list[T]]]:
        """Yield the longest name at each place, with everything it can mean.

        Give the ``words`` of the text when they are known already.
        """
        words = words or Words(text)
        tokens, folded = words.tokens, words.folded
        starts = self._root.next
        done = 0
        for i in [i for i, word in enumerate(folded) if word in starts]:
            if i < done:
                continue
            node, j = self._root, i
            best: tuple[int, list[T]] | None = None
            while j < len(tokens) and (following := node.next.get(folded[j])) is not None:
                node, j = following, j + 1
                if node.entries:
                    seen = tuple(tokens[i:j])
                    hits = [
                        e
                        for exact, listed, e in node.entries
                        if (exact is None or exact == seen)
                        and (not self._capitals or _as_capital(listed, seen))
                    ]
                    if hits:
                        best = j, hits
            if best is not None:
                last = best[0] - 1
                yield words.starts[i], words.starts[last] + len(tokens[last]), best[1]
                done = best[0]


def _as_capital(listed: tuple[str, ...], seen: tuple[str, ...]) -> bool:
    return all(s[0].isupper() or not n[0].isupper() for n, s in zip(listed, seen, strict=True))


class Later:
    """A pattern that is compiled when a text first needs it. Most texts need few of them."""

    def __init__(self, source: Callable[[], str]) -> None:
        self._source = source

    @cached_property
    def get(self) -> Scanner:
        """Return the compiled pattern."""
        return Scanner(self._source())


@dataclass(frozen=True, slots=True)
class Law:
    """One named law of the language's country, or an EU act."""

    id: str
    title: str
    jurisdiction: str
    kind: str = "legislation"
    url: str | None = None
    ambiguous: bool = False
    date: str | None = None
    older: tuple[str, ...] = ()
    """Laws that had the same name before this one."""
    fields: tuple[tuple[str, str], ...] = ()


class Rules:
    """The compiled rules of one language."""

    def __init__(self, code: str) -> None:
        path = files(__package__) / "data" / "lang" / f"{code}.toml"
        self.data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
        self.code = code
        self.country: str = self.data["language"]["country"]
        self.months: dict[str, int] = {
            fold(spelling): number
            for number, names in enumerate(self.data["dates"]["months"], 1)
            for name in names
            for spelling in expand(name)
        }
        self.ordinals: dict[str, int] = {
            fold(spelling): int(value)
            for value, names in self.data.get("ordinals", {}).items()
            for name in names
            for spelling in expand(name)
        }
        self.macros = self._macros()

    def compile(self, pattern: str, *, ignore_case: bool = False) -> Scanner:
        """Compile a pattern from the data file, filling in ``<macros>`` and flexible spaces."""
        return Scanner(self.fill(pattern.strip()), re.IGNORECASE if ignore_case else 0)

    def fill(self, pattern: str) -> str:
        """Write out the ``<macros>`` and flexible spaces of a pattern."""
        filled = MACRO.sub(lambda m: self.macros.get(m[1], m[0]), pattern)
        return _SPACES.sub(_flexible, filled)

    def _macros(self) -> dict[str, str]:
        dates = self.data["dates"]
        month = "(?i:" + any_of([n for names in dates["months"] for n in names]) + ")"
        capital = r"(?-i:[^\W\d_a-zß-öø-ÿ])"
        macros = {
            "month": month,
            "capital": capital,
            "place": rf"{capital}[\w'’-]*(?:(?: |-)(?:{dates.get('place_words', '(?!)')} )?"
            rf"{capital}[\w'’-]*){{0,3}}",
        }
        written = "|".join(f"(?:{MACRO.sub(lambda m: macros[m[1]], p)})" for p in dates["written"])
        macros["date"] = (
            rf"(?:{written}|\d{{1,2}}\. ?\d{{1,2}}\. ?(?:\d{{4}}|\d{{2}})(?!\d)"
            r"|\d{1,2}([/-])\d{1,2}(?:[/-])(?:\d{4}|\d{2})(?!\d)|\d{4}[/-]\d{2}[/-]\d{2}(?!\d))"
        ).replace("([/-])", "[/-]")
        for name, value in self.data.get("macros", {}).items():
            pattern = any_of(value) if isinstance(value, list) else value
            macros[name] = MACRO.sub(lambda m: macros.get(m[1], m[0]), pattern)
        return macros


def _flexible(match: re.Match[str]) -> str:
    """Let a space stand for any white space, inside a character class too."""
    part = match[0]
    if part[0] == " ":
        return r"\s{0,8}" if part.endswith("?") else _SPACE
    return part.replace(" ", r"\s") if part[0] == "[" else part


@cache
def rules(code: str) -> Rules:
    """Return the rules of a language. Loaded once."""
    return Rules(code)
