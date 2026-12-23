"""Tells when a text is about a country whose law the pack does not hold.

French is written in Tunis and Conakry as well as in Paris. There, "code minier"
is not the French code, and a link to Légifrance would be a wrong answer that
looks right. The names of the countries are in ``data/abroad.toml``.
"""

from __future__ import annotations

import re
import tomllib
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache, lru_cache
from importlib.resources import files
from typing import Any, Final

from .rules import Names, any_of, rules

_STRONG: Final = 3  # "République tunisienne" counts for three times "Tunis"
_ENOUGH: Final = 3
_NEAR: Final = 40
_TEXTS_KEPT: Final = 4


@dataclass(frozen=True, slots=True)
class Country:
    """A country that shares the language."""

    code: str
    money: Mapping[str, str] = field(default_factory=dict)


class Abroad:
    """Finds the country that a text of one language is about."""

    def __init__(self, code: str) -> None:
        language = rules(code)
        data = _data().get(code, {})
        self._own = language.country
        self._home = language.compile(data.get("home", "(?!)"))
        self._home_strong = language.compile(data.get("home_strong", "(?!)"))
        self._names: Names[tuple[str, int]] = Names(capitals=True)
        self._countries: dict[str, Country] = {}
        self._over: dict[str, str] = {}
        beside: dict[str, list[str]] = {}
        for country, item in data.get("countries", {}).items():
            self._countries[country] = Country(country, item.get("money", {}))
            if "over" in item:
                self._over[country] = item["over"]
            beside[country] = [*item["names"], *item["strong"]]
            for names, weight in ((item["names"], 1), (item["strong"], _STRONG)):
                for name in names:
                    for spelling in {name, _plain(name)}:
                        self._names.add(spelling, (country, weight), exact=False)
        link = data.get("link", "(?!)")
        self._beside = {
            country: re.compile(rf"\s{{1,4}}(?:{link})?(?:{any_of(names)})(?!\w)", re.IGNORECASE)
            for country, names in beside.items()
        }
        self._own_beside = language.compile(
            rf"\s{{1,4}}(?:{data.get('home_beside', '(?!)')})", ignore_case=True
        )
        self.where = lru_cache(maxsize=_TEXTS_KEPT)(self._where)

    def _where(self, text: str) -> Country | None:
        """Return the country a text is about, or ``None`` for the language's own."""
        if not self._countries:
            return None
        counts: Counter[str] = Counter()
        strong: Counter[str] = Counter()
        for _, _, entries in self._names.find(text):
            country, weight = max(entries, key=lambda e: e[1])
            counts[country] += weight
            strong[country] += weight == _STRONG
        for country, other in self._over.items():
            if strong[country] > strong[other]:  # its short name is that of the other too: Congo
                counts[country] += counts.pop(other, 0)
        if not counts:
            return None
        country, count = max(counts.items(), key=lambda c: (c[1], c[0]))
        if count < _ENOUGH:
            return None
        home = sum(1 for _ in self._home.finditer(text))
        home += _STRONG * sum(1 for _ in self._home_strong.finditer(text))
        return self._countries[country] if count > home else None

    def beside(self, text: str, start: int, end: int) -> str | None:
        """Return the country named right after a law or its first word: ``code civil belge``."""
        first = re.compile(r"\w+").match(text, start)
        for at in (end, first.end() if first else end):
            if self._own_beside.match(text, at, at + _NEAR):
                return self._own
            for country, pattern in self._beside.items():
                if pattern.match(text, at, at + _NEAR):
                    return country
        return None


def _plain(text: str) -> str:
    """Drop the accents, as capitals and scans often do."""
    parts = unicodedata.normalize("NFD", text)
    return "".join(c for c in parts if not unicodedata.combining(c))


@cache
def _data() -> dict[str, Any]:
    path = files(__package__) / "data" / "abroad.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


@cache
def abroad(code: str) -> Abroad:
    """Return the reader for a language. Built once."""
    return Abroad(code)
