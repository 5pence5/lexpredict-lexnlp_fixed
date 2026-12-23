"""Companies and registered numbers."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, Final

from ... import IdentifierValue
from .checks import CHECKS
from .rules import Rules, any_of, expand, fold, rules

_SEPARATORS: Final = str.maketrans("", "", " \u00a0\u202f\u2009.-/\n\t‑–")
_PIECE: Final = re.compile(r"[^\s,;:()«»„“”\"]+|[,;:()«»„“”\"]")
_REACH: Final = 110


@dataclass(frozen=True, slots=True)
class Company:
    """A company named with its legal form."""

    start: int
    end: int
    name: str
    form: str
    """Short name of the legal form, such as ``GmbH`` or ``SA``."""
    form_code: str | None
    """ISO 20275 (ELF) code of the legal form, when the table has it."""
    rule: str


@dataclass(frozen=True, slots=True)
class Identifier:
    """A registered number in the text."""

    start: int
    end: int
    what: str
    """``company``, ``tax``, ``bank``, ``security``, ``person`` or ``other``."""
    value: IdentifierValue
    raw_score: float
    rule_id: str


class CompanyReader:
    """Finds companies by their legal form, which may stand after or before the name."""

    def __init__(self, language: Rules) -> None:
        data = language.data["companies"]
        self._forms: dict[str, tuple[str, str | None]] = {}
        exact, loose = [], []
        for item in data["form"]:
            for name in (item["short"], *item.get("names", [])):
                for spelling in expand(name):
                    self._forms.setdefault(_bare(spelling), (item["short"], item.get("elf")))
                    (loose if len(spelling) > 12 and " " in spelling else exact).append(spelling)
        form = rf"(?:(?i:{any_of(loose)})|{any_of(exact)})"
        self._after = re.compile(rf"(?<![\w.])(?P<form>{form})(?![\w&])")
        fronts = data.get("before_name", [])
        self._front = re.compile(rf"(?<!\w)(?P<form>(?i:{any_of(fronts)}))\s{{1,4}}(?=[^\W\d_a-zß-ÿ])") if fronts else None
        self._words = {fold(w) for w in data.get("inside_name", [])}
        self._stops = {fold(w) for w in data.get("not_in_name", [])}
        self._adjacent = data.get("comma_before_form", True)

    def find(self, text: str) -> list[Company]:
        """List the companies in the text."""
        found = []
        for match in self._after.finditer(text):
            start = self._name_start(text, match.start())
            if start is None:
                continue
            name = text[start : match.start()].rstrip(" ,\u00a0\n\t-–")
            short, elf = self._form(match["form"])
            found.append(Company(start, match.end(), " ".join(name.split()), short, elf, "form.after"))
        if self._front is not None:
            for match in self._front.finditer(text):
                end = self._name_end(text, match.end())
                if end is not None:
                    short, elf = self._form(match["form"])
                    name = " ".join(text[match.end() : end].split())
                    found.append(Company(match.start(), end, name, short, elf, "form.before"))
        out: list[Company] = []
        for item in sorted(found, key=lambda c: (c.start, -c.end)):
            if out and item.start < out[-1].end:
                if item.rule == "form.after" and item.end >= out[-1].end:
                    out[-1] = item
                continue
            out.append(item)
        return out

    def _form(self, written: str) -> tuple[str, str | None]:
        return self._forms.get(_bare(written), (" ".join(written.split()), None))

    def _is_name(self, word: str) -> bool:
        return word[0].isupper() or word[0].isdigit() or word in "&+" or (word[0] in "'’" and len(word) > 1)

    def _name_start(self, text: str, end: int) -> int | None:
        """Walk back from the legal form over the words of the name."""
        begin = max(0, end - _REACH)
        pieces = [(begin + m.start(), begin + m.end(), m[0]) for m in _PIECE.finditer(text[begin:end])]
        if begin and pieces and not text[begin - 1].isspace():
            pieces.pop(0)
        start: int | None = None
        quoted = False
        for i in range(len(pieces) - 1, -1, -1):
            at, stop, word = pieces[i]
            if "\n\n" in text[stop : (pieces[i + 1][0] if i + 1 < len(pieces) else end)]:
                break
            if word in "»“”\"" and start is None and not quoted:
                quoted = True
                continue
            if word in "«„“”\"" and quoted:
                return at
            if word == "," and i == len(pieces) - 1 and self._adjacent:
                continue
            folded = fold(word)
            if word in ",;:()«»„“”\"" or folded in self._stops:
                break
            if self._is_name(word):
                if word.endswith(".") and len(word) > 4 and start is not None:
                    break  # the end of the sentence before
                if word[0].isdigit() and start is None:
                    break
                start = at
            elif folded not in self._words or start is None:
                break
        return start

    def _name_end(self, text: str, start: int) -> int | None:
        """Walk on from the legal form over the words of the name."""
        end = None
        for match in _PIECE.finditer(text, start, min(len(text), start + _REACH)):
            word = match[0]
            folded = fold(word)
            if word in ",;:()«»„“”\"" or folded in self._stops or "\n\n" in text[end or start : match.start()]:
                break
            if self._is_name(word):
                end = match.end() - (len(word) - len(word.rstrip(".")) if len(word) > 3 else 0)
                if word.endswith(".") and len(word) > 3:
                    break
            elif folded not in self._words:
                break
        return end


class IdentifierReader:
    """Finds registered numbers: VAT, company register, IBAN, LEI and the like."""

    def __init__(self, items: list[dict[str, Any]], compile_: Any) -> None:
        self._items = []
        for item in items:
            number = item["pattern"]
            label = item.get("label")
            named = rf"(?<!\w)(?:(?i:{label}))[\s:.]{{0,6}}(?P<number>{number})(?!\w)" if label else None
            bare = rf"(?<![\w-])(?P<number>{number})(?![\w])" if item.get("bare", not label) else None
            self._items.append(
                (item, compile_(named) if named else None, compile_(bare) if bare else None)
            )

    def find(self, text: str) -> Iterator[Identifier]:
        """Yield the numbers in the text. One may be yielded under two schemes."""
        for item, named, bare in self._items:
            seen: set[int] = set()
            for pattern, score in ((named, 1.0), (bare, 0.7)):
                if pattern is None:
                    continue
                for match in pattern.finditer(text):
                    if match.start("number") in seen:
                        continue
                    found = self._read(match, item, score)
                    if found is not None:
                        seen.add(match.start("number"))
                        yield found

    @staticmethod
    def _read(match: re.Match[str], item: Mapping[str, Any], score: float) -> Identifier | None:
        raw = match["number"]
        value = raw.upper().translate(_SEPARATORS) if item.get("squeeze", True) else " ".join(raw.split())
        value = item.get("prefix", "") + value.removeprefix(item.get("prefix", ""))
        check = CHECKS.get(item.get("check", ""))
        valid = check(value) if check else None
        if score < 1 and check and not valid:
            return None  # without a label, only a number that checks out is one
        groups = {k: " ".join(v.split()) for k, v in match.groupdict().items() if v and k != "number"}
        identifier = IdentifierValue(item["scheme"], value, valid, item.get("jurisdiction"), tuple(groups.items()))
        return Identifier(
            match.start("number"), match.end("number"), item["what"], identifier, score, item["scheme"]
        )


def _bare(form: str) -> str:
    return "".join(c for c in form.casefold() if c.isalnum() or c == "&")


@cache
def companies(code: str) -> CompanyReader:
    """Return the company reader for a language. Built once."""
    return CompanyReader(rules(code))


@cache
def identifiers(code: str | None = None) -> IdentifierReader:
    """Return the reader for one language, or the one for numbers that need no words."""
    if code is not None:
        language = rules(code)
        return IdentifierReader(language.data.get("identifier", []), language.compile)
    path = files(__package__) / "data" / "identifiers.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return IdentifierReader(data["identifier"], re.compile)
