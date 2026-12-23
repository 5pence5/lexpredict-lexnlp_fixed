# ruff: noqa: E501, RUF001, RUF003
"""Companies and registered numbers."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, Final

from lexnext import IdentifierValue

from .checks import CHECKS
from .rules import MACRO, Rules, any_of, expand, fold, rules

_SEPARATORS: Final = str.maketrans("", "", " \u00a0\u202f\u2009.-/\n\t‑–")
_PIECE: Final = re.compile(r"[^\s,;:()«»„“”\"]+|[,;:()«»„“”\"]")
_CLOSE: Final = re.compile(r"[»“”\"]")
_REACH: Final = 110
_WRAPPED: Final = 50
"""A line shorter than this was not wrapped: the next one starts something new."""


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
        exact: list[str] = []
        loose: list[str] = []
        for item in data["form"]:
            for name in (item["short"], *item.get("names", [])):
                for spelling in expand(name):
                    self._forms.setdefault(_bare(spelling), (item["short"], item.get("elf")))
                    (loose if len(spelling) > 12 and " " in spelling else exact).append(spelling)
        form = rf"(?:(?i:{any_of(loose)})|{any_of(exact)})"
        self._after = re.compile(rf"(?<![\w.])(?P<form>{form})(?![\w&])")
        # Forms that are also something else, such as "AG", and what follows them then.
        self._doubtful = set(data.get("doubtful", []))
        self._then_not = language.compile(data.get("doubtful_before", "(?!)"))
        fronts = data.get("before_name", [])
        longer = [w for w in fronts if len(w) > 7]
        front = (
            rf"(?:(?i:{any_of(longer)})(?=[^\S\n])|{any_of([w for w in fronts if len(w) <= 7])})"
        )
        name = r"\s{1,4}(?=[«„“\"]?\s?(?:[^\W\d_a-zß-ÿ]|\w['’][^\W\d_a-zß-ÿ]|\d))"
        self._front = re.compile(rf"(?<![\w.])(?P<form>{front}){name}") if fronts else None
        words = data.get("introduces", [])
        self._introduced = re.compile(rf"(?<!\w)(?i:{any_of(words)}){name}") if words else None
        self._short = {_bare(w) for w in fronts if " " not in w}
        self._words = {fold(w) for w in data.get("inside_name", [])}
        # "La société Alfa transports, société par actions simplifiée": the name may end in plain words.
        self._apposed = re.compile(
            rf"(?:\s{{1,3}}[^\W\d_][^\s,;:().]{{1,24}}){{0,5}}(?P<stop>)\s?,\s{{1,3}}(?P<form>{form})(?![\w&])"
        )
        self._stops = {fold(w) for w in data.get("not_in_name", [])}
        self._roles = {fold(w) for w in data.get("roles", [])}
        self._adjacent = data.get("comma_before_form", True)

    def find(self, text: str) -> list[Company]:
        """List the companies in the text."""
        found = []
        floor = 0
        for match in self._after.finditer(text):
            if match["form"] in self._doubtful and self._then_not.match(text, match.end()):
                continue
            # The form of one company ends its name: "Alfa S.L. y Beta S.L." are two.
            start = self._name_start(text, match.start(), floor)
            start = self._name_start(text, match.start()) if start is None else start
            if start is None:
                continue
            name = text[start : match.start()].rstrip(" ,\u00a0\n\t-–")
            if fold(name) in self._words:
                continue  # "La société par actions simplifiée Alfa"
            floor = match.end()
            short, elf = self._form(match["form"])
            found.append(
                Company(start, match.end(), " ".join(name.split()), short, elf, "form.after")
            )
        if self._front is not None:
            for match in self._front.finditer(text):
                end = self._name_end(text, match.end())
                if end is not None:
                    short, elf = self._form(match["form"])
                    name = " ".join(text[match.end() : end].lstrip('«„“"').split())
                    found.append(Company(match.start(), end, name, short, elf, "form.before"))
        if self._introduced is not None:
            known: list[str] = []
            for match in self._introduced.finditer(text):
                if (
                    "\n" in match[0]
                    and match.start() - text.rfind("\n", 0, match.start()) < _WRAPPED
                ):
                    continue  # the end of a heading or of an item, not of a wrapped line
                end = self._name_end(text, match.end())
                if end is not None:
                    start = (
                        match.end()
                        + len(text[match.end() : end])
                        - len(text[match.end() : end].lstrip('«„“" \u00a0'))
                    )
                    if text[end : end + 1] not in ("»", "”", '"') and (
                        more := self._apposed.match(text, end)
                    ):
                        name = " ".join(text[start : more.start("stop")].split())
                        short, elf = self._form(more["form"])
                        found.append(
                            Company(start, more.end("form"), name, short, elf, "form.after")
                        )
                        if name.split()[-1].islower():
                            known.append(name)
                        continue
                    for name in known:  # "la société Alfa transports" further on
                        if (
                            text.startswith(name, start)
                            and not text[start + len(name) : start + len(name) + 1].isalnum()
                        ):
                            end = max(end, start + len(name))
                    found.append(
                        Company(
                            start, end, " ".join(text[start:end].split()), "", None, "introduced"
                        )
                    )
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
        if len(word) > 2 and word[1] in "'’" and word[2].isupper():
            return True  # "l'Oréal"
        return (
            word[0].isupper()
            or word[0].isdigit()
            or word in "&+"
            or (word[0] in "'’" and len(word) > 1)
        )

    def _name_start(self, text: str, end: int, floor: int = 0) -> int | None:
        """Walk back from the legal form over the words of the name."""
        begin = max(floor, end - _REACH)
        if (dash := max(text.rfind(f".{d}", begin, end) for d in "–—-")) >= 0:
            begin = dash + 2  # "The chairman, A. B.–For Alfa S.A."
        pieces = [
            (begin + m.start(), begin + m.end(), m[0]) for m in _PIECE.finditer(text[begin:end])
        ]
        if begin and pieces and not text[begin - 1].isspace():
            pieces.pop(0)
        start: int | None = None
        linked: int | None = None
        quoted = False
        for i in range(len(pieces) - 1, -1, -1):
            at, stop, word = pieces[i]
            if "\n\n" in text[stop : (pieces[i + 1][0] if i + 1 < len(pieces) else end)]:
                break
            if word in '»“”"' and start is None and not quoted:
                quoted = True
                continue
            if word in '«„“”"' and quoted:
                return at
            if word == "," and i == len(pieces) - 1 and self._adjacent:
                continue
            folded = fold(word)
            stops = folded in self._stops and not (word.islower() and folded in self._words)
            if folded in self._roles and start is not None:
                return linked or start  # "Directrice des Ressources Humaines de Alfa SAS"
            if word in ',;:()«»„“”"' or stops or (start is not None and _bare(word) in self._short):
                break
            if self._is_name(word):
                if word.endswith(".") and len(word) > 4 and start is not None:
                    break  # the end of the sentence before
                following = pieces[i + 1][2] if i + 1 < len(pieces) else ""
                if word[0].isdigit() and (
                    start is None or (following.islower() and fold(following) in self._words)
                ):
                    break
                start = at
            elif folded not in self._words or start is None:
                break
            else:
                linked = linked or start
        return start

    def _name_end(self, text: str, start: int) -> int | None:
        """Walk on from the legal form over the words of the name."""
        if text[start] in '«„“"':
            close = _CLOSE.search(text, start + 1, min(len(text), start + _REACH))
            return start + 1 + len(text[start + 1 : close.start()].rstrip()) if close else None
        end = None
        before = ""
        for match in _PIECE.finditer(text, start, min(len(text), start + _REACH)):
            word = match[0]
            if word[0].isdigit() and before.islower() and fold(before) in self._words:
                break  # "la société Alfa le 27 novembre"
            before = word
            folded = fold(word)
            if (
                word in ',;:()«»„“”"'
                or folded in self._stops
                or folded in self._roles
                or "\n\n" in text[end or start : match.start()]
            ):
                break
            if end is not None and _bare(word) in self._short:
                break  # the next company: "SARL Dupont et SCI Durand"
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
        labels: dict[str, list[str]] = {}
        for item in items:
            number, label, bare = item["pattern"], item.get("label"), item.get("bare")
            if isinstance(label, list):
                label = "|".join(label)
            if label:
                labels.setdefault(label, []).append(_unnamed(number))
                named = compile_(rf"(?:(?i:{label}))[\s:.]{{0,6}}(?P<number>{number})(?!\w)")
            else:
                named, bare = None, True if bare is None else bare
            alone = (
                compile_(rf"(?P<number>{bare if isinstance(bare, str) else number})(?!\w)")
                if bare
                else None
            )
            self._items.append((item, label or "", named, alone))
        self._labels = _Labels(labels, compile_)
        # Labels that many numbers share, such as "VAT", are tried once for all of them.
        self._shared = {
            label: compile_(rf"(?i:{_unnamed(label)})[\s:.]{{0,6}}(?:{'|'.join(numbers)})")
            for label, numbers in labels.items()
            if len(numbers) > 1
        }

    def find(self, text: str) -> Iterator[Identifier]:
        """Yield the numbers in the text, in order and without overlaps.

        The longest wins, so the digits inside an IBAN are not a number of their
        own. Of two schemes for the same characters, a labelled one wins, then
        the one that stands first in the data file.
        """
        end = -1
        for item in sorted(self._find(text), key=lambda i: (i.start, -i.end, -i.raw_score)):
            if item.start >= end:
                yield item
                end = item.end

    def _find(self, text: str) -> Iterator[Identifier]:
        starts = self._labels.find(text)
        for label, pattern in self._shared.items():
            starts[label] = [at for at in starts.get(label, ()) if pattern.match(text, at)]
        for item, label, named, alone in self._items:
            seen: set[int] = set()
            for match in _labelled(named, text, starts.get(label, [])) if named else ():
                if match.start("number") not in seen and (found := self._read(match, item, 1.0)):
                    seen.add(match.start("number"))
                    yield found
            for match in _alone(alone, text) if alone else ():
                if match.start("number") not in seen and (found := self._read(match, item, 0.7)):
                    yield found

    @staticmethod
    def _read(match: re.Match[str], item: Mapping[str, Any], score: float) -> Identifier | None:
        raw = match["number"]
        value = (
            raw.upper().translate(_SEPARATORS)
            if item.get("squeeze", True)
            else " ".join(raw.split())
        )
        if "strip" in item:
            value = re.sub(item["strip"], "", value)
        value = item.get("prefix", "") + value.removeprefix(item.get("prefix", ""))
        check = CHECKS.get(item.get("check", ""))
        valid = check(value) if check else None
        if check and (valid is False if item.get("strict") else score < 1 and not valid):
            return None  # without a label, only a number that checks out is one
        groups = {
            k: " ".join(v.split()) for k, v in match.groupdict().items() if v and k != "number"
        }
        identifier = IdentifierValue(
            item["scheme"], value, valid, item.get("jurisdiction"), tuple(groups.items())
        )
        return Identifier(
            match.start("number"),
            match.end("number"),
            item["what"],
            identifier,
            score,
            item["scheme"],
        )


def _unnamed(pattern: str) -> str:
    return re.sub(r"\(\?P<\w+>", "(?:", pattern)


class _Labels:
    """Finds every place where a label could start, in one pass for all numbers."""

    def __init__(self, labels: Iterable[str], compile_: Any) -> None:
        by_head: dict[str, list[str]] = {}
        for label in labels:
            for head in _heads(compile_(_unnamed(label)).pattern):
                by_head.setdefault(head, []).append(label)
        self._unknown = by_head.pop("", [])
        self._by_head = {head: [*found, *self._unknown] for head, found in by_head.items()}
        self._any = {
            head: compile_(f"(?i:{'|'.join(f'(?:{_unnamed(label)})' for label in found)})")
            for head, found in [*self._by_head.items(), ("", self._unknown)]
        }
        heads = "".join(re.escape(c) for h in by_head for c in sorted({h, h.upper()[:1]}))
        self._scan = (
            re.compile(r"(?<!\w)\S" if self._unknown else rf"(?<!\w)[{heads}]") if labels else None
        )

    def find(self, text: str) -> dict[str, list[int]]:
        """List the places where each label may start: some label does, with that letter."""
        places: dict[str, list[int]] = {}
        for match in self._scan.finditer(text) if self._scan else ():
            head = match[0].lower()
            head = head if head in self._by_head else ""
            if (head or self._unknown) and self._any[head].match(text, match.start()):
                places.setdefault(head, []).append(match.start())
        out: dict[str, list[int]] = {}
        for head, found in places.items():
            for label in self._by_head.get(head, self._unknown):
                out.setdefault(label, []).extend(found)
        return {label: sorted(found) for label, found in out.items()}


def _heads(pattern: str) -> set[str]:
    """List the letters a pattern can start with, in lower case. ``""`` means it cannot tell."""
    heads: set[str] = set()
    for part in _choices(pattern):
        choice = part.removeprefix(r"\b")
        while choice.startswith(("(?=", "(?!", "(?<=", "(?<!")):
            choice = choice[_closing(choice) + 1 :]
        group = re.match(r"\((?:\?(?:-?i)?:)?(?!\?)", choice)
        if group:
            end = _closing(choice)
            heads |= _heads(choice[group.end() : end])
            if choice[end + 1 : end + 2] in ("?", "*", "{"):
                heads |= _heads(choice[end + 1 :].lstrip("?*{}0123456789,"))
        elif choice[:1].isalnum() and choice[1:2] not in ("?", "*", "{"):
            heads.add(choice[0].lower())
        else:
            heads.add("")
    return heads


def _choices(pattern: str) -> Iterator[str]:
    """Split a pattern at the ``|`` signs outside brackets."""
    start = depth = 0
    for at, char in _syntax(pattern):
        depth += (char == "(") - (char == ")")
        if char == "|" and not depth:
            yield pattern[start:at]
            start = at + 1
    yield pattern[start:]


def _closing(pattern: str) -> int:
    """Return the place of the bracket that closes the one at the start."""
    depth = 0
    for at, char in _syntax(pattern):
        depth += (char == "(") - (char == ")")
        if not depth:
            return at
    return len(pattern)


def _syntax(pattern: str) -> Iterator[tuple[int, str]]:
    """Yield the brackets and bars of a pattern, but not escaped ones or those in ``[ ]``."""
    for match in re.finditer(r"\\.|\[\^?\]?(?:\\.|[^\]\\])*\]|([()|])", pattern, re.DOTALL):
        if match[1]:
            yield match.start(), match[1]


def _labelled(pattern: re.Pattern[str], text: str, starts: list[int]) -> Iterator[re.Match[str]]:
    for start in starts:
        if match := pattern.match(text, start):
            yield match


def _alone(pattern: re.Pattern[str], text: str) -> Iterator[re.Match[str]]:
    """Find numbers that stand at the start of a word.

    That is checked here and not in the pattern: a pattern that opens with plain
    letters lets the search skip through the text many times faster.
    """
    match = pattern.search(text)
    while match:
        start = match.start()
        if start and (text[start - 1].isalnum() or text[start - 1] in "_-"):
            match = pattern.search(text, start + 1)
        else:
            yield match
            match = pattern.search(text, max(match.end(), start + 1))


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
    macros: dict[str, str] = {}

    def fill(pattern: str) -> str:
        return MACRO.sub(lambda m: macros.get(m[1], m[0]), pattern)

    for name, value in data.get("macros", {}).items():
        macros[name] = fill(value)
    return IdentifierReader(data["identifier"], lambda pattern: re.compile(fill(pattern)))
