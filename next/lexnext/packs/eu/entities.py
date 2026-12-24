# ruff: noqa: E501, RUF001, RUF003
"""Companies and registered numbers."""

from __future__ import annotations

import re
import tomllib
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache, partial
from importlib.resources import files
from typing import Any, Final

from lexnext import IdentifierValue
from lexnext.scanning import AnyPattern, Scanner

from .checks import CHECKS
from .rules import MACRO, Later, Names, Rules, any_of, expand, fold, rules
from .scan import Finder, Places

_SEPARATORS: Final = str.maketrans("", "", " \u00a0\u202f\u2009.-/\n\t‑–")
_PIECE: Final = re.compile(r"[^\s,;:()«»„“”\"\[\]]+|[,;:()«»„“”\"\[\]]")
_CLOSE: Final = re.compile(r"[»“”\"]")
_CODE: Final = re.compile(r"(?=\w*\d\w*\d\w*\d)(?=\w*[A-Z])\w{12,}|(?:19|20)\d\d[-–](?:19|20)\d\d")
"""A number of a register, an LEI or the years of a copyright line, which are no part of a name."""
_REACH: Final = 110
_NUMBERED: Final = re.compile(r"\d{1,3}(?:\.|\.?[ºª°])")
_SHORT: Final = 4
"""A name with fewer letters is looked for again only when it is in capitals."""
_ABOVE: Final = re.compile(
    r"(?:\A|\n)[^\S\n]*(\S[^\n:;()]{1,70}?)[^\S\n]*\n(?:[^\S\n]*\n){0,3}[^\S\n]*\Z"
)
_CAPITALS: Final = 55
_QUOTE_ENDS: Final = re.compile(r"\s{0,2}»")
"""So many capitals in 140 characters are running text, not a heading or a name."""
_COMMA: Final = re.compile(r",\s{1,2}\Z")
_POSTCODE: Final = re.compile(r"(?<!\w)\d{4,5}\s{1,2}([^\W\d_]+)")
_GOES_ON: Final = re.compile(r"[-‑][^\W\d_]|['’]\w|[^\S\n](?=[^\W\d_a-zß-ÿ])\w+")
_RUNS_IN: Final = re.compile(r"(?:[^\W\d_a-zß-ÿ][\w'’-]*\.?[^\S\n]|[\w@./][-‑@./])\Z")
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
        self._after_finder = Finder(self._after)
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
        self._front_finder = Finder(self._front) if self._front is not None else None
        self._introduced = self._intro(data.get("introduces", []), name)
        self._listed = self._intro(data.get("introduces_many", []), name)
        self._list_link = language.compile(data.get("list_link", "(?!)"))
        self._list_end = {fold(w) for w in data.get("list_words", [])}
        # "Alfa, Beta conseil et Gamma": words between a name and the comma or "and" before the next one
        ends = any_of(data.get("list_words", [])) or "(?!)"
        self._list_words = re.compile(
            rf"(?:\s(?!{ends}\b)[^\W\d_A-Z]{{3,20}}){{1,3}}(?=(?:,\s[^,;.\n]{{1,50}})?\s(?:{ends})\s[A-Z]\w)"
            if self._list_end
            else "(?!)"
        )
        self._own_name = language.compile(data["own_name"]) if "own_name" in data else None
        self._label = language.compile(data["name_label"]) if "name_label" in data else None
        self._shown = language.compile(data["shown_by"]) if "shown_by" in data else None
        self._public = language.compile(data.get("not_company", "(?!)"), ignore_case=True)
        self._lead = language.compile(data.get("name_lead", "(?!)"))
        self._cut = language.compile(data.get("name_stop", "(?!)"))
        self._partners = language.compile(data.get("partners", "(?!)"))
        self._firms = {_bare(w) for w in data.get("partner_forms", [])}
        self._plain = {fold(w) for w in data.get("name_words", [])}
        # Decisions once stood in capitals throughout. There "SA" is a word, and only words can end a name.
        self._shouted = {fold(w) for w in data.get("words_in_capitals", [])}
        self._again: bool = data.get("again", False)
        self._short = {_bare(w) for w in fronts if " " not in w}
        self._words = {fold(w) for w in data.get("inside_name", [])}
        # "La société Alfa transports, société par actions simplifiée": the name may end in plain words.
        self._apposed = re.compile(
            rf"(?:\s{{1,3}}[^\W\d_][^\s,;:().]{{1,24}}){{0,5}}(?P<stop>)\s?,\s{{1,3}}(?P<form>{form})(?![\w&])"
        )
        self._links = {fold(w) for w in data.get("name_links", [])}
        self._stops = {fold(w) for w in data.get("not_in_name", [])}
        self._roles = {fold(w) for w in data.get("roles", [])}
        self._starts = set(data.get("starts_name", []))
        # "das Ingenieurbüro Alfa GmbH": after an article such a word only describes the company.
        self._describes = language.compile(data.get("describes", "(?!)"))
        self._adjacent = data.get("comma_before_form", True)

    @staticmethod
    def _intro(words: list[str], name: str) -> AnyPattern | None:
        return re.compile(rf"(?<![\w-])(?i:{any_of(words)}){name}") if words else None

    def find(self, text: str) -> list[Company]:
        """List the companies in the text."""
        out: list[Company] = []
        for item in sorted(self._found(text), key=lambda c: (c.start, -c.end)):
            if out and item.start < out[-1].end:
                if item.rule == "form.after" != out[-1].rule and item.end >= out[-1].end:
                    out[-1] = item
                continue
            out.append(item)
        out = [self._to_quote(text, item) for item in out]
        return self._with_later(text, out) if self._again else out

    @staticmethod
    def _to_quote(text: str, item: Company) -> Company:
        """Take in the closing mark of ``SARL « Alfa »``."""
        opening = text.rfind("«", item.start, item.end)
        if opening < 0 or "»" in text[opening : item.end]:
            return item
        close = _QUOTE_ENDS.match(text, item.end)
        return replace(item, end=close.end()) if close else item

    def _found(self, text: str) -> Iterator[Company]:
        yield from self._by_form(text)
        if self._introduced is not None:
            yield from self._by_word(text, self._introduced)
        if self._listed is not None:
            for match in self._listed.finditer(text):
                if self._breaks(text, match):
                    continue
                yield from self._list(text, match.end())
        if self._own_name is not None:
            for match in self._own_name.finditer(text):
                if self._shouted and _in_capitals(text, match.start()):
                    continue
                end = self._name_end(text, match.end(), begun=True)
                yield self._plain_name(text, match.start(), end or match.end(), "own_name")
        if self._label is not None:
            for match in self._label.finditer(text):
                if not self._public.match(text, match.end()) and (
                    end := self._name_end(text, match.end(), line=True)
                ):
                    yield self._plain_name(text, match.end(), end, "label")
        if self._shown is not None:
            for match in self._shown.finditer(text):
                start = self._name_start(text, match.start())
                if start is not None and not self._public.match(text, start):
                    yield self._plain_name(text, start, match.start(), "shown")

    @staticmethod
    def _plain_name(text: str, start: int, end: int, rule: str) -> Company:
        """Describe a name that has no legal form beside it, without its quotes."""
        inner = text[start:end]
        start += len(inner) - len(inner.lstrip('«„“" \u00a0\n\t'))
        end -= len(inner) - len(inner.rstrip(" \u00a0\n"))
        return Company(start, end, " ".join(text[start:end].split()), "", None, rule)

    def _list(self, text: str, at: int) -> Iterator[Company]:
        """Read ``Alfa, Beta transports et Gamma`` after a word such as "companies"."""
        for _ in range(60):
            end = self._name_end(text, at, listed=True)
            if end is None:
                return
            item = self._plain_name(text, at, end, "introduced")
            if more := self._list_words.match(text, end):
                item = replace(item, end=more.end(), name=" ".join(text[at : more.end()].split()))
                end = more.end()
            if sum(map(str.isalnum, item.name)) > 1:
                yield item
            link = self._list_link.match(text, end + (text[end : end + 1] in ("»", "”", '"')))
            if link is None:
                return
            at = link.end()

    def _with_later(self, text: str, known: list[Company]) -> list[Company]:
        """Add the places where a company of this text is named again with nothing beside it.

        A name that the first mention gives in full also mends later ones: after "la société Alfa
        région nord, société anonyme" the words "la société Alfa région nord" are all name.
        """
        small = {m[0] for m in re.finditer(r"[^\W\d_]+", text) if m[0].islower()}
        small |= {m[1].casefold() for m in _POSTCODE.finditer(text)}
        names = self._spellings(known, small)
        at = {c.start: i for i, c in enumerate(known)}
        mended = False
        for start, end, items in names.find(text):
            i = at.get(start, -1)
            if i >= 0 and known[i].rule == "introduced" and end > known[i].end:
                known[i] = replace(items[0], start=start, end=end, rule="introduced")
                mended = True
        if mended:
            known = [c for i, c in enumerate(known) if not i or c.start >= known[i - 1].end]
            names = self._spellings(known, small)
        starts = [c.start for c in known]
        extra = []
        for start, end, items in names.find(text):
            i = bisect_right(starts, end - 1) - 1
            if (i >= 0 and known[i].end > start) or not (
                text[start].isupper() or text[start].isdigit()
            ):
                continue
            before = _RUNS_IN.search(text[max(0, start - 30) : start])
            if _GOES_ON.match(text, end) or (before and fold(before[0]) not in self._words):
                continue  # part of a longer name, or of a person's
            extra.append(replace(items[0], start=start, end=end, rule="again"))
        return sorted([*known, *extra], key=lambda c: c.start) if extra else known

    @staticmethod
    def _spellings(known: list[Company], small: set[str]) -> Names[Company]:
        """List the names worth looking for, in the ways a text may write them."""
        names: Names[Company] = Names()
        for item in {c.name: c for c in reversed(known)}.values():
            words = re.findall(r"[^\W\d_]+", item.name)
            letters = sum(map(len, words))
            if letters < _SHORT and not (letters > 1 and item.name.isupper()):
                continue
            if (len(words) == 1 and words[0].casefold() in small) or _POSTCODE.match(item.name):
                continue  # "la société Avenir" and "l'avenir", or a town
            if len(words) > 1:
                names.add_found(item.name, item, exact=False)
                continue
            names.add_found(item.name, item)
            names.add_found(item.name.upper(), item)
            if item.name.isupper() and letters > _SHORT:
                names.add_found(item.name.title(), item)
        return names

    def _by_form(self, text: str) -> list[Company]:
        found = []
        floor = 0
        places = Places(text)
        for match in self._after_finder.finditer(places):
            if match["form"] in self._doubtful and self._then_not.match(text, match.end()):
                continue
            if fold(match["form"]) in self._shouted and _in_capitals(text, match.start()):
                continue
            if (
                _COMMA.search(text[max(0, match.start() - 3) : match.start()])
                and self._front is not None
                and self._front.match(text, match.start())
            ):
                continue  # "SCP Alfa, SCP Beta": the form belongs to what follows
            # The form of one company ends its name: "Alfa S.L. y Beta S.L." are two.
            start = self._name_start(text, match.start(), floor)
            start = self._name_start(text, match.start()) if start is None else start
            start = self._line_above(text, match.start()) if start is None else start
            if start is None:
                continue
            if (
                self._front is not None
                and "\n" in text[start : match.start()]
                and self._front.match(text, match.start())
                and not self._line_above(text, match.start())
            ):
                continue  # "RCS Dijon 433 842 044\nLa SAS Alfa"
            name = text[start : match.start()].rstrip(" ,\u00a0\n\t-–")
            if fold(name) in self._words:
                continue  # "La société par actions simplifiée Alfa"
            floor = match.end()
            short, elf = self._form(match["form"])
            found.append(
                Company(start, match.end(), " ".join(name.split()), short, elf, "form.after")
            )
        if self._front_finder is not None:
            for match in self._front_finder.finditer(places):
                if fold(match["form"]) in self._shouted and _in_capitals(text, match.start()):
                    continue
                end = self._name_end(text, match.end())
                if end is not None:
                    short, elf = self._form(match["form"])
                    if _bare(match["form"]) in self._firms and (
                        more := self._partners.match(text, end)
                    ):
                        end = more.end()
                    name = " ".join(text[match.end() : end].lstrip('«„“"').split())
                    found.append(Company(match.start(), end, name, short, elf, "form.before"))
        return found

    def _by_word(self, text: str, pattern: AnyPattern) -> Iterator[Company]:
        """Find names after a word such as "company"."""
        known: list[str] = []
        for match in pattern.finditer(text):
            if self._breaks(text, match) or self._after.match(text, match.start()):
                continue
            if (end := self._name_end(text, match.end())) is None:
                continue
            item = self._plain_name(text, match.end(), end, "introduced")
            if sum(map(str.isalnum, item.name)) == 1:
                continue  # "la société X"
            start = item.start
            first = item.name.partition(" ")[0]
            capital_word = first.isupper() and fold(first) in self._words and len(first) > 1
            if capital_word and (_in_capitals(text, start) or fold(first) in self._links):
                continue  # "LA COMPAGNIE DES EAUX" is one name
            if text[end : end + 1] not in ("»", "”", '"') and (
                more := self._apposed.match(text, end)
            ):
                name = " ".join(text[start : more.start("stop")].split())
                short, elf = self._form(more["form"])
                yield Company(start, more.end("form"), name, short, elf, "form.after")
                if name.split()[-1].islower():
                    known.append(name)
                continue
            for name in known:  # "la société Alfa transports" further on
                if (
                    text.startswith(name, start)
                    and not text[start + len(name) : start + len(name) + 1].isalnum()
                ):
                    end = max(end, start + len(name))
            yield self._plain_name(text, start, end, "introduced")

    @staticmethod
    def _breaks(text: str, match: re.Match[str]) -> bool:
        """Say whether a tab or line break ends a heading or an item here, and is no wrapped line."""
        if "\t" in match[0]:
            return True
        line = match.start() - text.rfind("\n", 0, match.start())
        return "\n" in match[0] and line < _WRAPPED

    def _line_above(self, text: str, at: int) -> int | None:
        """Take the line above a form that opens its own line, as in a letterhead."""
        above = _ABOVE.search(text[max(0, at - _REACH) : at])
        if above is None:
            return None
        pieces = _PIECE.findall(above[1])
        names = [w for w in pieces if self._is_name(w)]
        plain = all(self._is_name(w) or fold(w) in self._words for w in pieces)
        if not plain or not names or not self._is_name(pieces[0]) or not self._real(above[1]):
            return None
        if any(fold(w) in self._stops for w in pieces):
            return None
        return max(0, at - _REACH) + above.start(1)

    def _real(self, name: str) -> bool:
        """Say whether a name has a word of its own, besides articles and numbers."""
        return any(
            any(c.isalpha() for c in w) and fold(w) not in self._words
            for w in re.findall(r"\w[\w'’-]*", name)
        )

    def _form(self, written: str) -> tuple[str, str | None]:
        return self._forms.get(_bare(written), (" ".join(written.split()), None))

    def _is_name(self, word: str) -> bool:
        if len(word) > 2 and word[1] in "'’" and word[2].isupper():
            return True  # "l'Oréal"
        if len(word) > 2 and word[0].islower() and word[1].isupper():
            return True  # "eBay"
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
            if word in "-–" and i == len(pieces) - 1:
                continue  # "Alfa Versicherungs - AG"
            if _CODE.fullmatch(word):
                break
            folded = fold(word)
            following = pieces[i + 1][2] if i + 1 < len(pieces) else ""
            # "HOSTAL VIA DE LA PLATA S.L.": in a name all in capitals the small words have them too.
            small = folded in self._words and (
                word.islower() or (word.isupper() and following.isupper() and start is not None)
            )
            # "A. R. Valente": one "A." may be the claimant, two such letters are a name.
            initials = len(word) == 2 == len(following) and word[1] == following[1] == "."
            before = pieces[i - 1][2] if i else ""
            initials = initials or (len(word) == 2 == len(before) and word[1] == before[1] == ".")
            stops = folded in self._stops and not small and not initials
            if folded in self._roles and start is not None:
                return linked or start  # "Directrice des Ressources Humaines de Alfa SAS"
            if (
                word in ',;:()«»„“”"[]'
                or stops
                or (start is not None and _bare(word) in self._short)
            ):
                break
            if self._is_name(word) and (not small or word in self._starts):
                if word.endswith(".") and len(word) > 4 and start is not None:
                    break  # the end of the sentence before
                if word.isdigit() and start is not None and "\n" in text[stop:start]:
                    break  # a page number or the end of a date, on the line before
                if _NUMBERED.fullmatch(word) and not text[text.rfind("\n", 0, at) + 1 : at].strip():
                    break  # the number of a paragraph: "8. Alfa Lda."
                if word[0].isdigit() and (
                    start is None or (following.islower() and fold(following) in self._words)
                ):
                    break
                start = at
            elif folded not in self._words or start is None:
                break
            else:
                linked = linked or start
        start = self._without_noun(pieces, start)
        if start is None or not self._real(text[start:end]):
            return None
        lead = self._lead.match(text, start)
        return lead.end() if lead else start

    def _without_noun(self, pieces: list[tuple[int, int, str]], start: int | None) -> int | None:
        """Drop a word before the name that says what sort of company it is."""
        for i in range(1, len(pieces) - 1):
            if (
                pieces[i][0] == start
                and pieces[i - 1][2].islower()
                and self._describes.fullmatch(pieces[i][2])
                and self._is_name(pieces[i + 1][2])
            ):
                return pieces[i + 1][0]
        return start

    def _name_end(
        self,
        text: str,
        start: int,
        *,
        listed: bool = False,
        begun: bool = False,
        line: bool = False,
    ) -> int | None:
        """Walk on from the legal form over the words of the name.

        ``listed``: a word such as "and" parts two names. ``begun``: the name has its first word already.
        ``line``: it ends with its line.
        """
        if text.startswith(("«", "„", "“", '"'), start):
            close = _CLOSE.search(text, start + 1, min(len(text), start + _REACH))
            return start + 1 + len(text[start + 1 : close.start()].rstrip()) if close else None
        end = start if begun else None
        shouted = bool(self._shouted) and _in_capitals(text, start)
        before = ""
        for match in _PIECE.finditer(text, start, min(len(text), start + _REACH)):
            word = match[0]
            if word[0].isdigit() and before.islower() and fold(before) in self._words:
                break  # "la société Alfa le 27 novembre"
            before = word
            folded = fold(word)
            if end is not None and self._cut.match(text, match.start()):
                break
            if shouted and folded in self._shouted:
                break
            if listed and folded in self._list_end:
                after = _PIECE.search(text, match.end())
                if after is None or fold(after[0]) not in self._plain:
                    break
            if (
                word in ',;:()«»„“”"[]'
                or folded in self._stops
                or folded in self._roles
                or ("\n" if line else "\n\n") in text[end or start : match.start()]
            ):
                break
            if end is not None and _bare(word) in self._short:
                break  # the next company: "SARL Dupont et SCI Durand"
            if self._is_name(word):
                end = match.end() - (len(word) - len(word.rstrip(".")) if len(word) > 3 else 0)
                if word.endswith(".") and len(word) > 3:
                    break
            elif end is not None and folded.rstrip(".") in self._plain:
                end = match.end() - (len(word) - len(word.rstrip(".")))
                if word.endswith("."):
                    break
            elif folded not in self._words:
                break
        return end if end is not None and self._real(text[start:end]) else None


class IdentifierReader:
    """Finds registered numbers: VAT, company register, IBAN, LEI and the like."""

    def __init__(self, items: list[dict[str, Any]], fill: Callable[[str], str]) -> None:
        self._items = []

        def compile_(pattern: str) -> Later:
            return Later(lambda: fill(pattern))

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
        self._labels = _Labels(labels, fill)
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
            if places := starts.get(label):
                starts[label] = [at for at in places if pattern.get.match(text, at)]
        for item, label, named, alone in self._items:
            seen: set[int] = set()
            places = starts.get(label)
            for match in _labelled(named.get, text, places) if named and places else ():
                if match.start("number") not in seen and (found := self._read(match, item, 1.0)):
                    seen.add(match.start("number"))
                    yield found
            for match in _alone(alone.get, text) if alone else ():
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


def _in_capitals(text: str, at: int) -> bool:
    """Say whether a place is in running text that has no small letters at all."""
    near = text[max(0, at - 30) : at + 70]
    return not any(map(str.islower, near)) and sum(map(str.isupper, near)) > _CAPITALS


def _unnamed(pattern: str) -> str:
    return re.sub(r"\(\?P<\w+>", "(?:", pattern)


def _joined(labels: tuple[str, ...], fill: Callable[[str], str]) -> str:
    return fill(f"(?i:{'|'.join(f'(?:{_unnamed(label)})' for label in labels)})")


class _Labels:
    """Finds every place where a label could start, in one pass for all numbers."""

    def __init__(self, labels: Iterable[str], fill: Callable[[str], str]) -> None:
        by_head: dict[str, list[str]] = {}
        for label in labels:
            for head in _heads(fill(_unnamed(label))):
                by_head.setdefault(head, []).append(label)
        self._unknown = by_head.pop("", [])
        self._by_head = {head: [*found, *self._unknown] for head, found in by_head.items()}
        self._any = {
            head: Later(partial(_joined, tuple(found), fill))
            for head, found in [*self._by_head.items(), ("", self._unknown)]
        }
        heads = "".join(re.escape(c) for h in by_head for c in sorted({h, h.upper()[:1]}))
        self._scan = (
            Scanner(r"(?<!\w)\S" if self._unknown else rf"(?<!\w)[{heads}]") if labels else None
        )

    def find(self, text: str) -> dict[str, list[int]]:
        """List the places where each label may start: some label does, with that letter."""
        places: dict[str, list[int]] = {}
        for match in self._scan.finditer(text) if self._scan else ():
            head = match[0].lower()
            head = head if head in self._by_head else ""
            if (head or self._unknown) and self._any[head].get.match(text, match.start()):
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


def _labelled(pattern: AnyPattern, text: str, starts: list[int]) -> Iterator[re.Match[str]]:
    for start in starts:
        if match := pattern.match(text, start):
            yield match


def _alone(pattern: AnyPattern, text: str) -> Iterator[re.Match[str]]:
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
        return IdentifierReader(
            language.data.get("identifier", []), lambda p: language.fill(p.strip())
        )
    path = files(__package__) / "data" / "identifiers.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    macros: dict[str, str] = {}

    def fill(pattern: str) -> str:
        return MACRO.sub(lambda m: macros.get(m[1], m[0]), pattern)

    for name, value in data.get("macros", {}).items():
        macros[name] = fill(value)
    return IdentifierReader(data["identifier"], fill)
