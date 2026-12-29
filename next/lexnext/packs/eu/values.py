# ruff: noqa: E501, RUF001
"""Numbers, money, percentages and dates as one language writes them.

The formats, number words, currencies and months come from the language's data
file. ``Decimal`` is used throughout, so no amount is ever rounded.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import cache, lru_cache
from typing import Final

from lexnext import DateValue, MoneyValue, NumberValue, PercentValue

from .abroad import abroad
from .rules import Rules, any_of, expand, fold, rules
from .scan import Finder, Places

_BLANK: Final = " \u00a0\u202f\u2009"
_NAME_GOES_ON: Final = re.compile(r"-[^\W\d_a-zß-ÿ][a-zß-ÿ]")
_WORD: Final = re.compile(r"[^\W\d_]+")
_SHARED: Final = {"PESO"}  # a word for the money of many countries, and of none by itself
_NAMED: Final = re.compile(r"fran[cç]ais|FRF|FF", re.IGNORECASE)
_HUNDRED: Final = 100
_THOUSAND: Final = 1000
_MAX_DIGITS: Final = 24
_MAX_WORDS: Final = 40
_WORDS_KEPT: Final = 20_000


@dataclass(frozen=True, slots=True)
class Found[V]:
    """A value and its place in the text."""

    start: int
    end: int
    value: V
    rule: str


@dataclass(frozen=True, slots=True)
class _Words:
    """A run of number words."""

    start: int
    end: int
    amount: int
    count: int


class ValueReader:
    """Reads the numbers, amounts and dates of one language."""

    def __init__(self, language: Rules) -> None:
        self._language = language
        self._abroad = abroad(language.code)
        numbers = language.data["numbers"]
        self._decimal: str = numbers["decimal"]
        self._morphemes: dict[str, int] = {
            fold(spelling): int(value)
            for value, words in numbers.get("words", {}).items()
            for word in words
            for spelling in expand(word)
        }
        self._multipliers = {
            fold(spelling): int(value)
            for value, words in numbers.get("multipliers", {}).items()
            for word in words
            for spelling in expand(word)
        }
        self._links = {fold(w) for w in numbers.get("links", [])}
        self._link_next = {fold(w) for w in numbers.get("link_next", [])}
        self._twenties: bool = numbers.get("twenties", False)
        self._articles = {fold(w) for w in numbers.get("articles", [])}
        self._longest = max(map(len, [*self._morphemes, *self._multipliers, *self._links, ""]))
        self._compound: bool = numbers.get("compound", False)
        groups = numbers["groups"]
        spaces = _BLANK if " " in groups else ""
        marks = "".join(re.escape(g) for g in groups if g != " ")
        decimal = re.escape(self._decimal)
        other = "." if self._decimal == "," else ","
        self._other = other
        self._digits = (
            r"(?<![\w.,/])(?:"
            r"\d{1,3}(?:['’]\d{3}){1,3}[.,]\d{3}(?:[.,]\d{1,2})?|"  # 27'725,000 in Peru: the apostrophe marks millions
            rf"\d{{1,3}}(?:([{marks}{spaces}])\d{{3}})(?:\1\d{{3}})*(?:{decimal}(?:\d+|-{{1,2}}|–)|(?!\1){re.escape(other)}\d{{1,2}}(?!\d))?"
            rf"|\d{{1,3}}(?:{re.escape(other)}\d{{3}})+{decimal}\d+"
            rf"|\d{{1,3}}(?:{decimal}\d{{3}})+{re.escape(other)}\d+"
            rf"|\d+(?:[{decimal}{re.escape(other)}](?:\d+|-{{1,2}}(?!\d)|–))?"
            r")(?!\d)"
        )
        self._number = re.compile(self._digits)
        # The same words come again and again, and few of them are numbers.
        self._read_word = lru_cache(maxsize=_WORDS_KEPT)(self._split_word)
        self._money_setup()
        percent = any_of(language.data["percent"]["words"])
        self._percent = re.compile(rf"\s{{0,3}}(?:%|{percent})", re.IGNORECASE)
        self._per_mille = re.compile(r"\s{0,3}‰")
        self._date_setup()

    # ------------------------------------------------------------ numbers

    def parse_number(self, text: str) -> Decimal | None:
        """Read digits with this language's separators: ``2.924,10`` gives 2924.10."""
        text = re.sub(r"[,.](?:-{1,2}|–)$", "", text)
        if ("'" in text or "’" in text) and (
            millions := re.fullmatch(r"([\d'’]+)[.,](\d{3})(?:[.,](\d{1,2}))?", text)
        ):
            whole = re.sub(r"\D", "", millions[1]) + millions[2]
            return Decimal(f"{whole}.{millions[3]}" if millions[3] else whole)
        for blank in _BLANK + "'’":
            text = text.replace(blank, "")
        comma, dot = text.rfind(self._decimal), text.rfind(self._other)
        if comma >= 0 and dot >= 0:
            # The mark that comes last is the decimal one, whatever the language.
            mark = self._decimal if comma > dot else self._other
        elif dot >= 0:
            grouped = re.fullmatch(rf"\d{{1,3}}(?:{re.escape(self._other)}\d{{3}})+", text)
            mark = self._decimal if grouped else self._other
        else:
            mark = self._decimal if text.count(self._decimal) == 1 else "\0"
        whole = "".join("." if c == mark else c for c in text if c.isdigit() or c == mark)
        if len(whole) > _MAX_DIGITS:  # longer than Decimal keeps exactly, and no amount of anything
            return None
        return Decimal(whole) if re.fullmatch(r"\d+(?:\.\d+)?", whole) else None

    def _split(self, word: str) -> list[tuple[str, int]] | None:
        """Take a number word apart: ``fünfundzwanzig`` is 5, a link and 20."""
        parts: list[tuple[str, int]] = []
        at = 0
        while at < len(word):
            for size in range(min(self._longest, len(word) - at), 0, -1):
                piece = word[at : at + size]
                if piece in self._multipliers:
                    parts.append(("times", self._multipliers[piece]))
                elif piece in self._morphemes:
                    parts.append(("plus", self._morphemes[piece]))
                elif not (piece in self._links and 0 < at < len(word) - size):
                    continue
                at += size
                break
            else:
                return None
            if (not self._compound and at < len(word)) or len(parts) > _MAX_WORDS:
                return None
        return parts

    def _split_word(self, text: str) -> tuple[str, list[tuple[str, int]] | None]:
        word = fold(text)
        return word, self._split(word)

    def words(self, text: str) -> Iterator[_Words]:
        """Yield numbers written in words. A lone article such as ``un`` counts as one."""
        run: list[tuple[str, int]] = []
        start = end = count = 0
        waiting = False
        for match in _WORD.finditer(text):
            word, parts = self._read_word(match[0])
            if not parts and not run:
                continue
            gap = text[end : match.start()]
            near = bool(run) and (not gap.strip(" -‑\u00a0\u202f\n") and len(gap) <= 4)
            if parts and _NAME_GOES_ON.match(text, match.end()) and not match[0].isupper():
                parts = None  # "Deux-Sèvres" is a place
            if parts and near and waiting and self._link_next and word not in self._link_next:
                yield from self._finish(run, start, end, count)
                run, waiting = list(parts), False
                start, end, count = match.start(), match.end(), 1
            elif parts and near:
                run += parts
                end, count, waiting = match.end(), count + 1, False
            elif near and word in self._links and not waiting:
                waiting = True
                link_end = match.end()
                # Hold the end of the run back until a number follows the link.
                kept, end = end, link_end
                run.append(("link", kept))
            else:
                yield from self._finish(run, start, end, count)
                run, waiting = (list(parts), False) if parts else ([], False)
                start, end, count = match.start(), match.end(), 1
        yield from self._finish(run, start, end, count)

    def _finish(
        self, run: list[tuple[str, int]], start: int, end: int, count: int
    ) -> Iterator[_Words]:
        if run and run[-1][0] == "link":
            end = run.pop()[1]
        parts = [p for p in run if p[0] != "link"]
        if self._twenties:
            for i in range(1, len(parts)):
                if parts[i] == ("plus", 20) and parts[i - 1] == ("plus", 4):
                    parts[i - 1 : i + 1] = [("plus", 80), ("plus", 0)]  # four times twenty
        if (
            parts
            and len(parts) <= _MAX_WORDS
            and _ordered(parts)
            and (amount := _compose(parts)) < 10**_MAX_DIGITS
        ):
            yield _Words(start, end, amount, count)

    # ------------------------------------------------------------ money

    def _money_setup(self) -> None:
        money = self._language.data["money"]
        self._currencies = {
            fold(spelling): code
            for code, words in money["currencies"].items()
            for word in words
            for spelling in expand(word)
        }
        plain = [w for words in money["currencies"].values() for w in words]
        # Words for many units of a currency at once: "500 contos" are 500 000 escudos.
        self._times: dict[str, int] = {}
        for code, larger in money.get("larger", {}).items():
            for word, times in larger.items():
                plain.append(word)
                for spelling in expand(word):
                    self._currencies[fold(spelling)] = code
                    self._times[fold(spelling)] = times
        self._scales = {
            fold(spelling): int(power)
            for power, words in money.get("scales", {}).items()
            for word in words
            for spelling in expand(word)
        }
        scale = any_of(list(self._scales))
        of = any_of(money.get("of", []))
        cents = any_of(money.get("cents", []))
        link = any_of(money.get("cents_link", []))
        self._scale = re.compile(rf"\s{{0,3}}({scale})", re.IGNORECASE)
        exact = [w for w in plain if len(w) <= 3]  # codes and symbols keep their case
        loose = [w for w in plain if len(w) > 3]
        either = rf"(?:{any_of(exact)}|(?i:{any_of(loose)}))"
        self._after = re.compile(rf"(?:\s{{1,4}}(?i:{of}))?\s{{0,4}}({either})")
        only_after = {s for w in money.get("only_after", []) for s in expand(w)}
        early = [s for w in loose for s in expand(w) if s not in only_after]
        self._before = re.compile(rf"(?<![\w.])({any_of(exact)}|(?i:{any_of(early)}))\s{{0,3}}\Z")
        self._cents = re.compile(
            rf"(?:\s{{1,4}}(?:{link}))?\s{{1,4}}(\d{{1,2}}|[^\W\d_]+(?:[\s-]{{1,3}}[^\W\d_]+){{0,3}}?)\s{{1,4}}(?:{cents})",
            re.I,
        )
        self._not_before = self._language.compile(money.get("not_before", "(?!)"))
        self._not_after = self._language.compile(money.get("not_after", "(?!)"))
        self._bare_cents = re.compile(rf"\s{{1,4}}(?:{cents})", re.IGNORECASE)
        self._infix = {fold(k): v for k, v in money.get("infix", {}).items()}
        marks = "".join(re.escape(k) for k in self._infix)
        self._infixed = (
            re.compile(
                rf"(?<![\w.,])(\d{{1,3}}(?:[. ]\d{{3}}){{0,6}}|\d{{1,18}})\s?([{marks}])\s?(\d\d)(?!\d)"
            )
            if marks
            else None
        )

    def money(self, text: str) -> Iterator[Found[MoneyValue]]:
        """Yield amounts of money, in digits or in words."""
        found: list[Found[MoneyValue]] = []
        country = self._abroad.where(text)
        local = country.money if country else {}
        if self._infixed is not None:
            for match in self._infixed.finditer(text):
                whole = self.parse_number(match[1])
                if whole is not None:
                    amount = whole + Decimal(match[3]).scaleb(-2)
                    value = MoneyValue(amount, self._infix[fold(match[2])])
                    found.append(Found(match.start(), match.end(), value, "money.infix"))
        for number in self._number.finditer(text):
            amount_ = self.parse_number(number[0])
            if amount_ is not None:
                found += self._amount(
                    text, number.start(), number.end(), amount_, "money.digits", local
                )
        for words in self.words(text):
            found += self._amount(
                text, words.start, words.end, Decimal(words.amount), "money.words", local
            )
        last = -1
        for item in sorted(found, key=lambda f: (f.start, -f.end)):
            if item.start >= last:
                yield item
                last = item.end

    def _amount(
        self,
        text: str,
        start: int,
        end: int,
        amount: Decimal,
        rule: str,
        local: Mapping[str, str],
    ) -> Iterator[Found[MoneyValue]]:
        if scale := self._scale.match(text, end):
            amount = amount.scaleb(self._scales[fold(scale[1])])
            end = scale.end()
        if after := self._after.match(text, end):
            code = self._currency(after[1], local)
            if code is None:
                return
            amount *= self._times.get(fold(after[1]), 1)
            end = after.end()
            if self._not_after.match(text, end) or self._not_before.search(
                text, max(0, start - 12), start
            ):
                return  # "Arrêt n° 459 FS-B" is no sum in Swiss francs
            if cents := self._cents.match(text, end):
                part = self._small(cents[1])
                if part is not None:
                    amount, end = amount + Decimal(part).scaleb(-2), cents.end()
            yield Found(start, end, MoneyValue(_plain(amount), code), rule)
        elif (before := self._before.search(text[max(0, start - 24) : start])) is not None:
            begin = max(0, start - 24) + before.start()
            code = self._currency(before[1], local)
            if code is not None:
                yield Found(begin, end, MoneyValue(_plain(amount), code), rule)
        elif (cents := self._bare_cents.match(text, end)) and amount < _HUNDRED:
            code = local.get("CENTS") or self._language.data["money"].get("cents_of", "EUR")
            end = cents.end()
            named = self._after.match(text, end)
            if named and (own := self._currency(named[1], local)):
                code, end = own, named.end()  # "un centavo de dólar"
            yield Found(start, end, MoneyValue(amount.scaleb(-2), code), rule + ".cents")

    def _currency(self, written: str, local: Mapping[str, str]) -> str | None:
        """Return the code of a currency. "Francs", "pesos" and "$" are those of the text's country."""
        code = self._currencies[fold(written)]
        if written in local:
            return local[written]
        if code in local and not _NAMED.search(written):
            return local[code]
        return None if code in _SHARED else code

    def _small(self, word: str) -> int | None:
        if word.isdigit():
            return int(word)
        read = next(self.words(word), None)
        if read is None or (read.start, read.end) != (0, len(word)):
            return None
        return read.amount if read.amount < _HUNDRED else None

    # ------------------------------------------------------------ percentages and plain numbers

    def percents(self, text: str) -> Iterator[Found[PercentValue]]:
        """Yield percentages, in digits or in words."""
        numbers = [
            (m.start(), m.end(), self.parse_number(m[0])) for m in self._number.finditer(text)
        ]
        numbers += [(w.start, w.end, Decimal(w.amount)) for w in self.words(text)]
        for start, end, amount in sorted(numbers, key=lambda n: n[:2]):
            if amount is None:
                continue
            if match := self._percent.match(text, end):
                yield Found(start, match.end(), PercentValue(amount), "percent")
            elif match := self._per_mille.match(text, end):
                yield Found(start, match.end(), PercentValue(amount.scaleb(-1)), "per_mille")

    def number_words(self, text: str) -> Iterator[Found[NumberValue]]:
        """Yield plain numbers in words, except a lone article such as ``un``."""
        for words in self.words(text):
            if words.count > 1 or fold(text[words.start : words.end]) not in self._articles:
                value = NumberValue(Decimal(words.amount))
                yield Found(words.start, words.end, value, "number.words")

    # ------------------------------------------------------------ dates

    def _date_setup(self) -> None:
        dates = self._language.data["dates"]
        compile_ = self._language.compile
        self._written = [Finder(compile_(p, ignore_case=True)) for p in dates["patterns"]]
        self._numeric = re.compile(
            r"(?<![\w.,/-])(?:(?P<iso>(\d{4})(?:-|/)(\d{2})(?:-|/)(\d{2}))"
            r"|(?P<day>\d{1,2})(?P<mark>\.\s?|/|-)(?P<month>\d{1,2})(?P=mark)"
            r"(?P<year>\d{4}|\d{2}))(?![\w/-]|[.,]\d)"
        )

    def dates(self, text: str) -> Iterator[Found[DateValue]]:
        """Yield dates that give at least a month and a year."""
        found: list[Found[DateValue]] = []
        for match in self._numeric.finditer(text):
            if match["iso"]:
                value = _date(int(match[2]), int(match[3]), int(match[4]))
            else:
                value = _date(_year(match["year"]), int(match["month"]), int(match["day"]))
            if value is not None:
                found.append(Found(match.start(), match.end(), value, "date.digits"))
        places = Places(text)
        for finder in self._written:
            for match in finder.finditer(places):
                value, end = self._read_written(text, match)
                if value is not None:
                    rule = "date.written" if value.day else "date.month"
                    found.append(Found(match.start(), end, value, rule))
        last = -1
        for item in sorted(found, key=lambda f: (f.start, -f.end)):
            if item.start >= last:
                yield item
                last = item.end

    def _read_written(self, text: str, match: re.Match[str]) -> tuple[DateValue | None, int]:
        groups, end = match.groupdict(), match.end()
        month = self._language.months.get(fold(groups["month"]))
        day = self._whole(groups["day"]) if groups.get("day") else None
        if groups.get("year"):
            year: int | None = _year(groups["year"])
        elif groups.get("year_words"):
            begin = match.start("year_words")
            words = next(self.words(text[begin : begin + 90]), None)
            year = words.amount if words and words.start == 0 else None
            end = begin + words.end if words else end
        else:
            year = None
        if year is None or month is None or (groups.get("day") and day is None):
            return None, end
        return _date(year, month, day), end

    def _whole(self, word: str) -> int | None:
        digits = re.match(r"\d{1,2}", word)
        if digits:
            return int(digits[0])
        folded = fold(word)
        if folded in self._language.ordinals:
            return self._language.ordinals[folded]
        found = next(self.words(word), None)
        return found.amount if found else None

    def iso_date(self, text: str) -> str | None:
        """Return the first date in a short piece of text, as ISO."""
        found = next(self.dates(text), None)
        return iso(found.value) if found else None


def iso(value: DateValue) -> str:
    """Write a date the ISO way, with the parts it has."""
    parts = [f"{value.year:04}"]
    if value.month:
        parts.append(f"{value.month:02}")
        if value.day:
            parts.append(f"{value.day:02}")
    return "-".join(parts)


def _ordered(parts: list[tuple[str, int]]) -> bool:
    """Say whether no scale comes twice, as in "55 million 450 million", which is no number."""
    seen: list[int] = []
    for kind, value in parts:
        if kind == "times" and value > _HUNDRED:
            if value in seen:
                return False
            seen = [*(v for v in seen if v > value), value]  # a larger scale begins anew
    return True


def _compose(parts: list[tuple[str, int]]) -> int:
    total = current = 0
    for kind, value in parts:
        if kind == "plus":
            current += value
        elif value == _HUNDRED:
            current = max(current, 1) * value
        elif 0 < total < value:
            total, current = (total + current) * value, 0
        else:
            total, current = total + max(current, 1) * value, 0
    return total + current


def _plain(amount: Decimal) -> Decimal:
    """Write 1.5E+6 as 1500000, and keep cents as they are."""
    _, _, exponent = amount.as_tuple()
    return amount.quantize(Decimal(1)) if isinstance(exponent, int) and exponent > 0 else amount


def _year(text: str) -> int:
    number = int("".join(c for c in text if c.isdigit()))
    if number >= _HUNDRED:
        return number
    return number + (1900 if number > 40 else 2000)


def _date(year: int, month: int, day: int | None) -> DateValue | None:
    if not 1000 <= year <= 2999:
        return None
    try:
        return DateValue(year, month, day)
    except ValueError:
        return None


@cache
def values(code: str) -> ValueReader:
    """Return the reader for a language. Built once."""
    return ValueReader(rules(code))
