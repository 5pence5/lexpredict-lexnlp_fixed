"""Read chains of provisions: ``§§ 8 Abs. 3 Nr. 2, 8b``, ``n.os 1 e 2 do artigo 5.º``.

One small parser serves every language. The data file names the units, their
order, the joining words and how a number may look. Both directions work: from
the article inwards, and from the letter outwards.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from typing import Final

from .rules import Rules, any_of, fold, rules

_SPACE: Final = re.compile(r"\s{0,8}")
_MAX_ITEMS: Final = 400
_SHAPES: Final = {
    "arabic": r"\d{1,5}(?:\s?[a-z](?![\w.]))?",
    "roman": r"[IVXLCDM]{1,7}(?![\w])",
    "letter": r"[a-z]{1,2}(?![\w'’])",
    "capital": r"[A-Z](?![\w'’])",
}
_BRACKETED: Final = r"\(\s?(?:{})\s?\)"


@dataclass(frozen=True, slots=True)
class Item:
    """One provision of a chain, with its own place in the text."""

    start: int
    end: int
    path: tuple[tuple[str, str], ...]
    until: str | None = None
    """For the first end of a range, the number of the other end."""


@dataclass(frozen=True, slots=True)
class Chain:
    """Provisions written together, which share the law named beside them."""

    start: int
    end: int
    items: tuple[Item, ...]


@dataclass(frozen=True, slots=True)
class _Unit:
    name: str
    rank: int
    opens: bool
    word: re.Pattern[str]
    plural: re.Pattern[str]
    before: re.Pattern[str] | None
    number: re.Pattern[str]


@dataclass(slots=True)
class _Draft:
    start: int
    end: int
    path: list[tuple[_Unit, str]]
    until: str | None = None


@dataclass(slots=True)
class _State:
    done: list[_Draft] = field(default_factory=list)
    group: list[_Draft] = field(default_factory=list)
    plural: set[str] = field(default_factory=set)
    counts: dict[str, int] = field(default_factory=dict)


class ProvisionReader:
    """Finds chains of provisions in one language."""

    def __init__(self, language: Rules) -> None:
        data = language.data["provisions"]
        self._strip = str.maketrans("", "", data.get("strip", "") + " \t\n\r\u00a0\u202f\u2009()")
        self._ordinals = language.ordinals
        ordinal = any_of(list(language.ordinals)) if language.ordinals else "(?!)"
        units = []
        for rank, item in enumerate(data["unit"]):
            shapes = item.get("shapes", ["arabic"])
            numbers = [f"(?:{p})" for p in item.get("patterns", [])]
            for shape in shapes:
                if shape == "ordinal":
                    numbers.append(f"(?i:{ordinal})")
                    continue
                numbers.append(_BRACKETED.format(_SHAPES[shape]))
                tail = r"\)?" if shape != "arabic" else data.get("arabic_tail", "")
                numbers.append(_SHAPES[shape] + tail)
            words = any_of(item["words"])
            flags = re.IGNORECASE if item.get("ignore_case", True) else 0
            units.append(
                _Unit(
                    name=item["name"],
                    rank=item.get("rank", rank),
                    opens=item.get("opens", False),
                    word=re.compile(rf"(?<!\w){words}", flags),
                    plural=re.compile(any_of(item.get("plural", [])), flags),
                    before=(
                        re.compile(rf"(?<!\w)({ordinal})\s{{1,8}}{words}", re.IGNORECASE)
                        if item.get("ordinal_before")
                        else None
                    ),
                    number=re.compile("|".join(numbers)),
                )
            )
        self._units = tuple(units)
        by_name = {unit.name: unit for unit in units}
        self._separator = language.compile(data["separator"], ignore_case=True)
        self._weak = language.compile(data.get("weak_separator", ","))
        self._range = language.compile(data["range"], ignore_case=True)
        self._joiner = language.compile(data.get("joiner", "(?!)"), ignore_case=True)
        self._following = language.compile(data.get("following", "(?!)"), ignore_case=True)
        self._outward = language.compile(data.get("outward", "(?!)"), ignore_case=True)
        self._tight = tuple(
            (by_name[t["after"]], by_name[t["unit"]], re.compile(t["pattern"]))
            for t in data.get("tight", [])
        )
        first = [rf"(?<!\w){any_of(item['words'])}" for item in data["unit"]]
        first += [u.before.pattern for u in units if u.before is not None]
        self._begin = re.compile("|".join(first), re.IGNORECASE)

    def find(self, text: str) -> Iterator[Chain]:
        """Yield every chain that names at least one article, section or the like."""
        position = 0
        while (match := self._begin.search(text, position)) is not None:
            chain = self._read(text, match.start())
            if chain is None:
                position = match.end()
            else:
                yield chain
                position = chain.end

    # ------------------------------------------------------------ one chain

    def _read(self, text: str, start: int) -> Chain | None:
        opening = self._unit_at(text, start)
        if opening is None:
            return None
        unit, value, at = opening
        state = _State()
        self._count(state, text, start, unit)
        state.group.append(_Draft(start, at, [(unit, value)]))
        while len(state.done) + len(state.group) < _MAX_ITEMS:
            step = self._step(text, at, state)
            if step is None:
                break
            at = step
        drafts = state.done + state.group
        # Inner levels that never reached an article say nothing on their own.
        items = [
            Item(
                d.start,
                d.end,
                tuple((u.name, v) for u, v in d.path),
                d.until,
            )
            for d in drafts
            if any(u.opens for u, _ in d.path)
        ]
        return Chain(start, max(i.end for i in items), tuple(items)) if items else None

    def _step(self, text: str, at: int, state: _State) -> int | None:
        """Read the next piece of a chain, or return ``None`` when it is over."""
        current = state.group[-1]
        for after, unit, pattern in self._tight:
            if current.path[-1][0] is after and (match := pattern.match(text, at)):
                current.path.append((unit, self._clean(match[1])))
                current.end = match.end()
                return match.end()
        here = _skip(text, at)
        if (match := self._following.match(text, here)) and match.end() > here:
            return match.end()
        if (match := self._outward.match(text, here)) and match.end() > here:
            outer = self._unit_at(text, _skip(text, match.end()))
            if outer is not None and outer[0].rank < min(u.rank for u, _ in current.path):
                self._wrap(state, outer[0], outer[1], outer[2])
                return outer[2]
        inner = self._unit_at(text, here)
        if inner is not None and inner[0].rank > current.path[-1][0].rank:
            return self._refine(text, here, state, inner)
        if (match := self._range.match(text, here)) and match.end() > here:
            return self._range_end(text, _skip(text, match.end()), state)
        for pattern in (self._joiner, self._separator):
            if (match := pattern.match(text, here)) and match.end() > here:
                after_it = _skip(text, match.end())
                weak = pattern is self._separator and bool(self._weak.fullmatch(match[0].strip()))
                return self._next_item(
                    text, after_it, state, weak=weak, joined=pattern is self._joiner
                )
        return None

    def _refine(self, text: str, here: int, state: _State, inner: tuple[_Unit, str, int]) -> int:
        unit, value, end = inner
        self._count(state, text, here, unit)
        state.group[-1].path.append((unit, value))
        state.group[-1].end = end
        return end

    def _next_item(
        self, text: str, here: int, state: _State, *, weak: bool, joined: bool
    ) -> int | None:
        current = state.group[-1]
        found = self._unit_at(text, here)
        if found is not None:
            unit, value, end = found
            if unit.rank > current.path[-1][0].rank and weak:
                return self._refine(text, here, state, found)
            deeper = [(u, v) for u, v in current.path if u.rank < unit.rank]
            if joined or unit.opens or not any(u.opens for u, _ in current.path):
                keep = deeper if not joined and any(u.opens for u, _ in deeper) else []
                if joined or unit.opens or any(u.opens for u, _ in state.group[0].path):
                    self._close(state)
                deeper = keep
            self._count(state, text, here, unit, restart=True)
            state.group.append(_Draft(here, end, [*deeper, (unit, value)]))
            return end
        if joined:
            return None
        # A bare number: decide which level it continues.
        level = self._level(text, here, state, weak=weak)
        if level is None:
            return None
        unit, value, end = level
        path = [(u, v) for u, v in current.path if u.rank < unit.rank]
        state.counts[unit.name] = state.counts.get(unit.name, 1) + 1
        state.group.append(_Draft(here, end, [*path, (unit, value)]))
        return end

    def _level(
        self, text: str, here: int, state: _State, *, weak: bool
    ) -> tuple[_Unit, str, int] | None:
        choices: list[tuple[int, _Unit, str, int]] = []
        path = state.group[-1].path
        for depth, (unit, last) in enumerate(reversed(path)):
            match = unit.number.match(text, here)
            if match is None:
                continue
            value = self._value(match[0])
            order = _compare(last, value)
            if order is None:
                continue
            score = 10 * (order > 0) + 6 * (order == 1) - depth
            many = unit.name in state.plural
            if many:
                score += 3 + 4 * (state.counts.get(unit.name, 1) < 2)
            elif depth and not unit.opens:
                score -= 4
            following = self._unit_at(text, _skip(text, match.end()))
            if following is not None:
                # "§ 1 Abs. 2, 3 Abs. 1": what follows shows which level the number has.
                gap = following[0].rank - unit.rank
                score += 12 if gap > 0 else -12
                score -= max(gap - 1, 0)
            if weak and unit.opens and many:
                score += 3
            if re.search(r"\d\s?[a-z]", match[0]) and unit.opens:
                score += 6
            choices.append((score, unit, value, match.end()))
        if not choices:
            return None
        _, unit, value, end = max(choices, key=lambda c: c[0])
        return unit, value, end

    def _range_end(self, text: str, here: int, state: _State) -> int | None:
        current = state.group[-1]
        found = self._unit_at(text, here)
        if found is not None and found[0].rank == current.path[-1][0].rank:
            unit, value, end = found
        else:
            for unit, last in reversed(current.path):
                match = unit.number.match(text, here)
                if match and (_compare(last, self._value(match[0])) or 0) > 0:
                    value, end = self._value(match[0]), match.end()
                    break
            else:
                return None
        path = [(u, v) for u, v in current.path if u.rank < unit.rank]
        current.until = value
        state.counts[unit.name] = state.counts.get(unit.name, 1) + 1
        state.group.append(_Draft(here, end, [*path, (unit, value)]))
        return end

    # ------------------------------------------------------------ pieces

    def _unit_at(self, text: str, at: int) -> tuple[_Unit, str, int] | None:
        for unit in self._units:
            if unit.before and (match := unit.before.match(text, at)):
                return unit, self._value(match[1]), match.end()
            if match := unit.word.match(text, at):
                number = unit.number.match(text, _skip(text, match.end()))
                if number:
                    return unit, self._value(number[0]), number.end()
        return None

    def _count(
        self, state: _State, text: str, at: int, unit: _Unit, *, restart: bool = False
    ) -> None:
        if unit.plural.match(text, at):
            state.plural.add(unit.name)
        elif restart or unit.name not in state.counts:
            state.plural.discard(unit.name)
        state.counts[unit.name] = 1

    def _wrap(self, state: _State, unit: _Unit, value: str, end: int) -> None:
        """Put an outer level around the group: ``… do artigo 5.º``."""
        for draft in state.group:
            if all(u.rank > unit.rank for u, _ in draft.path):
                draft.path.insert(0, (unit, value))
        state.group[-1].end = end
        # The items are complete once they reach an article. What follows starts afresh.
        self._count(state, "", 0, unit)

    @staticmethod
    def _close(state: _State) -> None:
        state.done += state.group
        state.group = []

    def _value(self, raw: str) -> str:
        ordinal = self._ordinals.get(fold(raw))
        return str(ordinal) if ordinal is not None else self._clean(raw)

    def _clean(self, raw: str) -> str:
        return raw.translate(self._strip)


def _skip(text: str, at: int) -> int:
    match = _SPACE.match(text, at)
    return match.end() if match else at


def _compare(last: str, value: str) -> int | None:
    """Say how a number continues a list: 1 for the next one, 2 for later, 0 otherwise."""
    a, b = re.match(r"\D*?(\d+)", last), re.match(r"\D*?(\d+)", value)
    if a and b:
        gap = int(b[1]) - int(a[1])
        return 1 if gap in (0, 1) and value != last else 2 if gap > 0 else 0
    if a or b:
        return None
    if len(last) == len(value) == 1:
        gap = ord(value) - ord(last)
        return 1 if gap == 1 else 2 if gap > 0 else 0
    return 0 if last.isupper() == value.isupper() else None


@cache
def reader(code: str) -> ProvisionReader:
    """Return the reader for a language. Built once."""
    return ProvisionReader(rules(code))
