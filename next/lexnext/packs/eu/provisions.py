# ruff: noqa: E501, RUF001
"""Read chains of provisions: ``§§ 8 Abs. 3 Nr. 2, 8b``, ``n.os 1 e 2 do artigo 5.º``.

One small parser serves every language. The data file names the units, their
order, the joining words and how a number may look. Both directions work: from
the article inwards, and from the letter outwards.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cache
from typing import Final

from .rules import Rules, any_of, expand, fold, rules
from .scan import starts_with

_SPACE: Final = re.compile(r"\s{0,24}")  # a wrapped line may be set in
_MAX_ITEMS: Final = 400
SAME: Final = "="
"""Stands for the number in "the same article" until the reader knows which article that is."""
_SHORT_LIST: Final = 6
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
    contract: bool = False
    """Counted in units that contracts use for their own parts, such as clauses."""
    inner: bool = False
    """Only parts of an article that the text does not name: ``paragraph 1``."""
    needs_law: bool = False
    """Too little on its own: a number with no word for its unit, or inner levels without an article."""


@dataclass(frozen=True, slots=True)
class _Unit:
    name: str
    rank: int
    opens: bool
    word: re.Pattern[str]
    plural: re.Pattern[str]
    before: re.Pattern[str] | None
    number: re.Pattern[str]
    contract: bool = False
    value: str = ""
    """For units without an English name: ``final provision {}``."""
    again: str = ""
    """The name to use inside another unit of the same name: ``§ 1, eerste lid``."""
    alone: re.Pattern[str] | None = None
    """A number that needs no word beside it, such as ``1°``."""
    stands: re.Pattern[str] | None = None
    """Reported even when no article is named: ``Notwithstanding paragraph 1``."""
    lettered: bool = False
    """A letter after the number belongs to it: article ``10e`` is not the tenth article."""
    lower: bool = False
    """Letters are the same large or small: ``AL. A)`` is letter a."""
    loose: re.Pattern[str] | None = None
    """A number without its word that counts only beside a law: ``o 483.º do Código Civil``."""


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

    def __init__(self, language: Rules) -> None:  # noqa: PLR0915
        data = language.data["provisions"]
        self._strip = str.maketrans("", "", data.get("strip", "") + " \t\n\r\u00a0\u202f\u2009()")
        self._strip |= str.maketrans("\u2011\u2010", "--")
        self._trim = re.compile(data["trim"]) if "trim" in data else None
        self._ordinals = language.ordinals
        self._spelled = {
            int(n): next(expand(names[0])) for n, names in language.data.get("ordinals", {}).items()
        }
        ordinal = any_of(list(language.ordinals)) if language.ordinals else "(?!)"
        # Words such as "bis" that may follow any number.
        more = any_of(data.get("suffixes", []))
        # One spelling for "5 bis" and "5-bis" where the language has one.
        self._suffix_join = data.get("suffix_join", " ")
        hyphen = "[-‑]?" if "suffix_join" in data else ""
        self._suffix = re.compile(
            rf"(.*?[^\s-])\s{{0,8}}{hyphen}({more})\s*", re.IGNORECASE | re.DOTALL
        )
        suffix = rf"(?:\s{{0,3}}(?i:{more}))?" if data.get("suffixes") else ""
        units = []
        for rank, item in enumerate(data["unit"]):
            shapes = item.get("shapes", ["arabic"])
            numbers = [f"(?:{language.fill(p)})" for p in item.get("patterns", [])]
            for shape in shapes:
                if shape == "ordinal":
                    numbers.append(f"(?i:{ordinal})")
                    continue
                numbers.append(_BRACKETED.format(_SHAPES[shape]))
                tail = r"\)?" if shape != "arabic" else data.get("arabic_tail", "")
                numbers.append(_SHAPES[shape] + tail)
            words = any_of(item["words"])
            standing = item["words"] if item.get("stands") is True else item.get("stands")
            if "glued" in item:
                glued = "|".join(map(re.escape, item["glued"]))
                words = rf"(?:{words}|(?:{glued})(?={item.get('glued_to', r'\d')}))"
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
                    number=re.compile("|".join(n + suffix for n in numbers) or "(?!)"),
                    value=item.get("value", ""),
                    contract=item.get("contract", False),
                    again=item.get("again", ""),
                    alone=re.compile(rf"(?<!\w){language.fill(item['alone'])}")
                    if "alone" in item
                    else None,
                    stands=re.compile(rf"(?<!\w){any_of(standing)}", flags) if standing else None,
                    lettered=item.get("lettered", False),
                    lower=item.get("lower", False),
                    loose=re.compile(rf"(?<!\w){language.fill(item['alone_with_law'])}")
                    if "alone_with_law" in item
                    else None,
                )
            )
        self._units = tuple(units)
        by_name = {unit.name: unit for unit in reversed(units)}
        self._separator = language.compile(data["separator"], ignore_case=True)
        self._weak = language.compile(data.get("weak_separator", ","))
        self._range = language.compile(data["range"], ignore_case=True)
        self._joiner = language.compile(data.get("joiner", "(?!)"), ignore_case=True)
        self._following = language.compile(data.get("following", "(?!)"), ignore_case=True)
        self._outward = language.compile(data.get("outward", "(?!)"), ignore_case=True)
        self._said = language.compile(data.get("said", "(?!)"), ignore_case=True)
        # How an inner unit after a complete article leads out to the next article.
        self._outward_next = (
            language.compile(data["outward_next"], ignore_case=True)
            if "outward_next" in data
            else self._outward
        )
        # An item that follows with nothing between: "ART2 N1 N2 ART5".
        self._adjacent = language.compile(data["adjacent"]) if "adjacent" in data else None
        # What may follow inner levels that reach no article: "do presente artigo".
        self._no_article = (
            language.compile(data["without_article"], ignore_case=True)
            if "without_article" in data
            else None
        )
        # "letter b), paragraph 3": where a coarser unit after a finer one may still narrow it down.
        self._free_order: bool = data.get("free_order", False)
        # "§ 823 I" is "§ 823 Abs. 1" where the data file says so.
        self._counted = {t["pattern"] for t in data.get("tight", []) if t.get("roman")}
        self._tight = tuple(
            (by_name[t["after"]], by_name[t["unit"]], re.compile(t["pattern"]))
            for t in data.get("tight", [])
        )
        self._ordinal_list = re.compile(
            rf"(?<!\w)({ordinal})(?=\s?,|\s{{1,3}}[^\W\d]{{1,4}}\s)", re.IGNORECASE
        )
        first = [rf"(?<!\w)(?:{u.word.pattern})" for u in units]
        first += [u.before.pattern for u in units if u.before is not None]
        if any(u.before is not None for u in units):
            first.append(self._ordinal_list.pattern)
        first += [f"(?-i:{p.pattern})" for u in units for p in (u.alone, u.loose) if p is not None]
        self._begin = re.compile("|".join(first), re.IGNORECASE)
        self._near = self._near_units(language, units)

    def find(self, text: str, has_law: Callable[[Chain], bool] | None = None) -> Iterator[Chain]:
        """Yield every chain that names at least one article, section or the like.

        ``has_law`` says whether a chain that means nothing on its own stands beside a law.
        """
        position = 0
        while (near := self._near.search(text, position)) is not None:
            match = self._begin.match(text, near.start())
            if match is None:
                position = near.start() + 1
                continue
            chain = self._read(text, match.start())
            if isinstance(chain, int):
                position = max(match.end(), chain)
            elif chain.needs_law and not (has_law and has_law(chain)):
                # Look again inside a short one. A long list would be read again from each item.
                position = match.end() if len(chain.items) < _SHORT_LIST else chain.end
            else:
                yield chain
                position = chain.end

    def go_on(self, text: str, at: int, chain: Chain) -> Chain | None:
        """Read a list that goes on after its first law: ``Articles 1 and 2 of Act A; 5 of Act B``."""
        here = _skip(text, at)
        link = self._separator.match(text, here)
        if link is None or link.end() == here:
            return None
        start = _skip(text, link.end())
        for unit in self._units:
            if (
                unit.opens
                and unit.name == chain.items[-1].path[0][0]
                and (number := unit.number.match(text, start))
            ):
                more = self._read(text, start, (unit, self._value(number[0], unit), number.end()))
                return more if isinstance(more, Chain) else None
        return None

    # ------------------------------------------------------------ one chain

    @staticmethod
    def _near_units(language: Rules, units: list[_Unit]) -> re.Pattern[str]:
        """Return a quick pattern for the places where the long one of all units is worth trying."""
        items = language.data["provisions"]["unit"]
        starts = [spelling for item in items for word in item["words"] for spelling in expand(word)]
        starts += [word for item in items for word in item.get("glued", [])]
        if any(unit.before is not None for unit in units):
            starts += list(language.ordinals)
        alone = [p.pattern for u in units for p in (u.alone, u.loose) if p is not None]
        return re.compile("|".join([rf"(?<!\w){starts_with(starts)}", *alone]))

    def _read(
        self, text: str, start: int, opening: tuple[_Unit, str, int] | None = None
    ) -> Chain | int:
        """Read the chain that starts here, or say from where to look on when there is none.

        Without the second answer a long list such as ``para. 1, para. 2, …`` would be read again from each item.
        """
        loose = False
        if opening is None:
            opening = self._unit_at(text, start)
            if opening is None:
                opening = self._loose_at(text, start)
                loose = opening is not None
        state = _State()
        if opening is None:
            listed = self._ordinals_at(text, start)
            if listed is None:
                return start
            state.group, at = listed
        else:
            unit, value, at = opening
            self._count(state, text, start, unit)
            state.group.append(_Draft(start, at, [(unit, value)]))
        while len(state.done) + len(state.group) < _MAX_ITEMS:
            step = self._step(text, at, state)
            if step is None:
                break
            at = step
        drafts = state.done + state.group
        # Inner levels that never reached an article say nothing on their own.
        alone = any(
            u.stands and u.stands.search(text, start, at) for d in drafts for u, _ in d.path
        )
        items = [
            Item(
                d.start,
                d.end,
                self._path(d.path),
                d.until,
            )
            for d in drafts
            if any(u.opens or (alone and u.stands) for u, _ in d.path)
        ]
        if not items:
            if self._no_article and self._no_article.match(text, drafts[-1].end):
                bare = tuple(Item(d.start, d.end, self._path(d.path), d.until) for d in drafts)
                return Chain(bare[0].start, bare[-1].end, bare, inner=True, needs_law=True)
            return drafts[-1].start
        opening_units = [u for d in drafts for u, _ in d.path if u.opens]
        contract = bool(opening_units) and all(u.contract for u in opening_units)
        end = max(i.end for i in items)
        return Chain(items[0].start, end, tuple(items), contract, not opening_units, loose)

    def _loose_at(self, text: str, at: int) -> tuple[_Unit, str, int] | None:
        for unit in self._units:
            if unit.loose and (match := unit.loose.match(text, at)):
                return unit, self._value(match[1], unit), match.end()
        return None

    def _ordinals_at(self, text: str, start: int) -> tuple[list[_Draft], int] | None:
        """Read ``first and second subparagraphs``, where one word serves several numbers."""
        drafts: list[tuple[int, int, str]] = []
        at = start
        while len(drafts) < 12 and (match := self._ordinal_list.match(text, at)):
            drafts.append((match.start(1), match.end(1), self._value(match[1])))
            here = _skip(text, match.end(1))
            link = self._separator.match(text, here) or self._range.match(text, here)
            if link is None or link.end() == here:
                return None
            at = _skip(text, link.end())
        for unit in self._units:
            if drafts and unit.before and (last := unit.before.match(text, at)):
                group = [_Draft(s, e, [(unit, v)]) for s, e, v in drafts]
                return [*group, _Draft(at, last.end(), [(unit, self._value(last[1]))])], last.end()
        return None

    def _step(self, text: str, at: int, state: _State) -> int | None:
        """Read the next piece of a chain, or return ``None`` when it is over."""
        current = state.group[-1]
        for after, unit, pattern in self._tight:
            if current.path[-1][0] is after and (match := pattern.match(text, at)):
                current.path.append((unit, self._inner(pattern, match[1])))
                current.end = match.end()
                return match.end()
        here = _skip(text, at)
        if (match := self._following.match(text, here)) and match.end() > here:
            return match.end()
        if match := self._outward.match(text, here):  # it may be empty: "n.º 1 artigo 245.º"
            outer = self._unit_at(text, _skip(text, match.end())) or self._said_at(text, match)
            if match.end() == here and "\n" in text[at:here]:
                outer = None  # a heading on the next line
            if outer is not None and outer[0].rank < min(u.rank for u, _ in current.path):
                steps, end = self._outer_steps(text, outer, min(u.rank for u, _ in current.path))
                self._wrap(state, steps, end)
                return end
        inner = self._unit_at(text, here, below=current.path[-1][0].rank)
        if inner is not None:
            return self._refine(text, here, state, inner)
        if listed := self._refine_list(text, here, state):
            return listed  # "§ 5 Abs. 2 erster und zweiter Satz"
        if self._free_order and "\n" not in text[at:here]:
            inner = self._unit_at(text, here)
            if inner is not None and self._narrows(text, inner, current):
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
        if self._adjacent and self._adjacent.match(text, here):
            return self._next_item(text, here, state, weak=False, joined=False)
        return None

    def _said_at(self, text: str, lead: re.Match[str]) -> tuple[_Unit, str, int] | None:
        """Read "of the same article", which has no number."""
        if not self._said.fullmatch(lead[0].strip()):
            return None
        for unit in self._units:
            if unit.opens and (match := unit.word.match(text, _skip(text, lead.end()))):
                return unit, SAME, match.end()
        return None

    def _outer_steps(
        self, text: str, outer: tuple[_Unit, str, int], below: int
    ) -> tuple[list[tuple[_Unit, str]], int]:
        """Read on in the outer provision: the ``(1)`` in ``point (a) of Article 6(1)``."""
        unit, value, end = outer
        steps = [(unit, value)]
        for _ in range(4):
            for after, inner, pattern in self._tight:
                if (
                    steps[-1][0] is after
                    and inner.rank < below
                    and (match := pattern.match(text, end))
                ):
                    steps.append((inner, self._inner(pattern, match[1])))
                    end = match.end()
                    break
            else:
                # "Nr. 1 des § 77 Abs. 3 Satz 1"
                further = self._unit_at(text, _skip(text, end), below=steps[-1][0].rank)
                if further is None or further[0].rank >= below:
                    break
                steps.append(further[:2])
                end = further[2]
        return steps, end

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
            if unit.opens and any(u.opens and u.contract != unit.contract for u, _ in current.path):
                return None
            if (
                unit.rank > current.path[-1][0].rank
                and weak
                and not self._leads_out(text, end, unit)
            ):
                return self._refine(text, here, state, found)
            if weak and self._free_order and self._narrows(text, found, current):
                return self._refine(text, here, state, found)
            whole = any(u.opens for d in state.group for u, _ in d.path)
            if whole and not unit.opens and self._leads_out(text, end, unit):
                # "Article 5(1) and point (a) of Article 6": the point belongs to what follows.
                self._close(state)
                self._count(state, text, here, unit, restart=True)
                state.group.append(_Draft(here, end, [(unit, value)]))
                return end
            deeper = [(u, v) for u, v in current.path if u.rank < unit.rank]
            if joined or unit.opens or not any(u.opens for u, _ in current.path):
                keep = (
                    deeper
                    if not (joined and unit.opens) and any(u.opens for u, _ in deeper)
                    else []
                )
                if joined or unit.opens or any(u.opens for u, _ in state.group[0].path):
                    self._close(state)
                deeper = keep
            self._count(state, text, here, unit, restart=True)
            state.group.append(_Draft(here, end, [*deeper, (unit, value)]))
            return end
        if joined:
            return None
        if weak and (refined := self._refine_list(text, here, state)):
            return refined
        # A bare number: decide which level it continues.
        level = self._level(text, here, state, weak=weak)
        if level is None:
            return None
        place, value, end = level
        unit, path = current.path[place][0], current.path[:place]
        state.counts[unit.name] = state.counts.get(unit.name, 1) + 1
        state.group.append(_Draft(here, end, [*path, (unit, value)]))
        return end

    def _narrows(self, text: str, found: tuple[_Unit, str, int], current: _Draft) -> bool:
        """Say whether a coarser unit narrows down a finer one: ``Article 5, letter b), number 3``."""
        unit, _, end = found
        return (
            not unit.opens
            and unit.rank < current.path[-1][0].rank
            and any(u.opens for u, _ in current.path)
            and all(u.name != unit.name for u, _ in current.path)
            and not self._leads_out(text, end, unit)
        )

    def _refine_list(self, text: str, here: int, state: _State) -> int | None:
        """Read inner units that share one word: ``artikel 2, tweede en derde lid``."""
        listed = self._ordinals_at(text, here)
        current = state.group[-1]
        if listed is None or listed[0][0].path[0][0].rank <= current.path[-1][0].rank:
            return None
        drafts, end = listed
        if self._leads_out(text, end, drafts[0].path[0][0]):
            return None
        outer = list(current.path)
        current.path += drafts[0].path
        current.end = drafts[0].end
        state.group += [_Draft(d.start, d.end, [*outer, *d.path]) for d in drafts[1:]]
        return end

    def _leads_out(self, text: str, at: int, unit: _Unit) -> bool:
        """Say whether a list of inner units ends in ``of Article 6``."""
        for _ in range(12):
            for after, _inner, pattern in self._tight:
                if after is unit and (match := pattern.match(text, at)):
                    at = match.end()
                    break
            here = _skip(text, at)
            if (match := self._outward_next.match(text, here)) and match.end() > here:
                outer = self._unit_at(text, _skip(text, match.end()))
                return outer is not None and outer[0].rank < unit.rank
            match = self._separator.match(text, here) or self._range.match(text, here)
            if match is None or match.end() == here:
                return False
            here = _skip(text, match.end())
            found = self._unit_at(text, here)
            number = unit.number.match(text, here)
            if found is not None and found[0] is unit:
                at = found[2]
            elif found is None and number:
                at = number.end()
            else:
                return False
        return False

    def _level(
        self, text: str, here: int, state: _State, *, weak: bool
    ) -> tuple[int, str, int] | None:
        """Return the place in the current path that a bare number takes, the number and its end."""
        choices: list[tuple[int, int, str, int]] = []
        path = state.group[-1].path
        for depth, (unit, last) in enumerate(reversed(path)):
            match = unit.number.match(text, here)
            if match is None:
                continue
            value = self._value(match[0], unit)
            order = _compare(last, value)
            if order is None:
                continue
            score = 10 * (order > 0) + 6 * (order == 1) - depth
            many = unit.name in state.plural
            if many:
                score += 3 + 4 * (state.counts.get(unit.name, 1) < 2)
            elif depth and not unit.opens:
                score -= 4
            if not unit.opens and _leap(last, value) > 40:
                score -= 12  # "§§ 525 Satz 1, 264 Nr. 2": no section has 264 sentences
            after = _skip(text, match.end())
            following = self._unit_at(text, after, below=unit.rank) or self._unit_at(text, after)
            if following is not None:
                # "§ 1 Abs. 2, 3 Abs. 1": what follows shows which level the number has.
                gap = following[0].rank - unit.rank
                score += 12 if gap > 0 else -12
                score -= max(gap - 1, 0)
            if weak and unit.opens and many:
                score += 3
            if re.search(r"\d\s?[a-z]", match[0]) and unit.opens:
                score += 6
            choices.append((score, len(path) - 1 - depth, value, match.end()))
        if not choices:
            return None
        _, place, value, end = max(choices, key=lambda c: c[0])
        return place, value, end

    def _range_end(self, text: str, here: int, state: _State) -> int | None:
        current = state.group[-1]
        found = self._unit_at(text, here)
        if found is not None and found[0].rank == current.path[-1][0].rank:
            unit, value, end = found
            path = [(u, v) for u, v in current.path if u.rank < unit.rank]
        else:
            for place in range(len(current.path) - 1, -1, -1):
                unit, last = current.path[place]
                match = unit.number.match(text, here)
                if match and (_compare(last, self._value(match[0], unit)) or 0) > 0:
                    value, end, path = (
                        self._value(match[0], unit),
                        match.end(),
                        current.path[:place],
                    )
                    break
            else:
                return None
        current.until = value
        state.counts[unit.name] = state.counts.get(unit.name, 1) + 1
        state.group.append(_Draft(here, end, [*path, (unit, value)]))
        return end

    # ------------------------------------------------------------ pieces

    def _unit_at(self, text: str, at: int, *, below: int = -1) -> tuple[_Unit, str, int] | None:
        for unit in self._units:
            if unit.rank <= below:
                continue
            if unit.before and (match := unit.before.match(text, at)):
                return unit, self._value(match[1]), match.end()
            if match := unit.word.match(text, at):
                number = unit.number.match(text, _skip(text, match.end()))
                if number:
                    return unit, self._value(number[0], unit), number.end()
            if unit.alone and (match := unit.alone.match(text, at)):
                return unit, self._value(match[1], unit), match.end()
        return None

    def _count(
        self, state: _State, text: str, at: int, unit: _Unit, *, restart: bool = False
    ) -> None:
        if unit.plural.match(text, at):
            state.plural.add(unit.name)
        elif restart or unit.name not in state.counts:
            state.plural.discard(unit.name)
        state.counts[unit.name] = 1

    def _wrap(self, state: _State, steps: list[tuple[_Unit, str]], end: int) -> None:
        """Put an outer level around the group: ``… do artigo 5.º``."""
        unit = steps[0][0]
        for draft in state.group:
            if all(u.rank > unit.rank for u, _ in draft.path):
                draft.path[:0] = steps
        state.group[-1].end = end
        # The items are complete once they reach an article. What follows starts afresh.
        self._count(state, "", 0, unit)

    @staticmethod
    def _close(state: _State) -> None:
        state.done += state.group
        state.group = []

    def _path(self, steps: list[tuple[_Unit, str]]) -> tuple[tuple[str, str], ...]:
        out: list[tuple[str, str]] = []
        for unit, value in steps:
            repeated = unit.again and any(name == unit.name for name, _ in out)
            out.append((unit.again if repeated else unit.name, self._named(unit, value)))
        return tuple(out)

    def _named(self, unit: _Unit, value: str) -> str:
        if not unit.value:
            return value
        number, _, rest = value.partition(" ")
        if number.isdigit():
            number = self._spelled.get(int(number), number)
        return unit.value.format(f"{number} {rest}".strip())

    def _value(self, raw: str, unit: _Unit | None = None) -> str:
        if match := self._suffix.fullmatch(raw):
            return f"{self._value(match[1], unit)}{self._suffix_join}{fold(match[2])}"
        if unit and unit.lettered and raw[:1].isdigit():
            return self._clean(raw)
        ordinal = self._ordinals.get(fold(raw))
        cleaned = str(ordinal) if ordinal is not None else self._clean(raw)
        return cleaned.lower() if unit and unit.lower else cleaned

    def _inner(self, pattern: re.Pattern[str], raw: str) -> str:
        value = self._clean(raw)
        return str(_roman(value) or value) if pattern.pattern in self._counted else value

    def _clean(self, raw: str) -> str:
        return (self._trim.sub("", raw) if self._trim else raw).translate(self._strip)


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
        return (
            2 if b and len(last) > 6 and _roman(last) is None else None
        )  # "articles préliminaire et 591"
    if len(last) + len(value) > 2 and (c := _roman(last)) and (d := _roman(value)):
        return 1 if d == c + 1 else 2 if d > c else 0
    if len(last) == len(value) == 1:
        gap = ord(value) - ord(last)
        return 1 if gap == 1 else 2 if gap > 0 else 0
    return 0 if last.isupper() == value.isupper() else None


def _leap(last: str, value: str) -> int:
    """Return how far apart two plain numbers are."""
    a, b = re.match(r"\d+", last), re.match(r"\d+", value)
    return int(b[0]) - int(a[0]) if a and b else 0


def _roman(text: str) -> int | None:
    digits = [
        {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}.get(c)
        for c in text.lower()
    ]
    if not digits or None in digits:
        return None
    pairs = zip(digits, [*digits[1:], 0], strict=True)
    return sum(-(a or 0) if (a or 0) < (b or 0) else (a or 0) for a, b in pairs)


@cache
def reader(code: str) -> ProvisionReader:
    """Return the reader for a language. Built once."""
    return ProvisionReader(rules(code))
