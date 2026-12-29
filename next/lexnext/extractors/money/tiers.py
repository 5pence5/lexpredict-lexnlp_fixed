# ruff: noqa: RUF001 - contracts use long dashes, so the word lists do too
"""Tiered rates: "5% of Net Sales up to $1m, 3% of Net Sales above that"."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace

from .currencies import SUBUNITS
from .expr import Bracket, Const, Expr, Quantity, Tiered, Var, normal_name
from .formulas import ZERO, Formula, FormulaReader, singular
from .phrases import CONDITIONS, ORDINALS
from .read import Mention
from .words import word_set

__all__ = ["TierReader"]

_MOST_TIERS = 12
_BEFORE_RATE = word_set("at : - – = @ a the rate of")


@dataclass(frozen=True, slots=True)
class _Zone:
    """The slice of the base one rate applies to. ``sliced`` means the text says so plainly."""

    low: Quantity
    high: Quantity | None
    end: int
    sliced: bool


class TierReader:
    """Reads a run of rates in one sentence, each with its own slice."""

    def __init__(self, grammar: FormulaReader) -> None:
        self.grammar = grammar
        self.low = grammar.low

    def read(self, i: int, stop: int) -> Formula | None:
        """Return the tiered rate that starts at token ``i``."""
        opening = self.grammar.by_first.get(i)
        if opening is None or opening.quantity is None or opening.form not in {"money", "percent"}:
            return None
        unit = self.grammar.per_at(opening.last, stop)[1]
        if opening.form == "money" and unit is None:
            return None
        rates = self._rates(opening, unit, stop)
        if len(rates) < 2:
            return None
        base = self._base(opening, unit, stop)
        brackets: list[Bracket] = []
        previous: Quantity | None = None
        end, sliced, whole = i, False, False
        for n, rate in enumerate(rates):
            limit = rates[n + 1].first if n + 1 < len(rates) else stop
            zone = self._zone(rate.last, limit, previous, unit) or self._after_that(rate, previous)
            if zone is None or rate.quantity is None or not self._continues(previous, zone):
                break
            if n and base and self._other_base(rate, base, stop):
                break
            quantity = replace(rate.quantity, per=self.grammar.per_at(rate.last, stop)[1])
            brackets.append(Bracket(Const(quantity), previous or zone.low, zone.high))
            sliced = sliced or zone.sliced
            previous, end = zone.high, zone.end
            if zone.high is None:
                whole = self.grammar.says(end, ",", "including", "the", "first")
                break
        if len(brackets) < 2 or self.low(end) in CONDITIONS:
            return None
        issues = () if sliced or whole else ("tier_method_not_stated",)
        base = base or Var("amount")
        tiers = Tiered(base, tuple(brackets), marginal=not whole)
        return self.grammar.make(i, end, tiers, issues)

    def read_bands(self, i: int, stop: int) -> Formula | None:
        """Read "first 400,000 tons 6 cents; next 400,000 tons 8 cents", rate after band."""
        if any(k in self.grammar.by_first for k in range(max(0, i - 4), i)):
            return None  # "5% on the first $1,000,000": the rate stands before its band
        brackets: list[Bracket] = []
        base: Expr | None = None
        previous: Quantity | None = None
        unit = form = ""
        k, end = i, i
        while k < stop and len(brackets) < _MOST_TIERS:
            band = self._band(k, previous, stop)
            if band is None:
                break
            low, high, after, counted = band
            unit = unit or counted
            base = base or self._base_of_band(after, stop)
            after = self._past_base(after, stop)
            while after < stop and self.low(after) in _BEFORE_RATE:
                after += 1
            rate = self.grammar.by_first.get(after)
            if rate is None or after >= stop or rate.quantity is None:
                break
            if rate.form not in {"money", "percent"} or rate.form != (form or rate.form):
                break
            form = rate.form
            end, per = self.grammar.per_at(rate.last, stop)
            if form == "money" and per is None and self.low(rate.last - 1) in SUBUNITS:
                per = unit  # "first 400,000 tons 6 cents" is a price for each ton
            if form == "money" and per != unit:
                return None  # "first 30 days $500" is one sum for all of them
            brackets.append(Bracket(Const(replace(rate.quantity, per=per)), low, high))
            previous, k = high, end
            if high is None:
                break
            while self.low(k) in {";", ",", "and"} and k < stop:
                k += 1
        if len(brackets) < 2:
            return None
        if form == "money":
            base = Var(f"number of {unit}s", counts=unit)
        tiers = Tiered(base or Var("amount"), tuple(brackets))
        return self.grammar.make(i, end, tiers)

    def _band(
        self, i: int, previous: Quantity | None, stop: int
    ) -> tuple[Quantity, Quantity | None, int, str] | None:
        """Return the ends of a band such as "next 400,000 tons", what follows it and its unit."""
        while self.low(i) in {"the", "for", "on"}:
            i += 1
        word, following = self.low(i), self.low(i + 1)
        if previous is not None and word == "thereafter":
            return previous, None, i + 1, ""
        opens = self._opens_above(word, following) or (word == "in" and following == "excess")
        if previous is None and word != "first":
            return None
        if previous is not None and not opens and word not in ORDINALS:
            return None
        at = i + 1
        while opens and self.low(at) in {"excess", "of", "than"}:
            at += 1
        limit = self.grammar.threshold_at(at)
        if limit is None or limit[1] > stop:
            return None
        amount, end = limit
        unit = "" if amount.currency else singular(self.low(end - 1))
        if previous is None:
            return ZERO, amount, end, unit
        if amount.currency != previous.currency:
            return None
        if opens:
            return (previous, None, end, unit) if amount.value == previous.value else None
        return previous, replace(amount, value=amount.value + previous.value), end, unit

    def _base_of_band(self, end: int, stop: int) -> Expr | None:
        """Return "Net Sales" in "first $1,000,000 of Net Sales: 5%"."""
        if self.low(end) != "of":
            return None
        base = self.grammar.noun_at(end + 1, stop, listed=False)
        return base.expr if base else None

    def _continues(self, previous: Quantity | None, zone: _Zone) -> bool:
        """Tell whether this is the next slice, in the same currency."""
        if previous is None:
            return zone.high is not None
        currencies = {q.currency for q in (previous, zone.low, zone.high) if q and q.value}
        if len(currencies) > 1 or abs(zone.low.value - previous.value) > 1:
            return False
        return zone.high is None or zone.high.value > previous.value

    def _rates(self, opening: Mention, unit: str | None, stop: int) -> list[Mention]:
        out: list[Mention] = []
        at = bisect_left(self.grammar.firsts, opening.first)
        for m in self.grammar.mentions[at : at + 4 * _MOST_TIERS]:
            if m.first >= stop or len(out) == _MOST_TIERS:
                break
            if m.form != opening.form or m.quantity is None:
                continue
            if m.form == "percent" or self.grammar.per_at(m.last, stop)[1] == unit:
                out.append(m)
        return out

    def _zone(self, i: int, stop: int, previous: Quantity | None, unit: str | None) -> _Zone | None:
        limit = self.grammar.threshold_at
        for j in range(i, min(stop, i + 45)):
            word, following = self.low(j), self.low(j + 1)
            if word in CONDITIONS or word == ";":
                return None
            low = self.grammar.by_first.get(j)
            if low and low.range_end == "low" and low.form == "money" and low.quantity:
                pair = limit(low.last + 1)
                return _Zone(low.quantity, pair[0], pair[1], sliced=False) if pair else None
            if word in {"thereafter", "remaining", "remainder", "balance", "excess"} and (
                following != "of" or word in {"remainder", "balance"}
            ):
                return _Zone(previous, None, j + 1, sliced=True) if previous else None
            if self._opens_from_zero(word, following):
                top = limit(j + 1 + (word != "first"), unit)
                if top:
                    end = self._past_base(top[1], stop)
                    return _Zone(previous or ZERO, top[0], end, sliced=word == "first")
            if word in ORDINALS:
                top = limit(j + 1, unit)
                if top and previous:
                    if top[0].currency != previous.currency:
                        return None
                    high = replace(top[0], value=top[0].value + previous.value)
                    return _Zone(previous, high, self._past_base(top[1], stop), sliced=True)
            if word in {"between", "from"}:
                begin = limit(j + 1, unit)
                joined = begin is not None and self.low(begin[1]) in {"and", "to", "-", "–"}
                finish = limit(begin[1] + 1, unit) if begin and joined else None
                if begin and finish:
                    return _Zone(begin[0], finish[0], finish[1], sliced=False)
            if self._opens_above(word, following):
                begin = limit(j + 1 + (word in {"excess", "greater", "more"}), unit)
                if begin:
                    return self._up_from(begin, stop, unit, sliced=word == "excess")
                if previous and following in {"that", "such"}:
                    return _Zone(previous, None, j + 2, sliced=True)
        return None

    def _opens_from_zero(self, word: str, following: str) -> bool:
        return (word, following) in {("up", "to"), ("less", "than")} or word == "first"

    def _opens_above(self, word: str, following: str) -> bool:
        if word in {"over", "above", "exceeding"}:
            return True
        return (word, following) in {("excess", "of"), ("greater", "than"), ("more", "than")}

    def _up_from(
        self, begin: tuple[Quantity, int], stop: int, unit: str | None, *, sliced: bool
    ) -> _Zone:
        k = begin[1]
        while self.low(k) in {"and", "but", ",", "not"}:
            k += 1
        if self.low(k) in {"up", "less", "exceeding", "below", "under"} and k < stop:
            finish = self.grammar.threshold_at(k + 1 + (self.low(k) in {"up", "less"}), unit)
            if finish:
                return _Zone(begin[0], finish[0], finish[1], sliced=False)
        return _Zone(begin[0], None, begin[1], sliced=sliced)

    def _past_base(self, i: int, stop: int) -> int:
        """Step over "of Net Sales" after "the first $1,000,000"."""
        if self.low(i) != "of":
            return i
        base = self.grammar.noun_at(i + 1, stop, listed=False)
        return base.end if base else i

    def _after_that(self, rate: Mention, previous: Quantity | None) -> _Zone | None:
        """Read "... thereafter payment shall be $0.005": the cue stands before the rate."""
        if previous is None:
            return None
        for k in range(rate.first - 1, max(rate.first - 10, 0), -1):
            if self.low(k) == "thereafter":
                end = self.grammar.per_at(rate.last, len(self.grammar.tokens))[0]
                return _Zone(previous, None, end, sliced=True)
        return None

    def _base(self, opening: Mention, unit: str | None, stop: int) -> Expr | None:
        """Return what the rates are taken of."""
        if opening.form == "money":
            end = self.grammar.per_at(opening.last, stop)[0]
            token = self.grammar.tokens[end - 1]
            plural = f"{unit}es" if unit and unit.endswith("s") else f"{unit}s"
            return Var(f"number of {plural}", token.text, token.start, token.end, None, unit)
        i = opening.last
        if self.low(i) not in {"of", "on"}:
            return None
        base = self.grammar.noun_at(i + 1, stop, listed=False)
        if base:
            return base.expr
        # "5% of the first $1,000,000 of Net Sales"
        limit = self.grammar.threshold_at(i + 1)
        if limit and self.low(limit[1]) == "of":
            base = self.grammar.noun_at(limit[1] + 1, stop, listed=False)
        return base.expr if base else None

    def _other_base(self, rate: Mention, base: Expr, stop: int) -> bool:
        """Tell whether this rate is taken of something else than the first one."""
        if rate.form != "percent" or self.low(rate.last) not in {"of", "on"}:
            return False
        found = self.grammar.noun_at(rate.last + 1, stop, listed=False)
        if found is None or not isinstance(found.expr, Var) or not isinstance(base, Var):
            return False
        if found.expr.hint == "anaphor":
            return False
        ours, theirs = (set(normal_name(v.name).split()) for v in (base, found.expr))
        generic = {
            "amount",
            "amounts",
            "sums",
            "portion",
            "balance",
            "excess",
            "remainder",
            *ORDINALS,
        }
        return not (ours <= theirs or theirs <= ours or theirs & generic)
