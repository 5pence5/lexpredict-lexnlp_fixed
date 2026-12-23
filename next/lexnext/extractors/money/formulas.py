# ruff: noqa: RUF001 - contracts use curly quotes and long dashes, so the word lists do too
"""Read the calculations a contract describes in words and turn them into :mod:`expr` trees.

The grammar is small and looks only forwards within one sentence. Wording it cannot read stays a
named input, so a
formula is never silently simplified: what is not understood is asked for.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

from .expr import (
    Add,
    Avg,
    Bracket,
    Const,
    Div,
    Expr,
    Max,
    Min,
    Mul,
    Quantity,
    Sub,
    Tiered,
    Var,
    normal_name,
    walk,
)
from .read import Mention, Reader, Token
from .words import word_set

__all__ = ["Formula", "FormulaReader"]


@dataclass(frozen=True, slots=True)
class Formula:
    """One calculation and the text it came from. ``first``/``last`` are token positions."""

    start: int
    end: int
    expr: Expr
    first: int
    last: int
    issues: tuple[str, ...] = ()


_MAX_WORDS = word_set("greater higher larger greatest highest largest maximum")
_MIN_WORDS = word_set("lesser lower smaller least lowest smallest minimum less")
_MANY = word_set("greatest highest largest least lowest smallest")
_ARTICLES = frozenset({"the", "a", "an"})
_LEADING = _ARTICLES | word_set(
    "any all each such every its their your our his her said that those these this of total "
    "then-current"
)
_POINTERS = word_set("such that said those these this foregoing thereof aforesaid")
_CLAUSE_WORDS = word_set(
    "shall will is are was were be been being must may should can could would has have had "
    "does do exceed exceeds exceeded provided but if unless whichever until whereas "
    "notwithstanding then plus minus multiplied divided times including excluding subject "
    "except payable"
)
_NAME_ENDS = word_set(
    "for during in that which who whom whose by from to as at on with under pursuant prior "
    "preceding immediately attributable over below above upon after before within through "
    "accrued without based calculated determined generated actually indicated incurred "
    "published available outstanding allowed permitted relating associated"
)
_NAME_KEEPS = word_set("allowed permitted outstanding available payable")
_PARTICIPLES = word_set(
    "paid payable due received receivable owed owing collected charged billed invoiced "
    "accrued incurred earned allowed permitted"
)
_RATE_NAMES = word_set(
    "libor sofr euribor sonia tibor hibor cdor rate rates prime cpi inflation percentage "
    "yield esbor estr bbsw"
)
_TIME_UNITS = {
    "annum": "year",
    "year": "year",
    "yearly": "year",
    "annually": "year",
    "annual": "year",
    "month": "month",
    "monthly": "month",
    "quarter": "quarter",
    "quarterly": "quarter",
    "week": "week",
    "weekly": "week",
    "day": "day",
    "daily": "day",
    "hour": "hour",
    "hourly": "hour",
}
_LATENESS = word_set("delay late lateness default breach overrun delinquency non")
_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]
_BACK_STOPS = _CLAUSE_WORDS | word_set(
    "of at to equal equals from by for in on with and or as pay pays paid charge bear bears "
    "means mean than exceeding over under plus minus under"
)
_COMPOUND_HEADS = word_set(
    "price amount average number cost value rate sum total product rent balance"
)


_MONEY_WORDS = word_set(
    "amount amounts price prices cost costs revenue revenues fee fees sales value rate "
    "payment payments proceeds profit profits charges charge income liabilities assets "
    "gross net balance royalty royalties expenses credits refunds loss losses damages "
    "salary rent commission commissions deposit sum total budget premium principal "
    "discounts deductions minimum maximum capital debt earnings ebitda billings receipts "
    "purchases"
)


def is_computed(expr: Expr) -> bool:
    """Tell whether this needs any working out."""
    return not isinstance(expr, Const | Var)


@dataclass(frozen=True, slots=True)
class _Parsed:
    expr: Expr
    end: int  # token position after it


class FormulaReader:
    """Finds the calculations in one document."""

    def __init__(self, reader: Reader, mentions: Sequence[Mention]) -> None:
        self.reader = reader
        self.tokens: list[Token] = reader.tokens
        self.mentions = mentions
        self.by_first = {m.first: m for m in mentions}
        self.low = reader.low
        self._stops = self._sentence_ends()

    def _sentence_ends(self) -> list[int]:
        ends, stop = [0] * len(self.tokens), len(self.tokens)
        for i in range(len(self.tokens) - 1, -1, -1):
            if i + 1 < len(self.tokens) and self.tokens[i + 1].sentence != self.tokens[i].sentence:
                stop = i + 1
            ends[i] = stop
        return ends

    def _words(self, i: int, *words: str) -> bool:
        return all(self.low(i + k) == w for k, w in enumerate(words))

    # ---- finding formulas

    def formulas(self) -> list[Formula]:
        """Return every calculation, outermost only, in order."""
        found: list[Formula] = []
        i = 0
        while i < len(self.tokens):
            start = self._start_for(i, found[-1].last if found else 0)
            formula = self._read(start) if start is not None else None
            if formula and formula.last > i:
                found.append(formula)
                i = formula.last
            else:
                i += 1
        return found

    def _read(self, i: int) -> Formula | None:
        stop = self._stops[i]
        tiers = self._tiers(i, stop)
        if tiers:
            return tiers
        parsed = self._sum(i, stop)
        if parsed is None:
            return None
        parsed = self._whichever(parsed, stop)
        parsed = self._limits(parsed, stop)
        if not is_computed(parsed.expr) or not _is_about_money(parsed.expr):
            return None
        return self._formula(i, parsed.end, parsed.expr)

    def _formula(self, first: int, last: int, expr: Expr, issues: tuple[str, ...] = ()) -> Formula:
        while last - 1 > first and self.low(last - 1) in {",", ";", ".", "and", "or"}:
            last -= 1
        return Formula(
            self.tokens[first].start, self.tokens[last - 1].end, expr, first, last, issues
        )

    def _start_for(self, i: int, floor: int) -> int | None:
        """Return where a formula triggered by token ``i`` begins, or ``None``."""
        word = self.low(i)
        if i in self.by_first:
            return i
        if self._comparison(i) or self._combination(i):
            return i - 1 if i > floor and self.low(i - 1) in _ARTICLES else i
        if self._operator(i) is not None and word != "less":
            return self._noun_before(i, floor)
        if (
            word == "less"
            and self.low(i - 1) == ","
            and self.low(i + 1) in _LEADING | {"applicable"}
        ):
            return self._noun_before(i - 1, floor)
        return None

    def _noun_before(self, i: int, floor: int) -> int | None:
        """Return the start of the noun phrase that ends just before token ``i``."""
        k = i - 1
        if self.low(i) in {"increased", "reduced", "decreased"}:
            while k > floor and self.low(k) in {
                "shall",
                "will",
                "may",
                "be",
                "is",
                "are",
                "automatically",
            }:
                k -= 1  # "the Fees shall be increased by 3%"
        if k >= floor and self.low(k) == ",":
            k -= 1
        end = k
        low = max(floor, i - 40)
        sentence = self.tokens[i].sentence
        while k >= low and self.tokens[k].sentence == sentence:
            token = self.tokens[k]
            if token.low == ")":
                while k > low and self.low(k) != "(":
                    k -= 1
                k -= 1
                continue
            if token.low in _ARTICLES | {"such", "each", "its", "their", "your", "our"}:
                # "the average of the monthly billings"
                joined = self.low(k - 1) == "of" and self.low(k - 2) in _COMPOUND_HEADS
                joined = joined or (
                    self.low(k - 1) in {"in", "for", "by"} and self._article_near(k - 1, low)
                )
                if joined and k - 3 >= low:
                    k -= 2
                    continue
                return k
            if token.low == "-" and self.tokens[k - 1].end != token.start:
                break  # a dash between words, as in "YEAR 3 - Annual minimum payment"
            if token.kind not in {"word", "num"} and token.low not in {
                "-",
                "/",
                "&",
                "'",
                "’",
                "%",
            }:
                break
            if token.low in _BACK_STOPS and not (
                token.low == "of" and self.low(k - 1) in _COMPOUND_HEADS | {"rate"}
            ):
                if token.low in {
                    "in",
                    "for",
                    "by",
                    "to",
                    "on",
                    "from",
                    "as",
                    "of",
                    "paid",
                } and self._article_near(k, low):
                    k -= 1
                    continue
                break
            k -= 1
        return k + 1 if k < end else None

    def _article_near(self, k: int, low: int) -> bool:
        """Tell whether an article shortly before ties this word into a noun phrase."""
        for j in range(k - 1, max(low, k - 8) - 1, -1):
            if self.low(j) in _ARTICLES:
                return True
            if self.tokens[j].kind == "punct" or self.low(j) in _CLAUSE_WORDS:
                return False
        return False

    # ---- grammar

    def _operator(self, i: int) -> tuple[str, int] | None:
        """Return the arithmetic word at ``i`` and the position after it."""
        word, following = self.low(i), self.low(i + 1)
        if word == "+" and (
            self.tokens[i - 1].end == self.tokens[i].start or i + 1 not in self.by_first
        ):
            return None  # "$110M+" and "1.5% + 5 Hz"
        if word in {"plus", "+"} or (word in {"increased"} and following == "by"):
            return "+", i + 1 + (following == "by")
        if word in {"minus", "−"} or (word in {"reduced", "decreased"} and following == "by"):
            return "-", i + 1 + (following == "by")
        if word == "less" and following not in {"than", "or", ")", ""}:
            return "-", i + 1
        if word == "net" and following == "of":
            return "-", i + 2
        if word == "multiplied" and following == "by":
            return "*", i + 2
        if (
            word in {"times", "×", "x"}
            and i > 0
            and i - 1 not in self.by_first
            and self.tokens[i - 1].kind != "punct"
        ) and (
            following in _ARTICLES | {"such", "number", "each"}
            or i + 1 in self.by_first
            or word == "×"
        ):
            return "*", i + 1
        if word == "divided" and following == "by":
            return "/", i + 2
        return None

    def _sum(self, i: int, stop: int, *, listed: bool = False) -> _Parsed | None:
        left = self._product(i, stop, listed=listed)
        if left is None:
            return None
        while left.end < stop:
            j = left.end + (self.low(left.end) in {",", "and"})
            verb = j
            while self.low(verb) in {"shall", "will", "may", "be", "is", "are", "automatically"}:
                verb += 1
            if self.low(verb) in {"increased", "reduced", "decreased"}:
                j = verb
            operator = self._operator(j) if j < stop else None
            if operator is None:
                break
            sign, after = operator
            if self.low(after) == ":" and after + 1 < stop:
                after += 1
            right = self._product(after, stop, listed=listed)
            if right is None:
                break
            expr: Expr
            if sign == "+":
                items = left.expr.items if isinstance(left.expr, Add) else (left.expr,)
                expr = Add((*items, right.expr))
            elif sign == "-":
                expr = Sub(left.expr, right.expr)
            elif (
                sign == "*"
            ):  # after a comma it covers everything so far: "A minus B, multiplied by C"
                expr = _times(left.expr, right.expr)
            else:
                expr = Div(left.expr, right.expr)
            left = _Parsed(expr, right.end)
        return left

    def _product(self, i: int, stop: int, *, listed: bool) -> _Parsed | None:
        left = self._term(i, stop, listed=listed)
        while left is not None and left.end < stop:
            operator = self._operator(left.end)
            if operator is None or operator[0] not in "*/":
                break
            right = self._term(operator[1], stop, listed=listed)
            if right is None:
                break
            expr = (
                _times(left.expr, right.expr) if operator[0] == "*" else Div(left.expr, right.expr)
            )
            left = _Parsed(expr, right.end)
        return left

    def _skip_lead(self, i: int, stop: int) -> int:
        """Step over "(i)", "an amount equal to", "either" and the like."""
        moved = True
        while moved and i < stop:
            moved = False
            mark = self._enumerator(i)
            if mark:
                i, moved = mark[1], True
            for j in range(i, min(i + 7, stop)):
                if self.low(j) == "equal" and self.low(j + 1) == "to":
                    i, moved = j + 2, True
                    break
                if (
                    j in self.by_first
                    or self.tokens[j].kind == "punct"
                    or self.low(j) in _CLAUSE_WORDS | {"of"}
                ):
                    break
            if self.low(i) in {"either", "to", "at", "up", "least"} and i + 1 < stop:
                i, moved = i + 1, True
        return i

    def _term(self, i: int, stop: int, *, listed: bool = False) -> _Parsed | None:
        i = self._skip_lead(i, stop)
        if i >= stop:
            return None
        j = i + 1 if self.low(i) in _ARTICLES | {"such"} and i + 1 < stop else i
        comparison = self._comparison(j)
        if comparison:
            return self._compare(*comparison, stop)
        combination = self._combination(j)
        if combination:
            parsed = self._combine(*combination, stop)
            if parsed:
                return parsed
        if i in self.by_first or j in self.by_first:
            return self._quantity(self.by_first.get(i) or self.by_first[j], stop, listed=listed)
        if self.low(i) == "(" and i + 1 < stop:
            inner = self._sum(i + 1, stop, listed=listed)
            if inner and is_computed(inner.expr) and self.low(inner.end) == ")":
                return _Parsed(inner.expr, inner.end + 1)
        return self._noun(i, stop, listed=listed)

    def _quantity(self, mention: Mention, stop: int, *, listed: bool) -> _Parsed:
        i = mention.last
        if mention.quantity is None:
            expr: Expr = self._blank(mention)
        else:
            expr = Const(mention.quantity)
        i, per = self._per(i, stop)
        if per and isinstance(expr, Const):
            expr = Const(replace(expr.quantity, per=per))
        if mention.form == "money" or i >= stop:
            return _Parsed(expr, i)
        if self.low(i) in {"over", "above"} and mention.form in {"percent", "bps"}:
            reference = self._noun(i + 1, stop, listed=listed)  # "4% above the base rate"
            if reference and isinstance(reference.expr, Var) and reference.expr.hint == "rate":
                return _Parsed(Add((reference.expr, expr)), reference.end)
        i = self._step_aside(i, stop)
        if mention.form == "multiple" or self.low(i) in {"of", "off", "on"}:
            j = i + 1 if self.low(i) in {"of", "off", "on"} else i
            if self.low(i) == "off" and self.low(j) == "of":
                j += 1
            if self._words(j, "each", "of") or self._words(j, "all", "of"):
                j += 2
            if j < stop and not (
                self.low(i) == "on" and (per or self.low(j) in {"or", "each", "every"})
            ):
                base = self._term(j, stop, listed=listed)
                if base is not None:
                    return self._over_time(_Parsed(_times(expr, base.expr), base.end), stop)
        return _Parsed(expr, i)

    def _step_aside(self, i: int, stop: int) -> int:
        """Skip what may stand between a share and its base: "20% or more of", "31% [27,012] of"."""
        j = i
        if self.low(j) == "or" and self.low(j + 1) in {
            "more",
            "greater",
            "less",
            "higher",
            "lower",
        }:
            j += 2
        elif self.low(j) in {"[", "("}:
            while j < min(stop, i + 8) and self.low(j) not in {"]", ")"}:
                j += 1
            j += 1
        return j if j < stop and self.low(j) == "of" else i

    def _blank(self, mention: Mention) -> Var:
        shown = self.reader.text[mention.start : mention.end]
        return Var(shown, shown, mention.start, mention.end, "blank")

    def _per(self, i: int, stop: int) -> tuple[int, str | None]:
        """Return a rate's own period or unit: "per annum", "a year", "per share", "/unit"."""
        word = self.low(i)
        if i + 1 >= stop:
            return (
                (i + 1, _TIME_UNITS[word])
                if i < stop and word in {"annually", "monthly", "yearly"}
                else (i, None)
            )
        if word in {"annually", "monthly", "quarterly", "weekly", "daily", "yearly"}:
            return i + 1, _TIME_UNITS[word]
        if word in {"per", "a", "an", "each", "every", "/"}:
            j = i + 1
            if (
                self.low(j)
                in {"calendar", "contract", "fiscal", "lease", "full", "each", "business"}
                and j + 1 < stop
            ):
                j += 1
            unit = self.low(j)
            if self.low(j + 1) == "of" and self.low(j + 2) in _LATENESS:
                return i, None  # "per day of delay" counts days of delay; it is not a daily rate
            if unit in _TIME_UNITS:
                return j + 1, _TIME_UNITS[unit]
            if word in {"per", "/"} and self.tokens[j].kind == "word":
                return j + 1, _singular(unit)
        return i, None

    def period_at(self, i: int) -> tuple[int, str | None]:
        """Return the "per annum" or "per share" at token ``i``, and the position after it."""
        return self._per(i, self._stops[i - 1])

    def _over_time(self, parsed: _Parsed, stop: int) -> _Parsed:
        """Read "1% of the Fees per day of delay" multiplies by the days of delay."""
        i = parsed.end
        if self._words(i, ",") and self.low(i + 1) in {"per", "for"}:
            i += 1
        word = self.low(i)
        if word == "per":
            j = i + 1
        elif word == "for" and self.low(i + 1) in {"each", "every"}:
            j = i + 2
        elif word in {"each", "every"}:
            j = i + 1
        else:
            return parsed
        first = j
        while self.low(j) in {
            "full",
            "calendar",
            "business",
            "working",
            "complete",
            "additional",
            "whole",
            "such",
        }:
            j += 1
        unit = self.low(j)
        if j >= stop or unit not in {"day", "week", "month", "quarter", "year", "annum"}:
            return parsed
        j += 1
        if self.low(j) not in {
            "of",
            "that",
            "by",
            "in",
            "during",
            "or",
            "beyond",
            "late",
            "after",
            "past",
        }:
            period = _TIME_UNITS[unit]
            return _Parsed(_with_period(parsed.expr, period), j) if word == "per" else parsed
        end = j
        while (
            end < stop
            and self.tokens[end].kind == "word"
            and self.low(end) not in _CLAUSE_WORDS
            and end - j < 12
        ):
            end += 1
        name = (
            f"{unit}s {self.reader.text[self.tokens[j].start : self.tokens[end - 1].end]}"
            if end > j
            else f"{unit}s"
        )
        name = name.split(" or part", maxsplit=1)[0].split(" or portion", maxsplit=1)[0]
        text = self.reader.text[self.tokens[first].start : self.tokens[end - 1].end]
        var = Var(
            " ".join(name.split()),
            text,
            self.tokens[first].start,
            self.tokens[end - 1].end,
            None,
            unit,
        )
        return _Parsed(_times(parsed.expr, var), end)

    # ---- greater of, sum of, excess of

    def _comparison(self, i: int) -> tuple[str, int, bool] | None:
        word = self.low(i)
        if word not in _MAX_WORDS and word not in _MIN_WORDS:
            return None
        if self._words(i + 1, "of") or self._words(i + 1, "of", ":"):
            if word in {"maximum", "minimum", "less"} and not self._list_follows(i + 2):
                return None
            after = i + 2 + (self.low(i + 2) == ":")
            return ("max" if word in _MAX_WORDS else "min"), after, word in _MANY
        return None

    def _list_follows(self, i: int) -> bool:
        return self._enumerator(i + (self.low(i) == ":")) is not None

    def _combination(self, i: int) -> tuple[str, int] | None:
        word, following = self.low(i), self.low(i + 1)
        if following == "of" and word in {"sum", "product", "excess", "quotient", "average"}:
            return word, i + 2
        if word == "difference" and following in {"between", "of"}:
            return "difference", i + 2
        if word in {"amount", "extent"}:
            for j in range(i + 1, min(i + 7, len(self.tokens))):
                if self.low(j) == "by" and self.low(j + 1) == "which":
                    return "exceeds", j + 2
                if self.low(j) not in {",", "(", ")", "if", "any"}:
                    break
        return None

    def _compare(self, kind: str, i: int, many: bool, stop: int) -> _Parsed | None:
        items, end = self._items(i, stop, many=many)
        if len(items) < 2:
            return None
        items = _share_base(items)
        return _Parsed(Max(items) if kind == "max" else Min(items), end)

    def _combine(self, kind: str, i: int, stop: int) -> _Parsed | None:
        if kind == "exceeds":
            return self._exceeds(i, stop)
        if kind == "excess":
            j = self._find(i, stop, {"over"})
            left = self._sum(i, j, listed=True) if j else None
            right = self._term(j + 1, stop) if j and left else None
            return _Parsed(_excess(left.expr, right.expr), right.end) if left and right else None
        if kind == "average" and not self._list_follows(i):
            return None  # "the average of the monthly billings" is one input, not a sum to do
        if kind == "quotient":
            return self._sum(i, stop)
        if kind == "sum" and not self._list_follows(i) and i in self.by_first:
            single = self._sum(i, stop)
            if single and isinstance(single.expr, Const):
                return single  # "the sum of $5,000" is only an amount
        if kind == "sum" and not self._list_follows(i):
            whole = self._sum(i, stop)
            if whole and isinstance(whole.expr, Add):
                return whole  # "the sum of A plus B"
        items, end = self._items(i, stop, many=False)
        if len(items) < 2:
            if kind == "average" or not items or not is_computed(items[0]):
                return None
            return _Parsed(items[0], end)
        match kind:
            case "sum":
                return _Parsed(Add(items), end)
            case "product":
                return _Parsed(Mul(items), end)
            case "average":
                return _Parsed(Avg(items), end)
            case _:
                return _Parsed(Sub(items[0], items[1]), end)

    def _exceeds(self, i: int, stop: int) -> _Parsed | None:
        for j in range(i + 1, min(stop, i + 60)):
            if self.low(j) in {"exceed", "exceeds", "exceeded"}:
                left = self._sum(i, j, listed=True)
                right = self._term(j + 1, stop)
                return (
                    _Parsed(_excess(left.expr, right.expr), right.end) if left and right else None
                )
        return None

    def _find(self, i: int, stop: int, words: set[str]) -> int | None:
        for j in range(i, min(stop, i + 80)):
            if self.low(j) in words:
                return j
        return None

    def _enumerator(self, i: int) -> tuple[str, int] | None:
        """Return a list mark such as "(i)", "(a)", "1)": its label and the position after it."""
        if i >= len(self.tokens):
            return None
        if self.low(i) == "(" and self.low(i + 2) == ")":
            label = self.low(i + 1)
            if label in _ROMAN or (len(label) == 1 and label.isalnum()):
                return label, i + 3
        if self.low(i + 1) == ")" and len(self.low(i)) <= 3 and self.low(i - 1) != "(":
            label = self.low(i)
            if label in _ROMAN or label in {"a", "b", "c", "1", "2", "3", "x", "y"}:
                return label, i + 2
        return None

    def _items(self, i: int, stop: int, *, many: bool) -> tuple[tuple[Expr, ...], int]:
        """Return the members of a list, numbered or joined by "and"/"or"."""
        first = self._enumerator(i)
        if first:
            return self._numbered(first, stop)
        items: list[Expr] = []
        end = i
        while i < stop:
            split = self._split(i, stop, commas=many) if len(items) == 0 or many else None
            parsed = self._sum(i, split, listed=True) if split else self._sum(i, stop)
            if parsed is None:
                break
            items.append(parsed.expr)
            end = parsed.end
            if split is None:
                break
            i = split + 1
            while self.low(i) in {"and", "or", ","}:
                i += 1
            mark = self._enumerator(i)
            i = mark[1] if mark else i
        return tuple(items), end

    def _numbered(self, first: tuple[str, int], stop: int) -> tuple[tuple[Expr, ...], int]:
        items: list[Expr] = []
        label, i = first
        end = i
        while True:
            following = self._next_mark(label, i, stop)
            limit = stop
            if following:
                limit = following[0]
                while limit - 1 > i and self.low(limit - 1) in {"and", "or", ",", ";", "plus"}:
                    limit -= 1
            parsed = self._sum(i, limit, listed=following is not None)
            if parsed is None:
                break
            items.append(parsed.expr)
            end = parsed.end
            if not following:
                break
            label, i = following[1], following[2]
        return tuple(items), end

    def _next_mark(self, label: str, i: int, stop: int) -> tuple[int, str, int] | None:
        wanted = set()
        if label in _ROMAN and label != _ROMAN[-1]:
            wanted.add(_ROMAN[_ROMAN.index(label) + 1])
        if len(label) == 1 and label not in {"9", "z"} and label != "i":
            wanted.add(chr(ord(label) + 1))
        for j in range(i, min(stop, i + 220)):
            mark = self._enumerator(j) if self.low(j) == "(" or self.low(j + 1) == ")" else None
            if mark and mark[0] in wanted:
                return j, mark[0], mark[1]
        return None

    def _split(self, i: int, stop: int, *, commas: bool) -> int | None:
        """Return the "and" that separates two members, rather than one inside a member."""
        depth, best, rank = 0, None, 9
        for j in range(i, min(stop, i + 120)):
            word = self.low(j)
            depth += (word == "(") - (word == ")")
            if depth < 0 or (word == ";" and best is not None):
                break
            if depth or j == i:
                continue
            if commas and word == "," and best is None:
                return j
            if word not in {"and", "or"} or (self.low(i - 2) == "between" and word == "or"):
                continue
            k = j + 1
            while self.low(k) == "," or self.low(k) in _ARTICLES:
                k += 1
            if (
                k in self.by_first
                or self._comparison(k)
                or self._combination(k)
                or self._enumerator(j + 1)
            ):
                here = 0
            elif self.low(j + 1) in _ARTICLES | {"such", "any", "all", "that", "its"}:
                here = 1
            elif self.low(j + 1) in _PARTICIPLES:
                here = 3
            else:
                here = 2
            if here < rank:
                best, rank = j, here
            if here == 0:
                break
        return best

    # ---- noun phrases

    def _noun(self, i: int, stop: int, *, listed: bool) -> _Parsed | None:
        """Return a named input.

        ``listed`` means the end is already known, so "and" and verbs may belong to it.
        """
        begin = i
        while i < stop and self.low(i) in _LEADING:
            i += 1
        if self._words(i, "rate", "of") and i + 2 < stop:
            i += 2  # "the rate of LIBOR"
        if self._is_period(i):
            return None  # "sixty (60) days" is a period, not an input
        name_end: int | None = None
        j, depth = i, 0
        while j < min(stop, i + 90):
            token = self.tokens[j]
            word = token.low
            if word == "(":
                depth += 1
                if name_end is None and j > i:
                    name_end = j
            elif word == ")":
                depth -= 1
                if depth < 0:
                    break
            elif depth == 0 and self._ends_noun(j, i, listed=listed):
                break
            elif (
                depth == 0
                and name_end is None
                and j > i
                and ((word in _NAME_ENDS and self.low(j - 1) not in {"-", "‑"}) or word == ",")
            ) and word not in _NAME_KEEPS:
                name_end = j
            j += 1
        while j > i and self.low(j - 1) in {"and", "or", ",", ".", "an", "a", "the", "to"}:
            j -= 1
        name_end = min(name_end or j, j, i + 14)
        if name_end <= i:
            pointer = begin < i and self.low(i - 1) in _POINTERS
            if not pointer:
                return None
            i, name_end = begin, i
            j = max(j, name_end)
        words = [t for t in self.tokens[i:name_end] if t.kind in {"word", "num"}]
        if (
            self.low(i) in {"following", "sum", "further"}
            or not words
            or all(t.kind == "num" for t in words)
        ):
            return None
        text = self.reader.text
        name = " ".join(text[self.tokens[i].start : self.tokens[name_end - 1].end].split())
        pointed = any(self.low(k) in _POINTERS for k in range(begin, i)) or self.low(i) in _POINTERS
        hint = "anaphor" if pointed else None
        lows = {t.low for t in words}
        if lows & _RATE_NAMES or (
            "interest" in lows and lows & {"maximum", "lawful", "legal", "allowable"}
        ):
            hint = "rate"
        counts = _counted(words)
        var = Var(
            name,
            text[self.tokens[begin].start : self.tokens[j - 1].end],
            self.tokens[begin].start,
            0,
            hint,
            counts,
        )
        return _Parsed(replace(var, end=self.tokens[j - 1].end), j)

    def _is_period(self, i: int) -> bool:
        number = self.reader.number_at(i) if i not in self.by_first else None
        if number is None:
            return False
        end = number.end
        while self.low(end) in {"(", ")", "full", "consecutive", "calendar", "business"} or (
            end < len(self.tokens) and self.tokens[end].kind == "num"
        ):
            end += 1
        return self.low(end).removesuffix("s") in {"day", "week", "month", "year", "hour", "minute"}

    def _ends_noun(self, j: int, i: int, *, listed: bool) -> bool:
        token = self.tokens[j]
        word, following = token.low, self.low(j + 1)
        if self._operator(j) is not None or word in {";", ":"}:
            return True
        if listed:
            return False
        if word == ",":
            return True
        if word in {"and", "or"}:
            return following not in _PARTICIPLES
        if token.kind == "punct" and word not in {"-", "/", "&", "'", "’", "‑", '"', "“", "”", "."}:
            return True
        if word == "." and (
            j + 1 >= len(self.tokens)
            or token.end != self.tokens[j + 1].start
            or self.tokens[j + 1].sentence != token.sentence
        ):
            return True
        if (
            j > i
            and word in _CLAUSE_WORDS
            and not (word == "payable" and self.low(j - 1) in {"or", "and", "amounts"})
        ):
            return not (word in {"is", "are", "was", "were"} and self._relative_before(j, i))
        if word in {"up", "in"} and following in {"to", "excess"}:
            return True
        if word in {"for", "per"} and following in {
            "each",
            "every",
            "day",
            "week",
            "month",
            "annum",
        }:
            return True
        return j in self.by_first and self.by_first[j].form == "money"

    def _relative_before(self, j: int, i: int) -> bool:
        """Read "the shares that are outstanding": the verb belongs to the noun phrase."""
        return any(self.low(k) in {"that", "which", "who"} for k in range(max(i, j - 6), j))

    # ---- wording after a formula

    def _whichever(self, parsed: _Parsed, stop: int) -> _Parsed:
        """Read "1% per month or the maximum lawful rate, whichever is less"."""
        i = parsed.end
        if self.low(i) == "on" and (applied := self._noun(i + 1, stop, listed=False)):
            i = applied.end  # "1% per month on the amount due, or ..."
        if self._words(i, "in", "the", "aggregate"):
            i += 3
        i += self.low(i) == ","
        if self.low(i) == "," or self.low(i) not in {"or", "and"} or i + 1 >= stop:
            return parsed
        if self._words(i + 1, ",", "if") and self.low(i + 4) in _MAX_WORDS | _MIN_WORDS:
            other = self._term(i + 5 + (self.low(i + 5) == ","), stop)
            if other:
                items = _share_base((parsed.expr, other.expr))
                return _Parsed(
                    Max(items) if self.low(i + 4) in _MAX_WORDS else Min(items), other.end
                )
            return parsed
        other = self._sum(i + 1, stop)
        if other is None:
            return parsed
        j = other.end + (self.low(other.end) == ",")
        if self.low(j) != "whichever":
            return parsed
        for k in range(j + 1, min(stop, j + 6)):
            if self.low(k) in _MAX_WORDS | _MIN_WORDS:
                items = _share_base((parsed.expr, other.expr))
                return _Parsed(Max(items) if self.low(k) in _MAX_WORDS else Min(items), k + 1)
        return parsed

    def _limits(self, parsed: _Parsed, stop: int) -> _Parsed:
        """Return a cap or floor on the result: ", up to 10%", "but not less than $500"."""
        if not is_computed(parsed.expr) and not (
            isinstance(parsed.expr, Const) and parsed.expr.quantity.per
        ):
            return parsed
        for _ in range(2):
            limit = self._limit_at(parsed.end, stop)
            if limit is None:
                break
            kind, i = limit
            bound = self._term(i, stop)
            if bound is None or (isinstance(bound.expr, Var) and bound.expr.hint != "blank"):
                break
            pair = _share_base((parsed.expr, bound.expr))
            if _kind(pair[0]) != _kind(pair[1]) and "?" not in {_kind(pair[0]), _kind(pair[1])}:
                break
            parsed = _Parsed(Min(pair) if kind == "cap" else Max(pair), bound.end)
        return parsed

    def _limit_at(self, i: int, stop: int) -> tuple[str, int] | None:
        comma = self.low(i) == ","
        i += comma
        while self.low(i) in {
            "but",
            "and",
            "provided",
            "that",
            "in",
            "no",
            "any",
            "event",
            "case",
            "always",
            "however",
        }:
            if self.low(i) == "no" and self.low(i + 1) in {"more", "less", "greater"}:
                break
            i += 1
            if self.low(i) == ",":
                i += 1
        phrases = (
            ("cap", ("not", "to", "exceed")),
            ("cap", ("not", "exceeding")),
            ("cap", ("not", "more", "than")),
            ("cap", ("no", "more", "than")),
            ("cap", ("not", "greater", "than")),
            ("cap", ("capped", "at")),
            ("cap", ("up", "to", "a", "maximum", "of")),
            ("cap", ("up", "to", "a", "maximum", "amount", "of")),
            ("cap", ("subject", "to", "a", "maximum", "of")),
            ("cap", ("subject", "to", "a", "cap", "of")),
            ("cap", ("with", "a", "maximum", "of")),
            ("cap", ("to", "a", "maximum", "of")),
            ("floor", ("not", "less", "than")),
            ("floor", ("no", "less", "than")),
            ("floor", ("less", "than")),
            ("floor", ("subject", "to", "a", "minimum", "of")),
            ("floor", ("subject", "to", "a", "floor", "of")),
            ("floor", ("with", "a", "minimum", "of")),
        )
        for kind, words in phrases:
            if self._words(i, *words):
                if words == ("less", "than") and self.low(i - 1) != "event":
                    continue
                end = i + len(words)
                return (kind, end) if end < stop else None
        if comma and self._words(i, "up", "to") and i + 2 < stop:
            return "cap", i + 2
        return None

    # ---- tiers

    def _tiers(self, i: int, stop: int) -> Formula | None:
        """Read "5% of Net Sales up to $1m, 3% of Net Sales above that" and per-unit equivalents."""
        opening = self.by_first.get(i)
        if opening is None or opening.quantity is None:
            return None
        if opening.form == "money":
            _, unit = self._per(opening.last, stop)
            if unit is None or unit in _TIME_UNITS.values():
                return None
        elif opening.form != "percent":
            return None
        rates = self._rates(opening, stop)
        if len(rates) < 2:
            return None
        brackets: list[Bracket] = []
        previous: Quantity | None = None
        end = i
        signs: set[str] = set()
        for n, rate in enumerate(rates):
            limit = rates[n + 1].first if n + 1 < len(rates) else stop
            zone = self._zone(rate.last, limit, previous)
            if zone is None:
                zone = self._after_that(rate, previous)
            if zone is None:
                break
            low, high, last, sign = zone
            if previous is not None and abs(low.value - previous.value) > 1:
                break
            if rate.quantity is None:
                break
            quantity = replace(rate.quantity, per=self._per(rate.last, stop)[1])
            brackets.append(Bracket(Const(quantity), previous or low, high))
            signs.add(sign)
            previous, end = high, last
            if high is None:
                break
        if len(brackets) < 2:
            return None
        base = self._tier_base(opening, stop)
        issues = () if signs & {"slice"} else ("tier_method_not_stated",)
        return self._formula(i, end, Tiered(base, tuple(brackets), marginal=True), issues)

    def _rates(self, opening: Mention, stop: int) -> list[Mention]:
        out = []
        for m in self._mentions_between(opening.first, stop):
            if (
                m.form == opening.form
                and m.quantity
                and (
                    m.form == "percent"
                    or self._per(m.last, stop)[1] == self._per(opening.last, stop)[1]
                )
            ):
                out.append(m)
        return out

    def _mentions_between(self, i: int, stop: int) -> list[Mention]:
        return [self.by_first[k] for k in range(i, stop) if k in self.by_first]

    def _threshold(self, i: int) -> tuple[Quantity, int] | None:
        """Return a tier limit: money for a percentage, or a count such as "400,000 accesses"."""
        while self.low(i) in {
            "and",
            "including",
            "to",
            "the",
            "first",
            "an",
            "additional",
            "a",
            "total",
            "of",
        }:
            i += 1
        mention = self.by_first.get(i)
        if mention:
            return (
                (mention.quantity, mention.last)
                if mention.form == "money" and mention.quantity
                else None
            )
        number = self.reader.number_at(i)
        if (
            number is None
            or number.end >= len(self.tokens)
            or self.tokens[number.end].kind != "word"
        ):
            return None
        return (Quantity(number.value), number.end + 1) if number.value >= 10 else None

    def _zone(
        self, i: int, stop: int, previous: Quantity | None
    ) -> tuple[Quantity, Quantity | None, int, str] | None:
        zero = Quantity(Decimal(0))
        for j in range(i, min(stop, i + 45)):
            word, following = self.low(j), self.low(j + 1)
            if word in {"thereafter", "remaining", "remainder"} or (word == "balance" and previous):
                return (previous, None, j + 1, "slice") if previous else None
            if (
                (word == "up" and following == "to")
                or (word == "first")
                or (word == "less" and following == "than")
            ):
                top = self._threshold(j + 1 + (word != "first"))
                if top:
                    return previous or zero, top[0], top[1], "slice" if word == "first" else "open"
            if word == "next":
                top = self._threshold(j + 1)
                if top and previous:
                    return (
                        previous,
                        replace(top[0], value=top[0].value + previous.value),
                        top[1],
                        "slice",
                    )
            if word in {"between", "from"}:
                low = self._threshold(j + 1)
                high = (
                    self._threshold(low[1] + 1)
                    if low and self.low(low[1]) in {"and", "to", "-", "–"}
                    else None
                )
                if low and high:
                    return low[0], high[0], high[1], "open"
            if word in {"over", "above", "exceeding"} or (
                (word == "excess" and following == "of")
                or (word in {"greater", "more"} and following == "than")
            ):
                low = self._threshold(j + 1 + (word in {"excess", "greater", "more"}))
                if low:
                    k = low[1]
                    while self.low(k) in {"and", "but", ",", "not"}:
                        k += 1
                    if self.low(k) in {"up", "less", "exceeding", "below", "under"} and k < stop:
                        high = self._threshold(k + 1 + (self.low(k) in {"up", "less"}))
                        if high:
                            return low[0], high[0], high[1], "open"
                    return low[0], None, low[1], "slice" if word == "excess" else "open"
                if previous and following in {"that", "such"}:
                    return previous, None, j + 2, "slice"
        return None

    def _after_that(
        self, rate: Mention, previous: Quantity | None
    ) -> tuple[Quantity, Quantity | None, int, str] | None:
        """Read "... thereafter payment shall be $0.005": the cue stands before the rate."""
        if previous is None:
            return None
        for k in range(rate.first - 1, max(rate.first - 10, 0), -1):
            if self.low(k) == "thereafter":
                return previous, None, self._per(rate.last, len(self.tokens))[0], "slice"
        return None

    def _tier_base(self, opening: Mention, stop: int) -> Expr:
        if opening.form == "money":
            end, unit = self._per(opening.last, stop)
            token = self.tokens[end - 1]
            plural = f"{unit}es" if unit and unit.endswith("s") else f"{unit or 'unit'}s"
            return Var(f"number of {plural}", token.text, token.start, token.end, None, unit)
        i = opening.last
        base = self._term(i + 1, stop) if self.low(i) in {"of", "on"} else None
        if base is None:
            return Var("amount", "", 0, 0)
        return base.expr


# ------------------------------------------------------------------------------------------------
# ------------ helpers


def _times(left: Expr, right: Expr) -> Expr:
    items = (*left.items,) if isinstance(left, Mul) else (left,)
    items += (*right.items,) if isinstance(right, Mul) else (right,)
    return Mul(items)


def _is_about_money(expr: Expr) -> bool:
    """Keep "gross revenue less credits", drop "the Product, less the following deductions"."""
    if any(isinstance(n, Const) and n.quantity.value for n in walk(expr)):
        return True
    if any(isinstance(n, Var) and n.hint == "blank" for n in walk(expr)):
        return True
    if isinstance(expr, Add):
        # "the audit plus applicable interest" lists what is owed without fixing any of it.
        return any(not isinstance(i, Var) or i.hint == "rate" for i in expr.items)
    named = [n for n in walk(expr) if isinstance(n, Var)]
    enough = any if isinstance(expr, Mul | Max | Min) else all
    return enough(
        n.hint in {"rate", "blank"} or n.counts or _MONEY_WORDS & set(normal_name(n.name).split())
        for n in named
    )


def _excess(left: Expr, right: Expr) -> Expr:
    return Max((Const(Quantity(Decimal(0))), Sub(left, right)))


def _bare_percent(expr: Expr) -> bool:
    return isinstance(expr, Const) and expr.quantity.form == "percent" and expr.quantity.per is None


def _share_base(items: tuple[Expr, ...]) -> tuple[Expr, ...]:
    """In "1% of the Fees, up to 10%", the 10% is of the Fees too."""
    base = next(
        (
            i.items[1]
            for i in items
            if isinstance(i, Mul) and len(i.items) > 1 and _is_share(i.items[0])
        ),
        None,
    )
    if base is None:
        return items
    return tuple(Mul((i, base)) if _bare_percent(i) else i for i in items)


def _is_share(expr: Expr) -> bool:
    return isinstance(expr, Const) and expr.quantity.form == "percent"


def _kind(expr: Expr) -> str:
    """Money, a rate, or unknown because an input decides it."""
    if any(isinstance(n, Const) and n.quantity.currency for n in walk(expr)):
        return "money"
    if any(isinstance(n, Var) and n.hint != "rate" for n in walk(expr)):
        return "?"
    return "rate"


def _with_period(expr: Expr, per: str) -> Expr:
    if isinstance(expr, Mul) and isinstance(expr.items[0], Const):
        first = expr.items[0]
        return Mul((Const(replace(first.quantity, per=per)), *expr.items[1:]))
    return expr


def _singular(word: str) -> str:
    if word.endswith("ies"):
        return f"{word[:-3]}y"
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us")) else word


def _counted(words: Sequence[Token]) -> str | None:
    """Return what "the remaining number of months" counts."""
    for k, token in enumerate(words[:-1]):
        if token.low == "number" and words[k + 1].low == "of":
            rest = [w for w in words[k + 2 :] if w.low not in _LEADING]
            nouns = [w for w in rest if w.low not in {"full", "calendar", "business", "call"}]
            return _singular(nouns[0].low) if nouns else None
    return None
