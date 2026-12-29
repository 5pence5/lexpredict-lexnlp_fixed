"""Read the calculations a contract describes in words and turn them into :mod:`expr` trees.

The grammar is small and looks only forwards within one sentence. Wording it cannot read stays a
named input, or adds an issue, so a formula is never silently simplified.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

from .expr import (
    Add,
    Avg,
    Const,
    Div,
    Expr,
    Max,
    Min,
    Mul,
    Quantity,
    Sub,
    Var,
    normal_name,
    swap,
    walk,
)
from .phrases import (
    ADVERBS,
    AFTER_PERIOD,
    ARTICLES,
    BACK_STOPS,
    BACK_WORDS,
    BARE_WORDS,
    CAP_LEADS,
    CAP_NOUNS,
    CHANGES,
    CLAUSE_WORDS,
    COMPOUND_HEADS,
    CONDITIONS,
    DANGLING,
    DEDUCTIONS,
    EXTRAS,
    FIGURE_WORDS,
    FLOOR_LEADS,
    FLOOR_NOUNS,
    INNER_MARKS,
    JOINED_ADJECTIVES,
    JOINING,
    JOINING_AFTER_PARTICIPLE,
    LATENESS,
    LEADING,
    LEGAL_LIMITS,
    LIMIT_FILLERS,
    LIMIT_LEADS,
    LIMIT_OPENERS,
    MAX_WORDS,
    MONEY_WORDS,
    NAME_ENDS,
    NAME_KEEPS,
    NAME_OPENERS,
    NOT_NOUNS,
    NOT_UNITS,
    NOT_VALUES,
    NOUN_MARKS,
    OWNERS,
    PAID_TO,
    PARTICIPLES,
    PAYING,
    PERCENTAGE_NAMES,
    PERIOD_ADJECTIVES,
    PERIOD_FILLERS,
    PERIODS,
    POINTERS,
    QUOTES,
    RATE_NAMES,
    REFERENCES,
    RELATIVE_VERBS,
    RISES,
    SHARE_NAMES,
    SHARED_WORDS,
    SIDES,
    TAX_NAMES,
    THEN_AFTER,
    THRESHOLD_FILLERS,
    TIME_STOPS,
    TIME_UNITS,
    UNIT_ADJECTIVES,
    UNIT_ENDINGS,
    VALUE_WORDS,
    VERBS_BEFORE_CHANGE,
)
from .read import Mention, Reader, Token
from .words import word_set

__all__ = ["Formula", "FormulaReader", "singular"]

_ROMAN = "i ii iii iv v vi vii viii ix x xi xii"
_NUMERALS = tuple(_ROMAN.split())
_MARGIN_WORDS = word_set("above over below under higher lower")
_PLUS = word_set("plus minus together")
_TIMES_WHOLE = word_set("multiplied divided")  # "the sum of A and B, multiplied by 12"
_DEPTH = 24
_CHAIN = 24
_TERMS = 1500
_LOOSE_ENDS = ARTICLES | {"of", "than", "greater", "more", "any", "such", "on", "in", "for", "to"}
ZERO = Quantity(Decimal(0))


# A line of a table or a list: it holds a tab, or a short label and a colon.
_ROW = re.compile(r"(?!\(?\w{1,4}[.)]+\t)[^\n\t]{1,60}\t[^\n]|[^\n\t.;:,$£€%]{1,40}:[ \t]*[$£€]?\d")
_MARK = re.compile(r"\(?[a-z0-9]{1,4}(?:\.\d{1,3})*[.)]*|[•*-]", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Formula:
    """One calculation and the text it came from. ``first``/``last`` are token positions."""

    start: int
    end: int
    expr: Expr
    first: int
    last: int
    issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Parsed:
    """A formula and the token position after it."""

    expr: Expr
    end: int


def is_computed(expr: Expr) -> bool:
    """Tell whether this needs any working out."""
    return not isinstance(expr, Const | Var)


_COSTS = word_set("cost costs rate rent price charge charges fee fees expense expenses value")
_GRADED = word_set("actual full highest lowest net fair market total current then")
# Every word that _named_share, _comparison, _combination and _operator look for.
_FORMULA_WORDS = (
    SHARE_NAMES
    | SIDES
    | CHANGES
    | word_set(
        "lessor sum product excess quotient remainder average multiplying dividing aggregate "
        "difference amount extent plus minus less together net multiplied divided times x"
    )
    | {"+", "−", "×"}  # noqa: RUF001
)


class FormulaReader:
    """Finds the calculations in one document."""

    def __init__(self, reader: Reader, mentions: Sequence[Mention]) -> None:
        self.reader = reader
        self.tokens: list[Token] = reader.tokens
        self.mentions = mentions
        self.firsts = [m.first for m in mentions]
        self.by_first = {m.first: m for m in mentions}
        self.inside = {k for m in mentions for k in range(m.first + 1, m.last)}
        self.low = reader.low
        self._stops = self._sentence_ends()
        self._depth = 0
        self._terms_read = 0
        self._gave_up = False
        self._notes: list[tuple[int, str]] = []
        self._read_already: dict[tuple[str, int, int, bool], Parsed | None] = {}
        self._blank_numbers = {
            m.first: n for n, m in enumerate((m for m in mentions if m.quantity is None), 1)
        }

    def _sentence_ends(self) -> list[int]:
        ends, stop = [0] * len(self.tokens), len(self.tokens)
        self._cells = set(self._cell_starts())
        for i in range(len(self.tokens) - 1, -1, -1):
            if i + 1 < len(self.tokens) and (
                self.tokens[i + 1].sentence != self.tokens[i].sentence or i + 1 in self._cells
            ):
                stop = i + 1
            ends[i] = stop
        return ends

    def _cell_starts(self) -> Iterator[int]:
        """Yield the tokens that open a cell, or the line under a row of cells.

        A calculation does not go on from one cell of a table to the next.
        """
        text = self.reader.text
        if "\t" not in text and "\n" not in text:
            return
        for i in range(1, len(self.tokens)):
            begin, end = self.tokens[i - 1].end, self.tokens[i].start
            if end - begin < 1 or self.tokens[i - 1].sentence != self.tokens[i].sentence:
                continue
            gap = text[begin:end]
            if self.low(i) in {"per", "each", "every"}:
                continue  # "£500<tab>per month"
            if "\t" in gap:
                # "(a)<tab>2% of the Loan" only sets a list mark apart
                if not self._is_mark(i - 1):
                    yield i
            elif "\n" in gap and _ROW.match(text, end):
                yield i

    def _is_mark(self, i: int) -> bool:
        """Tell whether token ``i`` ends a list mark: "(a)", "4.3", "ii."."""
        token = self.tokens[i]
        line = self.reader.text.rfind("\n", 0, token.end) + 1
        return bool(_MARK.fullmatch(self.reader.text[line : token.end].strip()))

    def says(self, i: int, *words: str) -> bool:
        """Tell whether these words stand at token ``i``."""
        return all(self.low(i + k) == w for k, w in enumerate(words))

    def _note(self, i: int, code: str) -> None:
        self._notes.append((i, code))

    # ---- finding formulas

    def formulas(self) -> list[Formula]:
        """Return every calculation, outermost only, in order."""
        # Here, not at the top: the tier reader needs this module.
        from .tiers import TierReader  # noqa: PLC0415

        tiers = TierReader(self)
        found: list[Formula] = []
        i = 0
        while i < len(self.tokens):
            floor = found[-1].last if found else 0
            start = self._start_for(i, floor)
            formula = tiers.read_bands(i, self._stops[i]) if self.low(i) == "first" else None
            if start is not None:
                formula = tiers.read(start, self._stops[start]) or self._read(start)
                if formula and self.low(start - 1) == "(" and start - 1 >= floor:
                    whole = self._read(start - 1)  # "(Rent plus Fees) multiplied by 50%"
                    if whole and whole.last > formula.last + 1:
                        formula = whole
            if formula is None and i in self.by_first:
                formula = self._added_to_rate(i, floor)
            if formula and formula.last > i:
                found.append(formula)
                i = formula.last
            else:
                # No contract nests this deeply, and trying again from every word would be slow.
                i += _DEPTH if self._gave_up else 1
                self._gave_up = False
        return found

    def _added_to_rate(self, i: int, floor: int) -> Formula | None:
        """Read "EURIBOR for three months, as shown at 11 a.m., increased by a margin of 2%"."""
        mention = self.by_first[i]
        if mention.form not in {"percent", "bps"} or mention.quantity is None:
            return None
        k = i - 1
        while self.low(k) in ARTICLES | {"margin", "of", "spread"}:
            k -= 1
        if self.low(k) == "by" and self.low(k - 1) == "increased":
            k -= 1
        elif self.low(k) != "plus":
            return None
        if self.low(k - 1) != ",":
            return None
        sentence = self.tokens[i].sentence
        for n in range(k - 2, max(floor - 1, k - 30), -1):
            if self.tokens[n].sentence != sentence or n in self.inside or self.low(n) == ";":
                return None
            if self.low(n) in RATE_NAMES and self.low(n) != "rates":
                begin = n
                while begin - 1 >= floor and self.tokens[begin - 1].kind == "word":
                    if self.low(begin - 1) in BACK_STOPS | ARTICLES | {"which"}:
                        break
                    begin -= 1
                if begin == n and self.low(n) == "rate":
                    continue  # "at a rate, set each day,"
                rate = self._var(begin, begin, n + 1, k - 1)
                if rate is None:
                    return None
                last, per = self.period_at(mention.last)
                margin = Const(replace(mention.quantity, per=per))
                return self.make(begin, last, Add((rate, margin)))
        return None

    def _read(self, i: int) -> Formula | None:
        stop = self._stops[i]
        self._notes.clear()
        self._read_already.clear()
        self._terms_read, self._gave_up = 0, False
        if self.says(i - 3, "of", "which", "is") and "denominator" in self.low(i - 4):
            return None  # half of a fraction whose other half could not be read
        parsed = self.sum_at(i, stop)
        if parsed is None or not _starts_with_value(parsed.expr):
            return None
        parsed = self._whichever(parsed, stop)
        if self.low(i - 1) != "than" or self.low(parsed.end) not in {"nor", "and", "but"}:
            # "not less than 5% nor more than 10%" is two limits, not a limit on the 5%
            parsed = self._limits(parsed, stop)
        parsed = self._named_rate_floor(parsed, stop)
        if not is_computed(parsed.expr) or not _is_about_money(parsed.expr):
            return None
        if self.low(parsed.end) == "for" and self.low(parsed.end + 1) in {"each", "every"}:
            near = range(parsed.end + 2, parsed.end + 6)
            if any(k in self.by_first for k in near):
                self._note(i, "steps_not_modelled")  # "2% for each 0.1% below 99.9%"
        for k in range(i, parsed.end - 2):
            if self.says(k, "as", "well", "as"):
                self._note(k, "part_not_read")
        if self.says(parsed.end, "minus", "(") or self.says(parsed.end, "plus", "("):
            self._note(i, "part_not_read")  # "minus (A + B + C)"
        if self.says(parsed.end + (self.low(parsed.end) == ","), "as", "well", "as"):
            self._note(i, "part_not_read")
        if self._choice_left(parsed.end, stop):
            return None
        expr = _tell_apart(parsed.expr)
        if expr is None:
            return None
        if isinstance(expr, Mul) and _is_date(expr.items[0]):
            return None  # "... relative to the previous year, multiplied by 30%"
        if _is_count(expr):
            return None  # copies printed less copies included: no money
        parsed = Parsed(expr, parsed.end)
        issues = tuple(dict.fromkeys(code for at, code in self._notes if i <= at < parsed.end))
        return self.make(i, parsed.end, parsed.expr, issues)

    def _choice_left(self, i: int, stop: int) -> bool:
        """Tell whether "or ..., whichever is greater" follows and could not be read."""
        i += self.low(i) == ","
        if self.low(i) != "or":
            return False
        return any(self.low(k) == "whichever" for k in range(i, min(stop, i + 30)))

    def make(self, first: int, last: int, expr: Expr, issues: tuple[str, ...] = ()) -> Formula:
        """Build the result for a token range, without trailing punctuation."""
        while last - 1 > first and self.low(last - 1) in {",", ";", ".", "and", "or"}:
            last -= 1
        start, end = self.tokens[first].start, self.tokens[last - 1].end
        return Formula(start, end, expr, first, last, issues)

    def _start_for(self, i: int, floor: int) -> int | None:
        """Return where a formula triggered by token ``i`` begins, or ``None``."""
        if i in self.by_first:
            return self._alternative_before(i, floor)
        if self.low(i) not in _FORMULA_WORDS:
            return None
        if self._named_share(i):
            k = i
            while k - 1 >= floor and self.tokens[k - 1].kind == "word" and self._is_capital(k - 1):
                k -= 1
            return k
        if self._comparison(i) or self._combination(i):
            return i - 1 if i > floor and self.low(i - 1) in ARTICLES else i
        if self._operator(i) is None:
            return None
        if self.low(i) != "less":
            return self._noun_before(i, floor)
        if self.low(i - 1) in {",", "and"} and self.low(i + 1) in LEADING | {"applicable"}:
            return self._noun_before(i - 1, floor)
        if self._amount_soon(i + 1):
            return self._noun_before(i, floor)
        money = self.low(i - 1) in MONEY_WORDS or (i > 0 and self._is_capital(i - 1))
        money = money and self.low(i + 1) in LEADING
        return self._noun_before(i, floor) if money else None

    def _named_share(self, i: int) -> bool:
        """Tell whether "Percentage of" stands here, as in "the Applicable Percentage of"."""
        return (
            self.low(i) in SHARE_NAMES
            and self.low(i + 1) == "of"
            and self._is_capital(i)
            and i > 0
            and self.tokens[i - 1].kind == "word"
            and self._is_capital(i - 1)
            and self.low(i - 1) not in LEADING
        )

    def _alternative_before(self, i: int, floor: int) -> int:
        """Go back to the noun in "the total Charges paid, or $100,000 if greater"."""
        k = self.by_first[i].last
        k += self.low(k) == ","
        chooses = self.low(k) == "whichever" or (self.low(k) == "if" and self.low(k + 1) in SIDES)
        if self.low(i - 1) != "or" or not chooses:
            return i
        for k in range(i - 3, max(floor, i - 28), -1):
            if self.low(k) in {"to", "exceed", "is", "be", "pay"}:
                if self.low(k + 1) in ARTICLES | OWNERS:
                    return k + 1
                break
        start = self._noun_before(i - 1, floor)
        return i if start is None else start

    def _amount_soon(self, i: int) -> bool:
        """Tell whether an amount starts here, perhaps after "a discount of"."""
        for k in range(i, i + 5):
            if k in self.by_first:
                return True
            if self.low(k) not in ARTICLES | {"discount", "deduction", "margin", "of"}:
                return False
        return False

    def _noun_before(self, i: int, floor: int) -> int | None:
        """Return the start of the noun phrase that ends just before token ``i``."""
        k = i - 1
        if self.low(i) in CHANGES:
            while k > floor and self.low(k) in VERBS_BEFORE_CHANGE:
                k -= 1  # "the Fees shall be increased by 3%"
        if k >= floor and self.low(k) == ",":
            k -= 1
        end = k
        low = max(floor, i - 40)
        sentence = self.tokens[i].sentence
        if any(n in self._cells for n in (i, i - 1)):
            return None  # "+0.2%" in a cell of its own
        while k >= low and self.tokens[k].sentence == sentence and k not in self.inside:
            if k + 1 in self._cells and k < end:
                break
            token = self.tokens[k]
            if token.low == ")":
                while k > low and self.low(k) != "(":
                    k -= 1
                k -= 1
            elif token.low in ARTICLES | OWNERS:
                if self._goes_on_before(k, low):
                    k -= 2
                else:
                    priced = {self.low(n) for n in range(k, end + 1)} & (_COSTS | RATE_NAMES)
                    if self.low(k - 1) in {"at", "by"} and not priced:
                        whole = self._whole_cost(k - 1, low)
                        if whole is not None or self.low(k - 1) == "at":
                            return whole
                    return None if self._dangles(k - 1, low) else k
            elif token.low == "-" and self.tokens[k - 1].end != token.start:
                break  # a dash between words, as in "YEAR 3 - Annual minimum payment"
            elif token.low in {"increase", "charge"} and self.low(k - 1) in ARTICLES:
                k -= 1  # a noun here: "the increase in CPI"
            elif (token.kind not in {"word", "num"} and token.low not in INNER_MARKS) or (
                token.low in BACK_STOPS and not self._joins(k, low)
            ):
                break
            else:
                k -= 1
        if k + 1 > end:
            return None
        if self._dangles(k, low) or self._is_broken_line(k, sentence):
            return None
        if self.low(k) in {",", "and"} and k > low:
            self._note(k + 1, "left_side_may_be_longer")
        return k + 1

    def _whole_cost(self, k: int, low: int) -> int | None:
        """Go back from "the Stable" in "the cost of keeping the horse at the Stable plus 10%"."""
        for n in range(k - 1, max(low, k - 14) - 1, -1):
            if self.tokens[n].kind != "word" or self.tokens[n].sentence != self.tokens[k].sentence:
                break
            if self.low(n) in _COSTS and n not in self.inside:
                begin = n
                while begin > low and self.low(begin - 1) in _GRADED:
                    begin -= 1
                return begin - (self.low(begin - 1) in ARTICLES)
        return None

    def _is_broken_line(self, k: int, sentence: int) -> bool:
        """Tell whether the phrase began on the line before: "at Final", then "Point less 5%"."""
        if k < 5 or self.tokens[k].sentence == sentence or self.tokens[k].kind == "punct":
            return False
        return self.tokens[k - 5].sentence == self.tokens[k].sentence  # too long for a heading

    def _dangles(self, k: int, low: int) -> bool:
        """Tell whether the noun after token ``k`` is only the end of a longer one.

        In "the royalty payable to Acme less 5%", nothing is taken off Acme.
        """
        word, before = self.low(k), self.low(k - 1)
        if k < low:
            return False
        if word == "to":
            return before in PAID_TO
        if word in {",", "and"}:
            return any(self.low(n) == "including" for n in range(max(low, k - 7), k))
        if word == "by" and before in {"increase", "decrease", *CHANGES}:
            return False
        return word in DANGLING and before not in PAYING

    def _goes_on_before(self, k: int, low: int) -> bool:
        """Tell whether the noun phrase reaches back past "the", as in "the average of the fees"."""
        if k - 3 < low:
            return False
        before = self.low(k - 1)
        if before == "of" and self.low(k - 2) in COMPOUND_HEADS:
            return True
        if before in JOINING_AFTER_PARTICIPLE and _participle(self.low(k - 2)):
            return self._article_near(k - 1, low)  # "the deposit paid by the Guest"
        return before in JOINING - {"of"} and self._article_near(k - 1, low)

    def _joins(self, k: int, low: int) -> bool:
        """Tell whether this preposition is inside a longer noun phrase."""
        word, before = self.low(k), self.low(k - 1)
        if word == "of" and before in COMPOUND_HEADS | {"rate"}:
            return True
        if word == "paid" or (word in JOINING_AFTER_PARTICIPLE and _participle(before)):
            return self._article_near(k, low)
        return word in JOINING and self._article_near(k, low)

    def _article_near(self, k: int, low: int) -> bool:
        """Tell whether an article shortly before ties this word into a noun phrase."""
        for j in range(k - 1, max(low, k - 8) - 1, -1):
            if self.low(j) in ARTICLES:
                return True
            if self.tokens[j].kind == "punct" or self.low(j) in CLAUSE_WORDS:
                return False
        return False

    # ---- arithmetic

    def _operator(self, i: int) -> tuple[str, int] | None:
        """Return the arithmetic word at ``i`` and the position after it."""
        if i in self.by_first:
            return None  # the sign in a negative amount belongs to the amount
        word, following = self.low(i), self.low(i + 1)
        if word == "+" and (
            self.tokens[i - 1].end == self.tokens[i].start or i + 1 not in self.by_first
        ):
            return None  # "$110M+" and "1.5% + 5 Hz"
        if word in {"plus", "+"}:
            return "+", i + 1
        if word in CHANGES and following == "by":
            return "+" if word == "increased" else "-", i + 2
        if word in {"minus", "−"}:  # noqa: RUF001
            return "-", i + 1
        if word == "less" and following not in {"than", "or", ")", ""}:
            return "-", i + 1
        if word == "together" and following == "with":
            if any(self.says(i + 2, art, "amount", "equal", "to") for art in ("an", "the")):
                return "+", i + 2
            near = {self.low(k) for k in range(i + 2, i + 6)}
            return ("+", i + 2) if near & {"interest", "taxes", "premium"} else None
        if word == "net" and following == "of":
            return "-", i + 2
        if word in {"multiplied", "divided"} and following == "by":
            return "*" if word == "multiplied" else "/", i + 2
        if word not in {"times", "×", "x"} or i == 0:  # noqa: RUF001
            return None
        if word == "times" and self.tokens[i - 1].kind == "num":
            return None  # "at maximum 3 times a year"
        starts = following in ARTICLES | {"such", "number", "each"} or i + 1 in self.by_first
        closed = self.low(i - 1) == ")"  # "his Service (up to 25 years) x his Salary"
        named = (
            i + 1 < len(self.tokens)
            and (closed or self._is_capital(i - 1))
            and self._is_capital(i + 1)
        )
        small = self.tokens[i].text in {"times", "x", "×"}  # noqa: RUF001
        starts = starts or (small and named)  # "Tariff times Metered Units"
        starts = starts or (small and following in {"his", "her", "its", "their"})
        if word in {"x", "×"} and i - 1 in self.inside | self.by_first.keys():  # noqa: RUF001
            # "€0.0013 x ship length", but not "$5 x 7 inches"
            starts = starts or self.tokens[min(i + 1, len(self.tokens) - 1)].kind == "word"
        return ("*", i + 1) if starts and (closed or self.tokens[i - 1].kind != "punct") else None

    def sum_at(self, i: int, stop: int, *, listed: bool = False) -> Parsed | None:
        """Read terms joined by plus and minus. ``listed`` means that ``stop`` ends the member."""
        key = ("sum", i, stop, listed)
        if key not in self._read_already:
            self._read_already[key] = self._sum(i, stop, listed=listed)
        return self._read_already[key]

    def _sum(self, i: int, stop: int, *, listed: bool) -> Parsed | None:
        left = self._product(i, stop, listed=listed)
        follows = self._operator(i + 1 + 3 * self.says(i + 1, "(", "1", ")"))
        if self.low(i) == "one" and follows and follows[0] in "+-":
            left = self._plain_number(i, stop, CLAUSE_WORDS)  # "one minus the Reserves"
        if left is None:
            return None
        if isinstance(left.expr, Var) and left.expr.hint == "rate":
            left = self._limits(left, stop)  # "SOFR (subject to a 1.00% floor) plus 5%"
        left = self._added_in_brackets(left, stop)
        for _ in range(_CHAIN):
            inputs = [n for n in walk(left.expr) if isinstance(n, Var)]
            past = bool(inputs) and len(inputs[-1].text) > len(inputs[-1].name) + 12
            step = self._step_after(left.end, stop, past=past)
            if step is None and isinstance(left.expr, Add):
                step = self._interest_after(left.end, stop)
            if step is None:
                break
            sign, after = step
            words = {self.low(k) for k in range(left.end, after)}
            if isinstance(left.expr, Const) and "balance" in words:
                return None  # "less $800, the balance of which is halved": of what?
            right = self._factor(after, stop, listed=listed)
            if right is None:
                break
            if self.low(after - 1) == "by" and _is_actor(right.expr):
                break  # "the reserve may be increased by the Servicer"
            if self.low(right.end) in CONDITIONS and self.low(right.end - 1) != ",":
                self._note(i, "conditional_change_not_applied")  # "reduced by 50% if ..."
                break
            if self._belongs_to_rate(left, right.expr):
                left = Parsed(left.expr, right.end)
                continue
            taken_off = sign == "-" and isinstance(right.expr, Var)
            left = Parsed(_join(sign, left.expr, right.expr), right.end)
            if taken_off and not listed:
                left = self._also_taken_off(left, stop)
        return left

    def _also_taken_off(self, left: Parsed, stop: int) -> Parsed:
        """Read the rest of "net sales less returns, discounts and freight"."""
        last = next((n for n in (left.end - 1, left.end - 4) if self.low(n) in DEDUCTIONS), None)
        capital = last is None and self._is_capital(left.end - 1)
        capital = capital or self.says(left.end - 3, "(", "s", ")")
        if last is None and not capital:
            return left
        for _ in range(_CHAIN):
            k = left.end + (self.low(left.end) == ",")
            k += self.low(k) == "and"
            if k == left.end or k >= stop:
                break
            begin = k
            while self.tokens[k].kind == "word" and k < min(stop - 1, begin + 4):
                if self.low(k) in DEDUCTIONS or self.low(k) in CLAUSE_WORDS:
                    break
                k += 1
            if capital and self._is_capital(k - 1) and k == begin + 1:
                follows = self.low(k) in CLAUSE_WORDS or self.low(k) in {".", ";", "which"}
                var = self._var(begin, begin, k, k) if follows else None
                return Parsed(Sub(left.expr, var), k) if var else left
            # "less returns and discounts shall be ..." starts another thought
            if self.low(k) not in DEDUCTIONS or self.low(k + 1) in CLAUSE_WORDS:
                break
            ends = k + 1 >= stop or self.low(k + 1) in {",", "and", ".", ";", ")", "for", "in"}
            var = self._var(begin, begin, k + 1, k + 1) if ends else None
            if var is None:
                break
            left = Parsed(Sub(left.expr, var), k + 1)
        return left

    def _belongs_to_rate(self, left: Parsed, right: Expr) -> bool:
        """In "the present values discounted at the Treasury Rate plus 0.4%", keep one input."""
        if not isinstance(left.expr, Var) or left.expr.hint or not _is_share(right):
            return False
        return len(left.expr.text) > len(left.expr.name) and self.low(left.end - 1) in RATE_NAMES

    def _step_after(self, i: int, stop: int, *, past: bool = False) -> tuple[str, int] | None:
        """Find the next operator, across a comma, "and" or "shall be".

        ``past`` allows the rest of a description: "cover for the Executive and the spouse minus".
        """
        i = self._after_remark(i, stop)
        j = i + (self.low(i) == ",")
        j += self.low(j) == "and"
        verb = j
        while self.low(verb) in VERBS_BEFORE_CHANGE:
            verb += 1
        if self.low(verb) in CHANGES:
            j = verb
        if self.says(j, "the", "balance", "of", "which") or self.says(j, "the", "result"):
            for k in range(j + 2, min(stop, j + 8)):
                if self.low(k) in {"multiplied", "divided"}:
                    j = k
                    break
        operator = self._operator(j) if j < stop else None
        if operator is None:
            j = self._past_tail(i, stop) if past else i
            operator = self._operator(j) if j > i else None
        if operator is None:
            return None
        sign, after = operator
        after += self.low(after) == ":"
        return (sign, after) if after < stop else None

    def _past_tail(self, i: int, stop: int) -> int:
        """Return where "minus" or "plus" stands after "and ...", or ``i``."""
        if self.low(i) not in {"and", "or"}:
            return i
        for k in range(i + 1, min(stop, i + 16)):
            if self.low(k) in {"plus", "minus"}:
                return k
            stops = self.low(k) in CLAUSE_WORDS or self.tokens[k].kind == "punct"
            if stops or k in self.by_first:
                return i
        return i

    def _interest_after(self, i: int, stop: int) -> tuple[str, int] | None:
        """Read the last part of "100% of the principal plus the Premium, and accrued interest"."""
        k = i + (self.low(i) == ",")
        k += self.low(k) == "and"
        first = self.low(i - 1) in EXTRAS and self.low(i - 2) in {"plus", "all", "any", ",", "and"}
        if k > i and first and self.low(k) in EXTRAS:
            return "+", k  # "plus all interest, fees and costs"
        while self.low(i) in {"as", "of", ","} and i < stop:
            i += 1  # "the Applicable Premium as of, and accrued and unpaid interest to, the date"
        k = i + 1 + (self.low(i + 1) in {"any", "all"})
        interest = "interest" in {self.low(n) for n in range(k, k + 5)}
        if self.low(i) != "and" or self.low(k) not in {"accrued", "unpaid"} or not interest:
            return None
        return "+", i + 1

    def _after_remark(self, i: int, stop: int) -> int:
        """Step over "(the "Principal Amount")" and "(as adjusted under Section 7)"."""
        if self.low(i) != "(":
            return i
        for k in range(i + 1, min(stop, i + 25)):
            if k in self.by_first or self._operator(k) is not None or self.low(k) == "(":
                return i
            if self.low(k) == ")":
                after = k + 1 + (self.low(k + 1) == ",")
                return k + 1 if self._operator(after) is not None else i
        return i

    def _added_in_brackets(self, parsed: Parsed, stop: int) -> Parsed:
        """Read "$96,000 (plus any applicable taxes)"."""
        i = parsed.end
        operator = self._operator(i + 1) if self.low(i) == "(" and i + 1 < stop else None
        if operator is None or operator[0] not in "+-" or operator[1] >= stop:
            return parsed
        close = self._find(operator[1], min(stop, i + 30), {")"})
        extra = self.sum_at(operator[1], close, listed=True) if close else None
        if extra is None or extra.end != close:
            return parsed
        return Parsed(_join(operator[0], parsed.expr, extra.expr), extra.end + 1)

    def _factor(self, i: int, stop: int, *, listed: bool) -> Parsed | None:
        """Read what follows an operator. "divided by two" takes a plain number."""
        mark = self._enumerator(i)
        start = mark[1] if mark else i
        plain = self._plain_number(start, stop, CLAUSE_WORDS | {"for", "in"})
        if plain:
            return plain
        return self._product(i, stop, listed=listed)

    def _product(self, i: int, stop: int, *, listed: bool) -> Parsed | None:
        left = self.term_at(i, stop, listed=listed)
        for _ in range(_CHAIN):
            operator = self._operator(left.end) if left and left.end < stop else None
            if left is None or operator is None or operator[0] not in "*/":
                break
            if operator[1] >= stop:
                break
            right = self._plain_or_term(operator[1], stop, listed=listed)
            if right is None:
                break
            left = Parsed(_join(operator[0], left.expr, right.expr), right.end)
        return left

    def _plain_or_term(self, i: int, stop: int, *, listed: bool) -> Parsed | None:
        mark = self._enumerator(i)
        if mark and mark[1] < stop and self.low(i - 1) == "by":
            # "divided by (ii) one minus the Reserves": the mark groups what follows it
            plain = self._plain_number(mark[1], stop, CLAUSE_WORDS)
            if plain and self._operator(plain.end) is None:
                return plain
            return self.sum_at(mark[1], self._own_part(mark[1], stop), listed=listed)
        plain = None if self._is_period(i) else self._plain_number(i, stop, CLAUSE_WORDS)
        return plain or self.term_at(i, stop, listed=listed)

    def _plain_number(self, i: int, stop: int, before: frozenset[str]) -> Parsed | None:
        """Read a number without a unit, such as "twelve (12)"."""
        number = self.reader.number_at(i) if i < stop and i not in self.by_first else None
        if number is None or number.end > stop or self.tokens[i].kind == "blank":
            return None
        end = number.end
        repeated = self.reader.bracketed_number(end)
        if repeated and repeated[0] and repeated[0].value == number.value:
            end = repeated[1]
        after = self.low(end)
        if after in {"(", "-"} and end < stop:
            return None
        ends = end >= stop or self.tokens[end].kind == "punct" or self._operator(end) is not None
        if ends or after in before | {"and", "or"}:
            return Parsed(Const(Quantity(number.value)), end)
        return None

    def _skip_lead(self, i: int, stop: int) -> int:
        """Step over "(i)", "an amount equal to", "either" and the like."""
        for _ in range(6):
            begin = i
            mark = self._enumerator(i)
            if mark and mark[1] < stop:
                i = mark[1]
            for j in range(i, min(i + 7, stop - 2)):
                if self.low(j) == "being" and j > i:
                    i = j + 1  # "a rate being 1% above the base rate"
                    break
                if self.says(j, "equal", "to"):
                    i = j + 2
                    break
                word = self.low(j)
                if j in self.by_first or self.tokens[j].kind == "punct" or word == "of":
                    break
                if word in CLAUSE_WORDS:
                    break
            if self.low(i) in {"either", "to", "at", "up", "least"} and i + 1 < stop:
                i += 1
            further = i + (self.low(i) in ARTICLES)
            if self.low(further) in {"additional", "further"} and further + 1 in self.by_first:
                i = further + 1
            if i == begin:
                break
        return i

    def term_at(self, i: int, stop: int, *, listed: bool = False) -> Parsed | None:
        """Read one term: an amount, a share of something, a comparison or a named input."""
        if self.says(i, "his", "or", "her") and i + 2 < stop:
            i += 2
        key = ("term", i, stop, listed)
        if key in self._read_already:
            return self._read_already[key]
        self._terms_read += 1
        if self._depth >= _DEPTH or self._terms_read > _TERMS:
            self._note(i, "too_deeply_nested")
            self._gave_up = True
            return None
        self._depth += 1
        try:
            parsed = self._term(i, stop, listed=listed)
        finally:
            self._depth -= 1
        self._read_already[key] = parsed
        return parsed

    def _term(self, i: int, stop: int, *, listed: bool) -> Parsed | None:
        i = self._skip_lead(i, stop)
        if i >= stop:
            return None
        j = i + 1 if self.low(i) in ARTICLES | {"such"} and i + 1 < stop else i
        if self.low(j) == "annual" and j + 1 in self.by_first:
            i = j = j + 1  # "an annual 12.5% rate of return"
        elif self.low(j) == "dollar" and self._combination(j + 1):
            j += 1
        comparison = self._comparison(j)
        if comparison:
            return self._compare(*comparison, stop)
        fraction = self._fraction_at(j, stop) if self.low(j) == "fraction" else None
        if fraction:
            return fraction
        combination = self._combination(j)
        if combination:
            parsed = self._combine(*combination, stop)
            if parsed:
                return parsed
            if combination[0] == "sum" and not self._list_follows(combination[1]):
                return self.noun_at(j, stop, listed=listed)
        if self.low(i) == "zero" and self.low(i + 1) == "point":
            return None
        if self.low(i) == "zero" and self.low(i + 1) not in INNER_MARKS:
            return Parsed(Const(ZERO), i + 1)
        for k in range(j, min(stop - 3, j + 5)):
            if self.tokens[k].kind != "word" or not self._is_capital(k):
                break
            if self._named_share(k):
                base = self.term_at(k + 2, stop, listed=listed)
                share = self._var(j, j, k + 1, k + 1)
                if self.low(k + 2) in {"each", "every"} and not self._names_money(
                    base.expr if base else None
                ):
                    return None  # "the Voting Percentage of each Member"
                if base and share:
                    share = replace(share, hint="percentage")
                    return Parsed(_times(share, base.expr), base.end)
        mention = self.by_first.get(i) or self.by_first.get(j)
        if mention:
            return self._quantity(mention, stop, listed=listed)
        if self.low(i) == "(" and i + 1 < stop:
            inner = self.sum_at(i + 1, stop, listed=listed)
            if inner and is_computed(inner.expr) and self.low(inner.end) == ")":
                return Parsed(inner.expr, inner.end + 1)
        return self.noun_at(i, stop, listed=listed)

    def _fraction_at(self, i: int, stop: int) -> Parsed | None:
        """Read "a fraction, the numerator of which is A and the denominator of which is B"."""
        top = self._find(i, min(stop, i + 12), {"numerator"})
        below = self._find(top, stop, {"denominator"}) if top else None
        if top is None or below is None:
            return None
        sides: list[int] = []
        for at in (top, below):
            k = at + 1 + 2 * self.says(at + 1, "of", "which") + (self.low(at + 1) == "being")
            k += self.low(k) in {"shall", "will"}
            k += self.low(k) in {"is", "be", "equals"}
            if k == at + 1:
                return None
            sides.append(k)
        cut = below
        while self.low(cut - 1) in {"the", "and", ",", "(", ")", "b", "ii", "y", "2"}:
            cut -= 1
        over = self.sum_at(sides[0], cut, listed=True) if sides[0] < cut else None
        under = self._factor(sides[1], stop, listed=False) if over and sides[1] < stop else None
        return Parsed(Div(over.expr, under.expr), under.end) if over and under else None

    # ---- amounts and shares

    def _quantity(self, mention: Mention, stop: int, *, listed: bool) -> Parsed:
        i = mention.last
        if self.low(i) == "]" and self.low(mention.first - 1) == "[" and i + 1 < stop:
            read = self._quantity_until(mention, i + 1, stop, listed=listed)
            if read.end > i + 1:
                return read  # "[10%] of the Fees"
        return self._quantity_until(mention, i, stop, listed=listed)

    def _quantity_until(self, mention: Mention, i: int, stop: int, *, listed: bool) -> Parsed:
        expr = Const(mention.quantity) if mention.quantity else self.blank(mention)
        i, per = self.per_at(i, stop)
        if per and isinstance(expr, Const):
            expr = Const(replace(expr.quantity, per=per))
        if i >= stop:
            return Parsed(expr, i)
        if mention.form == "money":
            if self.says(i, "less", "than") and not per and self.low(mention.first - 1) != "or":
                whole = self.term_at(i + 2, stop, listed=listed)  # "$1 less than the Price"
                if whole and not isinstance(whole.expr, Const) and self._names_money(whole.expr):
                    return Parsed(Sub(whole.expr, expr), whole.end)
            return Parsed(expr, i) if per else self._over_time(Parsed(expr, i), stop)
        against = self._margin(expr, i, stop, listed=listed)
        if against:
            return against
        i = self._step_aside(i, stop)
        returns = i + 2 * self.says(i, "rate", "of")
        if self.says(returns, "return", "on") and returns + 2 < stop:
            invested = self.noun_at(returns + 2, stop, listed=listed, share=True)
            if invested:
                return Parsed(_times(expr, invested.expr), invested.end)
        base = self._base(mention, i, stop, per, listed=listed)
        if base:
            return self._over_time(Parsed(_times(expr, base.expr), base.end), stop)
        shared = self._base_of_partner(i, stop)
        if shared:
            return Parsed(_times(expr, shared), i)
        return Parsed(expr, i)

    def _margin(self, expr: Expr, i: int, stop: int, *, listed: bool) -> Parsed | None:
        """Read "4% above the base rate" and "2% below the base rate"."""
        i += self.low(i) in {".", ","} and self.low(i + 1) in _MARGIN_WORDS  # "3 per cent. above"
        word = self.low(i)
        k = i + 1 + 2 * self.says(i, "in", "excess", "of")
        k += self.low(i) in {"less", "more", "higher", "lower"} and self.low(i + 1) == "than"
        k += 2 * (self.says(i, "over", "and", "above") or self.says(i, "above", "and", "over"))
        if k == i + 1 and word not in {"over", "above", "below", "under"}:
            return None
        reference = self._reference_rate(k, stop, listed=listed) if k < stop else None
        if not reference or not isinstance(reference.expr, Var):
            return None
        percent = isinstance(expr, Const) and expr.quantity.per is None
        cost = percent and word in {"over", "above"} and self._says_cost(k, reference.end)
        if reference.expr.hint != "rate" and not cost:
            return None
        word = {
            "in": "over",
            "more": "over",
            "higher": "over",
            "less": "under",
            "lower": "under",
        }.get(word, word)
        if word in {"over", "above"}:
            return Parsed(Add((reference.expr, expr)), reference.end)
        return Parsed(Sub(reference.expr, expr), reference.end)

    def _reference_rate(self, k: int, stop: int, *, listed: bool) -> Parsed | None:
        """Read "the base rate" and "the 3 month LIBOR rate"."""
        found = self.noun_at(k, stop, listed=listed)
        first = k + (self.low(k) in ARTICLES)
        number = self.reader.number_at(first) if found is None else None
        if number is None:
            return found
        last = number.end + (self.low(number.end) in {"-", "\u2011"})
        if self.low(last) not in {"month", "months"} or last + 1 >= stop:
            return None
        found = self.noun_at(last + 1, stop, listed=listed)
        if found is None or not isinstance(found.expr, Var):
            return None
        start = self.tokens[first].start
        text = self.reader.text[start : found.expr.end]
        period = self.reader.text[start : self.tokens[last].end]
        name = f"{period} {found.expr.name}"
        return Parsed(replace(found.expr, name=name, text=text, start=start), found.end)

    def _base(
        self, mention: Mention, i: int, stop: int, per: str | None, *, listed: bool
    ) -> Parsed | None:
        """Read what a percentage or multiple is taken of."""
        link = self.low(i)
        if mention.form not in {"percent", "bps", "multiple"}:
            return None
        within = link == "in" and self.low(i + 1) in {"principal", "aggregate", "interest", "value"}
        if link not in {"of", "off", "on"} and not within and mention.form != "multiple":
            return None
        j = i + (link in {"of", "off", "on", "in"})
        if link == "off" and self.low(j) == "of":
            j += 1
        if self.low(j) in {"each", "all"} and self.low(j + 1) == "of":
            j += 2
        if j >= stop or (link == "on" and per):
            return None
        first = self._first_slice(j, stop)
        if first:
            return first
        base = self.term_at(j, stop, listed=listed)
        if base is None:
            return None
        if isinstance(base.expr, Var):
            words = f" {base.expr.text} "
            limited = self.low(base.end) in {"exceeds", "exceed"} or " by which " in words
            if limited or self.says(base.end - 1, "which", "exceeds"):
                return None  # only part of it counts, and which part was not read
            base = self.noun_at(j, stop, listed=listed, share=True) or base
        if link == "on" and not (is_computed(base.expr) or self._names_money(base.expr)):
            return None  # "30% on signature" says when, not of what
        return self._above_threshold(base, stop)

    def _says_cost(self, i: int, stop: int) -> bool:
        """Tell whether "5% over the cost of X" marks up a price, not a limit."""
        i += self.low(i) in ARTICLES | OWNERS
        return any(self.low(k) in {"cost", "costs", "price"} for k in range(i, min(stop, i + 3)))

    def _names_money(self, expr: Expr | None) -> bool:
        if not isinstance(expr, Var):
            return True
        return bool(MONEY_WORDS & set(normal_name(expr.name).split()))

    def _first_slice(self, i: int, stop: int) -> Parsed | None:
        """Read "the first $1,000,000 of Net Sales"."""
        i += self.low(i) == "the"
        mention = self.by_first.get(i + 1)
        if self.low(i) != "first" or not mention or mention.form != "money":
            return None
        if mention.quantity is None or self.low(mention.last) != "of":
            return None
        base = self.noun_at(mention.last + 1, stop, listed=False)
        if base is None:
            return None
        return Parsed(Min((base.expr, Const(mention.quantity))), base.end)

    def _above_threshold(self, base: Parsed, stop: int) -> Parsed:
        """Read "Net Sales in excess of $1,000,000, up to $5,000,000": only that slice counts."""
        i = base.end
        if self.says(i, "in", "excess", "of"):
            i += 3
        elif self.low(i) in {"over", "above", "exceeding"}:
            i += 1
        elif self.low(i) in {"greater", "more"} and self.low(i + 1) == "than":
            i += 2
        else:
            return base
        low = self.by_first.get(i)
        if low is None or low.form != "money" or low.quantity is None or i >= stop:
            return base
        k, top = low.last, None
        while self.low(k) in {",", "and", "but"}:
            k += 1
        if (
            self.says(k, "up", "to")
            or self.says(k, "not", "exceeding")
            or self.says(k, "less", "than")
        ):
            top = self.by_first.get(k + 2)
        if top and top.form == "money" and top.quantity:
            capped = Min((base.expr, Const(top.quantity)))
            return Parsed(_excess(capped, Const(low.quantity)), top.last)
        return Parsed(_excess(base.expr, Const(low.quantity)), low.last)

    def _base_of_partner(self, i: int, stop: int) -> Expr | None:
        """In "not less than 5% nor more than 10% of the Price", the 5% is of the Price too."""
        if self.low(i) not in {"to", "nor", "and", "-", "–"}:  # noqa: RUF001
            return None
        for k in range(i + 1, min(stop, i + 5)):
            partner = self.by_first.get(k)
            if partner:
                if partner.form != "percent" or self.low(partner.last) != "of":
                    return None
                base = self.term_at(partner.last + 1, stop)
                return base.expr if base else None
            if self.low(k) not in {"not", "no", "more", "less", "than", "up", "to"}:
                return None
        return None

    def _step_aside(self, i: int, stop: int) -> int:
        """Skip what may stand between a share and its base: "20% or more of", "31% [27,012] of"."""
        j = i
        if self.low(j) == "or" and self.low(j + 1) in SIDES | {"more"}:
            j += 2
        elif self.low(j) in {"[", "("}:
            while j < min(stop, i + 8) and self.low(j) not in {"]", ")"}:
                j += 1
            j += 1
        elif self.low(j) in {",", "."}:
            j += 1  # "55 per cent. of the Value"
        return j if j < stop and self.low(j) == "of" else i

    def blank(self, mention: Mention) -> Var:
        """Return the input that stands for a redacted or unfilled figure."""
        shown = self.reader.text[mention.start : mention.end]
        unit = "%" if mention.form in {"percent", "bps"} else mention.currency
        name = f"blank {self._blank_numbers[mention.first]}"
        return Var(name, shown, mention.start, mention.end, "blank", None, unit)

    # ---- periods and units

    def per_at(self, i: int, stop: int) -> tuple[int, str | None]:
        """Return a rate's own period or unit: "per annum", "a year", "per user per month"."""
        end, unit = self._one_per(self._past_mark(i, stop), stop)
        if unit is None:
            return i, None
        if unit not in PERIODS and self.low(end) in UNIT_ENDINGS and end < stop:
            end += 1  # "per unit sold"
        after, second = self._one_per(end, stop)
        if second and self.low(end) in {"per", "/", *ADVERBS} and second != unit:
            return after, f"{unit} per {second}"
        return end, unit

    def _past_mark(self, i: int, stop: int) -> int:
        """Step over what may stand between a figure and its unit: "Rs. 250/- (... only) per"."""
        k = i
        if self.low(k) == "/" and self.low(k + 1) in {"-", "=", "–", "—"}:  # noqa: RUF001
            k += 2
            if self.low(k) == "(":
                close = self._find(k, min(stop, k + 16), {")"})
                k = close + 1 if close else k
        elif self.low(k) == "or" and self.low(k + 1) in {"less", "more"}:
            k += 2
        return k if k < stop and self.low(k) in {"per", "a", "each", "every"} else i

    def _one_per(self, i: int, stop: int) -> tuple[int, str | None]:
        if i >= stop:
            return i, None
        if self.low(i) == "." and self.low(i + 1) == "per" and i + 2 < stop:
            i += 1  # "3.15 per cent. per annum"
        word = self.low(i)
        if word in ADVERBS:
            return i + 1, TIME_UNITS[word]
        if word == "for" and self.low(i + 1) in {"each", "every"}:
            # Only periods: "for each year". What is paid "for each item" is read elsewhere.
            end, unit = self._one_per(i + 1, stop)
            return (end, unit) if unit in PERIODS else (i, None)
        if word not in {"per", "a", "an", "each", "every", "/"} or i + 1 >= stop:
            return i, None
        j = i + 1
        if self.low(j) in PERIOD_FILLERS and j + 1 < stop:
            j += 1
        unit = self.low(j)
        if self.low(j + 1) in {"of", "or"} and (
            self.low(j + 2) in LATENESS or self.says(j + 1, "or", "part")
        ):
            return i, None  # "per day of delay" counts days of delay; it is not a daily rate
        if unit in TIME_UNITS:
            return j + 1, TIME_UNITS[unit]
        counted = word == "per" and unit.isdecimal() and len(unit) <= 6 and j not in self.inside
        if counted and j + 1 < stop and self.tokens[j + 1].kind == "word":
            end = j + 2 + (self.low(j + 2) in {"period", "periods"} and j + 2 < stop)
            return end, f"{unit} {singular(self.low(j + 1))}"  # "per 100 kilograms"
        if word not in {"per", "/"} or self.tokens[j].kind != "word" or j in self.inside:
            return i, None
        joined = unit in {"kilowatt", "megawatt", "man", "person"} and self.low(j + 1) == "-"
        if joined and j + 2 < stop and self.tokens[j + 2].kind == "word":
            return j + 3, f"{unit}-{singular(self.low(j + 2))}"  # "per kilowatt-hour"
        if unit in {"cu", "sq"} and self.low(j + 1) == "." and j + 2 < stop:
            size = {"m": "metre", "ft": "foot", "yd": "yard", "mm": "millimetre"}
            if self.low(j + 2) in size:
                kind = "cubic" if unit == "cu" else "square"
                return j + 3 + (self.low(j + 3) == "."), f"{kind} {size[self.low(j + 2)]}"
        watts = unit in {"kilowatt", "megawatt"} and self.low(j + 1) in {"hour", "hours"}
        if (watts or unit in {"square", "cubic", "metric"}) and j + 1 < stop:
            return j + 2, f"{unit} {singular(self.low(j + 1))}"
        two = j + 1 < stop and self._is_capital(j) and self.tokens[j + 1].kind == "word"
        if two and self._is_capital(j + 1):
            return j + 2, f"{unit} {singular(self.low(j + 1))}"  # "per Ordinary Share"
        counts = self.low(j + 1)
        if (
            unit in UNIT_ADJECTIVES
            and j + 1 < stop
            and self.tokens[j + 1].kind == "word"
            and j + 1 not in self.inside
            and counts not in CLAUSE_WORDS | NAME_ENDS | {"and", "or", "of", "per", "each"}
        ):
            third = self.low(j + 2)
            if (counts == "quarter" and third == "hour") or (
                j + 2 < stop and self._is_capital(j + 1) and self._is_capital(j + 2)
            ):
                return j + 3, f"{unit} {counts} {singular(third)}"  # "per delivered Carbon Unit"
            return j + 2, f"{unit} {singular(counts)}"  # "per arriving passenger"
        ends = j + 2 >= stop or self.low(j + 2) in {".", ",", ";", ")", "that", "which"}
        if (
            word == "per"
            and ends
            and j + 1 < stop
            and self.tokens[j + 1].kind == "word"
            and self.tokens[j + 1].text.islower()
            and self.tokens[j].text.islower()
            and len(counts) > 2
            and not counts.endswith(("ed", "ing", "ly"))
            and counts
            not in CLAUSE_WORDS | NAME_ENDS | NOT_UNITS | UNIT_ENDINGS | {"and", "or", "of", "per"}
        ):
            return j + 2, f"{unit} {singular(counts)}"  # "per apple tree"
        return j + 1, singular(unit)

    def period_at(self, i: int) -> tuple[int, str | None]:
        """Return the unit of a figure that ends just before token ``i``."""
        return self.per_at(i, self._stops[i - 1])

    def _over_time(self, parsed: Parsed, stop: int) -> Parsed:
        """Read "1% of the Fees per day of delay" as a multiple of the days of delay."""
        i = parsed.end
        if self.low(i) == "," and self.low(i + 1) in {"per", "for"}:
            i += 1
        word = self.low(i)
        if word == "for" and self.low(i + 1) in {"each", "every"}:
            j = i + 2
        elif word in {"per", "each", "every"}:
            j = i + 1
        else:
            return parsed
        first = j
        while self.low(j) in PERIOD_FILLERS | {"such"}:
            j += 1
        unit = self.low(j)
        if j >= stop or unit not in {"hour", "day", "week", "month", "quarter", "year", "annum"}:
            return parsed
        period = TIME_UNITS[unit]
        j += 1
        if self.low(j) == "or" and self.low(j + 1) in {"more", "less", "over", "faster"}:
            return parsed  # "a speed limit of 70 kilometres per hour or more"
        if self.low(j) not in AFTER_PERIOD:
            return Parsed(_with_period(parsed.expr, period), j)
        end = j
        while end < min(stop, j + 12) and self.tokens[end].kind == "word":
            if self.low(end) in TIME_STOPS or self.says(end, "or", "a"):
                break
            end += 1
        start, finish = self.tokens[first].start, self.tokens[end - 1].end
        rest = self.reader.text[self.tokens[j].start : finish] if end > j else ""
        rest = rest.split("or part", maxsplit=1)[0].split("or portion", maxsplit=1)[0]
        name = " ".join(f"{period}s {rest}".split())
        text = self.reader.text[start:finish]
        return Parsed(_times(parsed.expr, Var(name, text, start, finish, None, period)), end)

    # ---- greater of, sum of, excess of

    def _comparison(self, i: int) -> tuple[str, int] | None:
        """Read "greater of", "lower rate of": the kind and the position of the first member."""
        word, following = self.low(i), self.low(i + 1)
        if word == "lessor" and following == "of" and self._list_follows(i + 2):
            return "min", i + 2 + (self.low(i + 2) == ":")  # a common slip for "lesser"
        if word not in SIDES:
            return None
        k = i + 1 + (self.low(i + 1) in FIGURE_WORDS)
        if self.low(k) != "of":
            return None
        k += 1
        if self.says(k, "the", "following") and self._list_follows(k + 2):
            k += 2
        if (word in {"maximum", "minimum", "less"} or k > i + 2) and not self._list_follows(k):
            return None
        return ("max" if word in MAX_WORDS else "min"), k + (self.low(k) == ":")

    def _list_follows(self, i: int) -> bool:
        return self._enumerator(i + (self.low(i) == ":")) is not None

    def _combination(self, i: int) -> tuple[str, int] | None:
        word, following = self.low(i), self.low(i + 1)
        if self.says(i - 1, "relative", "to"):
            return None
        if following == "of" and word in {
            "sum",
            "product",
            "excess",
            "quotient",
            "remainder",
            "average",
        }:
            return word, i + 2 + (self.low(i + 2) == ":")
        if word in {"multiplying", "dividing"} and self.low(i - 1) != "without":
            return word, i + 1
        if word == "aggregate" and following == "of" and self._adds_up(i + 2):
            return "sum", i + 2
        if word == "excess" and self.says(i + 1, ",", "if", "any", ",", "of"):
            return "excess", i + 6
        if word == "difference" and following in {"between", "of"}:
            return "difference", i + 2
        if word in {"amount", "extent"}:
            for j in range(i + 1, min(i + 7, len(self.tokens))):
                if self.low(j) == "by" and self.low(j + 1) == "which":
                    return "exceeds", j + 2
                if self.low(j) not in {",", "(", ")", "if", "any"}:
                    break
        return None

    def _adds_up(self, i: int) -> bool:
        """Tell "the aggregate of SONIA and 3%" from "the aggregate of all fees"."""
        if self._list_follows(i):
            return True
        for k in range(i, min(i + 12, len(self.tokens) - 1)):
            if self.low(k) == "and":
                rated = any(self.low(n) in RATE_NAMES for n in range(i, k + 5))
                return rated or k + 1 in self.by_first
            if self.tokens[k].kind == "punct":
                return False
        return False

    def _compare(self, kind: str, i: int, stop: int) -> Parsed | None:
        items, end = self._items(i, stop, apart=True)
        if len(items) < 2:
            return None
        items = _one_measure(_share_base(items))
        if any(_is_share(i) for i in items) and any(_kind(i) == "money" for i in items):
            return None  # "the lesser of $5 and 10%": of what?
        return Parsed(Max(items) if kind == "max" else Min(items), end)

    def _combine(self, kind: str, i: int, stop: int) -> Parsed | None:
        if i >= stop:
            return None
        if kind == "exceeds":
            return self._exceeds(i, stop)
        if kind in {"multiplying", "dividing"}:
            return self._by(kind, i, stop)
        if kind == "excess":
            j = self._find(i, stop, {"over"})
            left = self.sum_at(i, j, listed=True) if j else None
            right = self.term_at(j + 1, stop) if j and left else None
            if left and right and self._is_bare_share(left.expr) and _kind(right.expr) == "?":
                return None  # "in excess of 10% over the amount specified": 110%, not 10% less it
            return Parsed(_excess(left.expr, right.expr), right.end) if left and right else None
        numbered = self._list_follows(i)
        if kind == "average" and not numbered:
            return None  # "the average of the monthly billings" is one input, not a sum to do
        if kind in {"quotient", "remainder"}:
            return self.sum_at(i, stop)
        if kind == "sum" and not numbered:
            whole = self.sum_at(i, stop)
            if whole and (isinstance(whole.expr, Add) or self._single_amount(whole)):
                return whole  # "the sum of A plus B", "the sum of $5,000"
        items, end = self._items(i, stop, joined=True)
        if any(self.says(k, "or", ",", "in", "the", "case") for k in range(i, end)):
            return None  # other members apply in other cases
        if kind == "sum" and self.says(i - 4, "in", "the", "sum", "of"):
            return None  # "bound in the sum of $5, for which we bind ourselves and our heirs"
        if len(items) < 2:
            if kind == "average" or not items or not is_computed(items[0]):
                return None
            return Parsed(items[0], end)
        if kind == "difference" and (len(items) > 2 or _is_share(items[-1])):
            return None
        made: dict[str, Expr] = {"sum": Add(items), "product": Mul(items), "average": Avg(items)}
        return Parsed(made.get(kind) or Sub(items[0], items[1]), end)

    def _by(self, kind: str, i: int, stop: int) -> Parsed | None:
        """Read "multiplying the unit price by the quantity"."""
        middle = [k for k in range(i, min(stop, i + 40)) if self.low(k) == "by"]
        if len(middle) != 1:
            return None  # with two, it is not clear which one splits the parts
        left = self.sum_at(i, middle[0], listed=True)
        right = self.term_at(middle[0] + 1, stop) if left and left.end == middle[0] else None
        if left is None or right is None or _refers_back(left.expr) or _refers_back(right.expr):
            return None
        if kind == "dividing":
            return Parsed(Div(left.expr, right.expr), right.end)
        return Parsed(_times(left.expr, right.expr), right.end)

    def _single_amount(self, parsed: Parsed) -> bool:
        """Tell whether this is one figure with no second member after it."""
        return isinstance(parsed.expr, Const) and self.low(parsed.end) not in {"and", ","}

    def _exceeds(self, i: int, stop: int) -> Parsed | None:
        """Read "the amount by which A exceeds B" and "... A is less than B"."""
        for j in range(i + 1, min(stop - 1, i + 60)):
            word = self.low(j)
            over = word in {"exceed", "exceeds", "exceeded"}
            falls = word in {"below", "under"} or self.says(j, "less", "than")
            if not over and not falls:
                continue
            if over and self.low(j - 1) == "not":
                return None  # "shall not exceed" starts another thought
            k = j
            while self.low(k - 1) in {"is", "are", "falls", "fall", "was"} and k - 1 > i:
                k -= 1
            left = self.sum_at(i, k, listed=True)
            right = self.term_at(j + 1 + self.says(j, "less", "than"), stop)
            right = self._whichever(right, stop) if right else None
            if not left or not right:
                return None
            pair = (left.expr, right.expr) if over else (right.expr, left.expr)
            return Parsed(_excess(*pair), right.end)
        return None

    def _is_bare_share(self, expr: Expr) -> bool:
        return _is_share(expr) or (isinstance(expr, Var) and expr.unit == "%")

    def _find(self, i: int, stop: int, words: set[str]) -> int | None:
        for j in range(i, min(stop, i + 80)):
            if self.low(j) in words:
                return j if j > i else None
        return None

    # ---- lists

    def _enumerator(self, i: int) -> tuple[str, int] | None:
        """Return a list mark such as "(i)", "(a)", "1)": its label and the position after it."""
        if i >= len(self.tokens):
            return None
        if self.low(i) == "(" and self.low(i + 2) == ")":
            label = self.low(i + 1)
            if label in _NUMERALS or (len(label) == 1 and label.isalnum()):
                return label, i + 3
        if self.low(i + 1) == ")" and len(self.low(i)) <= 3 and self.low(i - 1) != "(":
            label = self.low(i)
            if label in _NUMERALS or label in {*"abcdexyz123456"}:
                return label, i + 2
        return None

    def _own_part(self, i: int, stop: int, operators: frozenset[str] = _PLUS | _TIMES_WHOLE) -> int:
        """Return where the last member ends: "the greater of A and B, plus C" adds C to both."""
        depth = 0
        for k in range(i + 1, min(stop, i + 90)):
            depth += (self.low(k) == "(") - (self.low(k) == ")")
            adds = self.low(k) == "," and self.low(k + 1) in operators
            if adds and not depth:
                return k
        return stop

    def _items(
        self, i: int, stop: int, *, apart: bool = False, joined: bool = False
    ) -> tuple[tuple[Expr, ...], int]:
        """Return the members of a list, numbered or joined by commas and "and"/"or".

        ``joined`` means that only "and" separates the members, as in a sum.
        ``apart`` means that ", plus C" after the last member belongs to the whole list.
        """
        first = self._enumerator(i)
        if first:
            return self._numbered(first, stop, apart=apart)
        items: list[Expr] = []
        end, more = i, True
        while i < stop and len(items) < _CHAIN:
            split = self._split(i, stop, joined=joined) if more else None
            last = stop
            if apart or (joined and items):
                last = self._own_part(i, stop, _TIMES_WHOLE | (_PLUS if apart else frozenset()))
            parsed = self.sum_at(i, split or last, listed=split is not None)
            if parsed is None:
                if items:  # a sum or a choice without one of its parts is a wrong answer
                    return (), end
                break
            if split:
                parsed = self._limits(parsed, split)
                self._check_unread(parsed.end, split)
            items.append(parsed.expr)
            end = parsed.end
            alone = joined and isinstance(parsed.expr, Const) and split and split > end + 1
            if split is None or alone:
                break  # in "the sum of $800, in each case ... and ...", nothing is added
            more = self.low(split) == "," and self.low(split + 1) not in {"and", "or"}
            i = split + 1
            while self.low(i) in {"and", "or", ","}:
                i += 1
            mark = self._enumerator(i)
            i = mark[1] if mark else i
        return tuple(items), end

    def _check_unread(self, i: int, stop: int) -> None:
        """Say so when a member contains a figure that no rule used."""
        at = bisect_left(self.firsts, i)
        if at < len(self.firsts) and self.firsts[at] < stop:
            self._note(i - 1, "part_not_read")

    def _numbered(
        self, first: tuple[str, int], stop: int, *, apart: bool = False
    ) -> tuple[tuple[Expr, ...], int]:
        items: list[Expr] = []
        label, i = first
        end = i
        while i < stop:
            following = self._next_mark(label, i, stop)
            limit = self._own_part(i, stop) if apart else stop
            if following:
                limit = following[0]
                while limit - 1 > i and self.low(limit - 1) in {"and", "or", ",", ";", "plus"}:
                    limit -= 1
            parsed = self.sum_at(i, limit, listed=following is not None)
            if parsed is None:
                if items:  # a sum or a choice without one of its parts is a wrong answer
                    return (), end
                break
            if following:
                parsed = self._limits(parsed, limit)
                self._check_unread(parsed.end, limit)
            items.append(parsed.expr)
            end = parsed.end
            if not following:
                break
            label, i = following[1], following[2]
        return tuple(items), end

    def _next_mark(self, label: str, i: int, stop: int) -> tuple[int, str, int] | None:
        wanted = set()
        if label in _NUMERALS and label != _NUMERALS[-1]:
            wanted.add(_NUMERALS[_NUMERALS.index(label) + 1])
        if len(label) == 1 and label not in {"9", "z"} and label != "i":
            wanted.add(chr(ord(label) + 1))
        for j in range(i, min(stop, i + 220)):
            mark = self._enumerator(j) if self.low(j) == "(" or self.low(j + 1) == ")" else None
            if mark and mark[0] in wanted:
                return j, mark[0], mark[1]
        return None

    def _split(self, i: int, stop: int, *, joined: bool = False) -> int | None:
        """Return the comma or "and" that separates two members, not one inside a member."""
        depth, best, rank = 0, None, 9
        for j in range(i + 1, min(stop, i + 120)):
            word = self.low(j)
            depth += (word == "(") - (word == ")")
            if depth < 0 or (word == ";" and best is not None):
                break
            if depth or word not in {"and", "or", ","}:
                continue
            if best is not None and word != "," and self._enumerator(j + 1):
                break  # the mark belongs to a list outside this one
            here = self._starts_member(j)
            if word == ",":
                if here <= 1 and best is None:
                    return j
                continue
            if self.low(j - 1) == "amended" and self.low(j + 1) == "restated":
                continue
            if self.low(j - 1) == "principal" and self.low(j + 1) == "interest":
                continue  # "the payments of principal and interest" are one thing
            if (joined or self.low(i - 2) == "between") and word == "or":
                continue
            if here < rank:
                best, rank = j, here
            if here == 0:
                break
        return best

    def _starts_member(self, j: int) -> int:
        """Say how surely a new member starts after token ``j``. 0 is certain."""
        k = j + 1
        while self.low(k) == "," or self.low(k) in ARTICLES:
            k += 1
        if k in self.by_first or self._comparison(k) or self._combination(k):
            return 0
        if self._enumerator(j + 1):
            return 0
        if self.low(j + 1) in ARTICLES | {"such", "all", "that", "its"}:
            return 1
        if self.low(j + 1) in PARTICIPLES:
            return 3
        after = {self.low(n) for n in range(j + 2, j + 7)}
        name = j + 1 < len(self.tokens) and self._is_capital(j + 1)
        return 1 if name and after & {",", "and", "or"} else 2

    # ---- noun phrases

    def noun_at(self, i: int, stop: int, *, listed: bool, share: bool = False) -> Parsed | None:
        """Return a named input.

        ``listed`` means the end is already known, so "and" and verbs may belong to it. ``share``
        means a percentage is taken of it, so "assets or earnings" is one input.
        """
        begin = i
        while i < stop and (self.low(i) in LEADING or (i > begin and self.low(i) == "then")):
            if self.low(i + 1) in INNER_MARKS:
                break  # "the then-value"
            if self.tokens[i].text == "Total" and i + 1 < stop and self._is_capital(i + 1):
                break  # "Total Assets" is a name
            if self.tokens[i].text == "A" and self.low(i + 1) in {",", "and", "or", "exceeds"}:
                break  # a name too: "the lesser of A and B"
            i += 1
        if self.says(i, "rate", "of") and i + 2 < stop and self.low(i + 2) != "interest":
            i += 2  # "the rate of LIBOR"
        hyphened = self.low(i + 1) in INNER_MARKS  # "the then-value"
        if self.low(i) in NOT_NOUNS or self._is_period(i) or i in self.by_first:
            return None  # "sixty (60) days" is a period, not an input
        if self.low(i) in CLAUSE_WORDS and not hyphened:
            return None
        end, name_end = self._noun_end(i, stop, listed=listed, share=share)
        stated = self._stated_value(i, end, stop)
        if stated:
            return stated
        while end > i + 1 and self.low(end - 1) in ARTICLES | {
            "and",
            "or",
            ",",
            ".",
            "to",
            "of",
            "at",
        }:
            end -= 1
        if name_end and self.low(name_end) == "in" and self.low(name_end - 1) in RISES:
            name_end = None  # "increase in CPI" says little without its second half
        bare = name_end == i + 1 and self.low(i) in BARE_WORDS
        if bare and self.low(i + 1) not in {",", "(", "as", "in", "for"}:
            name_end = None  # "a rate determined by the Agent" needs all of its words
        name_end = min(name_end or end, end, i + 14)
        while name_end > i + 1 and self.low(name_end - 1) in _LOOSE_ENDS:
            name_end -= 1
        if self.low(name_end - 1) in QUOTES and name_end > i + 1:
            opened = any(self.low(k) in QUOTES for k in range(i, name_end - 1))
            name_end -= not opened
        if name_end <= i:
            if begin == i or self.low(i - 1) not in POINTERS:
                return None
            i, name_end = begin, i
            end = max(end, name_end)
        if self.low(i) in {"following", "further", "first", "fraction"}:
            return None
        owed = self.low(i + 1) in {"paid", "payable", "due", "received", "owed"}
        if (
            self.low(i) == "sum"
            and not owed
            and self.low(i + 2) not in ARTICLES | {"all", "any", "such"}
        ):
            return None  # "the sum of the present values of ..." is one input
        if self.low(i) == "excess" and self.low(i + 1) in {"of", "over", "", ",", "."}:
            return None
        var = self._var(begin, i, name_end, end)
        return Parsed(var, end) if var else None

    def _one_base(self, j: int, i: int) -> bool:
        """Tell whether "and", "or" or "," joins two words for one thing, as in "stock or units"."""
        before = {self.low(k) for k in range(max(i, j - 3), j)}
        adjective = self.low(j - 1) in JOINED_ADJECTIVES
        if not adjective and not before & SHARED_WORDS:
            return False
        reach = 9 if self.low(j) == "," else 5
        for k in range(j + 1, min(len(self.tokens), j + reach)):
            word = self.low(k)
            if k in self.by_first or word in CLAUSE_WORDS or self.tokens[k].kind == "punct":
                return False
            if word in ARTICLES | OWNERS and self.low(j) != ",":
                return False
            if self.low(j) == ",":
                if word == "or" and before & SHARED_WORDS:
                    return self._one_base(k, j + 1)
            elif word in SHARED_WORDS:
                return self._operator(k + 1) is None
        return False

    def _noun_end(self, i: int, stop: int, *, listed: bool, share: bool) -> tuple[int, int | None]:
        """Return where the phrase ends, and where its short name ends if that is earlier."""
        name_end: int | None = None
        j, depth = i, 0
        while j < min(stop, i + 90):
            word = self.low(j)
            if word == "(":
                limits = self._limit_at(j, j + 12) or self._zero_floor(j, stop)
                if self._is_definition(j) or limits:
                    break
                depth += 1
                apart = self.tokens[j - 1].end != self.tokens[j].start  # not "401(k)"
                if name_end is None and j > i and apart:
                    name_end = j
            elif word == ")":
                depth -= 1
                if depth < 0:
                    break
            elif depth == 0:
                adjectives = self.low(j - 1) in JOINED_ADJECTIVES and word == "and"
                joins = (share or adjectives) and word in {"and", "or", ","} and j > i
                joins = joins and self._one_base(j, i)
                if not joins and self._ends_noun(j, i, listed=listed):
                    break
                applies = word == "applicable" and self.low(j + 1) == "to"
                ends = word in NAME_ENDS and self.low(j - 1) not in INNER_MARKS
                if ends and self.low(j + 1) in REFERENCES and self._says_little(i, j):
                    ends = False  # "the amounts stated in Articles 4 and 5"
                cuts = applies or ends or (word == "," and not joins)
                if cuts and name_end is None and j > i and word not in NAME_KEEPS:
                    name_end = j
            j += 1
        return j, name_end

    def _says_little(self, i: int, j: int) -> bool:
        """Tell whether a phrase such as "amount stated" needs the place where it is stated."""
        empty = BARE_WORDS | {"stated", "set", "out", "specified", "shown", "listed", "given"}
        return all(self.low(k) in empty for k in range(i, j))

    def _is_capital(self, i: int) -> bool:
        return self.tokens[i].text[0].isupper()

    def _is_definition(self, j: int) -> bool:
        """Tell whether this bracket starts a definition: ``(the "Basket")``."""
        return any(self.low(k) in QUOTES for k in range(j + 1, j + 4))

    def _stated_value(self, i: int, end: int, stop: int) -> Parsed | None:
        """Read "the Applicable Margin of 325 basis points" and "VAT at the rate of 20%"."""
        k = end
        if self.low(k) == "at" or self.low(k - 1) == "at":
            k += self.low(k) == "at"
            k += 3 * self.says(k, "the", "rate", "of") + 2 * self.says(k, "a", "rate")
            names = {self.low(n) for n in range(i, end)}
            k += self.low(k) == "of"
            if not names & TAX_NAMES:
                return None
        elif self.low(k - 1) != "of" or self.low(k - 2) in {"excess", "share", "percentage"}:
            return None
        mention = self.by_first.get(k)
        if mention is None or k >= stop or mention.form not in {"percent", "bps", "money"}:
            return None
        phrase = {self.low(n) for n in range(i, end)}
        if self.low(i) == "interest" and self.low(i + 1) != "rate":
            return None  # "$500 plus interest accruing at a rate of 5%" adds the interest
        if end - i > 10 or phrase & {"and", "as", "(", ",", "or"}:
            return None  # too much stands between for the figure to be the value of all of it
        if phrase & {"annual", "yearly", "annum"} and mention.form != "money" and mention.quantity:
            yearly = Const(replace(mention.quantity, per="year"))
            return Parsed(yearly, self.per_at(mention.last, stop)[0])
        if mention.range_end or (mention.quantity and not mention.quantity.value):
            return None  # "Net Sales of $0 to $1,000,000" is a band
        return self._quantity(mention, stop, listed=False)

    def _var(self, begin: int, i: int, name_end: int, end: int) -> Var | None:
        words = [t for t in self.tokens[i:name_end] if t.kind in {"word", "num"}]
        if self.tokens[name_end - 1].text == "-":
            return None  # "8% of the remain-", cut at the edge of a column
        if not words or all(t.kind == "num" for t in words):
            return None
        counted = self.reader.number_at(i)
        if counted and counted.scaled:
            return None  # "10% of the 7.5 million patients" is a head count
        if self.low(i) in {"minimum", "maximum"} and self.low(i + 1) == "of":
            return None
        opens = self.low(i) in NAME_OPENERS and self.low(i + 1) not in {"the", "in", "to", "for"}
        opens = opens or self.low(i + 1) in INNER_MARKS
        if self.low(i) in NAME_ENDS | CLAUSE_WORDS and not opens:
            return None
        if self.tokens[i].kind == "punct" and self.low(i) not in QUOTES | {"["}:
            return None
        text = self.reader.text
        name = " ".join(text[self.tokens[i].start : self.tokens[name_end - 1].end].split())
        if sum(name.count(q) for q in '"“”') % 2:
            name = name.translate(str.maketrans("", "", '"“”'))  # one half of a pair
        lows = {t.low for t in words}
        hint = None
        if any(self.low(k) in POINTERS for k in range(begin, i + 1)):
            hint = "anaphor"
        if lows & RATE_NAMES or ("interest" in lows and lows & LEGAL_LIMITS):
            hint = "rate"
        elif lows & PERCENTAGE_NAMES:
            hint = "percentage"
        if len(words) == 1 and words[0].low.endswith(THEN_AFTER):
            return None  # "the Company's 15% contribution"
        first = self.low(i)
        start, finish = self.tokens[begin].start, self.tokens[end - 1].end
        return Var(
            name,
            text[start:finish],
            start,
            finish,
            hint,
            _counted(words),
            None,
            TIME_UNITS[first] if first in PERIOD_ADJECTIVES else None,
        )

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
        if word in {";", ":"} or (j in self.by_first and self.low(j - 1) != "["):
            return True
        if self._operator(j) is not None or self._limit_at(j, j + 12):
            return True
        if word == "in" and following == "excess":
            described = self.low(j - 1) in {"is", "are"} and self._relative_before(j, i)
            return not described or j + 3 in self.by_first
        if word in {"over", "above", "exceeding", "below"} and j + 1 in self.by_first:
            return True
        if word in {"for", "per"} and following in {"each", "every", *TIME_UNITS}:
            return True
        if word == "per" and following in PERIOD_FILLERS and self.low(j + 2) in TIME_UNITS:
            return True
        if word in {"each", "every"} and following in TIME_UNITS:
            return True
        if word == "provided" and following == "that":
            return True
        if word in {"no", "not"} and following in {"later", "earlier"}:
            return True  # "half of the cost no later than 30 June"
        if token.kind == "num" and self.reader.numbers_a_line(j):
            return True
        if listed:
            return False
        if word == ",":
            return True
        if word in {"and", "or", "but"} and following in {"unpaid", *PARTICIPLES}:
            return False
        if word in {"and", "or"}:
            return True
        if token.kind == "punct" and word not in NOUN_MARKS:
            return True
        if word == "." and self._closes_sentence(j):
            return True
        if j > i and word in CLAUSE_WORDS:
            if word == "payable" and (
                self.low(j - 1) in {"or", "and", "amounts"}
                or following in {"in", "during", "under", "by", "for", "to", ",", "."}
            ):
                return False
            if word == "then" and self.low(j - 1).endswith(THEN_AFTER):
                return False
            return not (word in RELATIVE_VERBS and self._relative_before(j, i))
        return word == "up" and following == "to"

    def _closes_sentence(self, j: int) -> bool:
        if j + 1 >= len(self.tokens) or self.tokens[j].end != self.tokens[j + 1].start:
            return True
        return self.tokens[j + 1].sentence != self.tokens[j].sentence

    def _relative_before(self, j: int, i: int) -> bool:
        """Read "the shares that are outstanding": the verb belongs to the noun phrase."""
        return any(self.low(k) in {"that", "which", "who"} for k in range(max(i, j - 6), j))

    # ---- wording after a formula

    def _whichever(self, parsed: Parsed, stop: int) -> Parsed:
        """Read "A or B, whichever is less", "A or, if greater, B" and "A or B if higher"."""
        i = parsed.end
        if self.low(i) == "on" and (applied := self.noun_at(i + 1, stop, listed=False)):
            i = applied.end  # "1% per month on the amount due, or ..."
        if self.says(i, "in", "the", "aggregate"):
            i += 3
        i += self.low(i) == ","
        if self.low(i) not in {"or", "and"} or i + 1 >= stop:
            return parsed
        k = i + 1 + (self.low(i + 1) == ",")
        if self.low(k) == "such" and self.low(k + 1) in SIDES:
            return self._such_lesser(parsed, k + 1, stop)
        if self.low(k) == "if" and self.low(k + 1) in SIDES:
            other = self.sum_at(k + 2 + (self.low(k + 2) == ","), stop)
            return self._pick(parsed, other, k + 1, other.end) if other else parsed
        other = self.sum_at(i + 1, stop)
        if other is None:
            return parsed
        j = other.end + (self.low(other.end) == ",")
        if self.low(j) == "if" and self.low(j + 1) in SIDES:
            return self._pick(parsed, other, j + 1, j + 2)
        if self.low(j) == "whichever":
            for k in range(j + 1, min(stop, j + 6)):
                if self.low(k) in SIDES:
                    return self._pick(parsed, other, k, k + 1)
        return parsed

    def _such_lesser(self, parsed: Parsed, i: int, stop: int) -> Parsed:
        """Read "$5,000 or such lesser amount as shall equal the unpaid balance"."""
        k = i + 1 + (self.low(i + 1) in FIGURE_WORDS)
        k += self.low(k) == "as"
        while self.low(k) in {"shall", "may", "will", "is", "be"}:
            k += 1
        if self.low(k) in {"equal", "equals"}:
            k += 1 + (self.low(k + 1) == "to")
            other = self.sum_at(k, self._own_part(k, stop)) if k < stop else None
            if other:
                return self._pick(parsed, other, i, other.end)
        return parsed

    def _pick(self, a: Parsed, b: Parsed, side: int, end: int) -> Parsed:
        items = _one_measure(_share_base((a.expr, b.expr)))
        return Parsed(Max(items) if self.low(side) in MAX_WORDS else Min(items), end)

    def _limits(self, parsed: Parsed, stop: int) -> Parsed:
        """Apply caps and floors that follow: ", up to 10%", "but not less than $500"."""
        rate = isinstance(parsed.expr, Var) and parsed.expr.hint == "rate"
        flat = isinstance(parsed.expr, Const) and parsed.expr.quantity.per is None
        if flat or (isinstance(parsed.expr, Var) and not rate):
            return parsed
        for _ in range(3):
            zero = self._zero_floor(parsed.end, stop) if rate else None
            if zero:
                parsed = Parsed(Max((parsed.expr, Const(replace(ZERO, form="percent")))), zero)
                continue
            limit = self._limit_at(parsed.end, stop)
            if limit is None:
                break
            bound = self.term_at(limit[1], stop)
            if bound is None or (isinstance(bound.expr, Var) and bound.expr.hint != "blank"):
                break
            end = bound.end
            if self.says(end, "in", "the", "aggregate"):
                end += 3
            if self.low(end) in FLOOR_NOUNS | CAP_NOUNS:
                end += 1
            if self.low(parsed.end) == "(":
                if self.low(end) != ")":
                    break
                end += 1
            pair = _share_base((parsed.expr, bound.expr))
            if _clash(*pair):
                break
            pair = _one_measure((_count_periods(pair[0], pair[1]), pair[1]))
            parsed = Parsed(Min(pair) if limit[0] == "cap" else Max(pair), end)
        return parsed

    def _named_rate_floor(self, parsed: Parsed, stop: int) -> Parsed:
        """Apply "..., provided that EURIBOR shall not be less than zero" to that rate alone."""
        i = parsed.end + (self.low(parsed.end) == ",")
        if not self.says(i, "provided", "that"):
            return parsed
        rates = [n for n in walk(parsed.expr) if isinstance(n, Var) and n.hint == "rate"]
        names = {normal_name(n.name): n for n in rates}
        subject = self.noun_at(i + 2, stop, listed=False)
        if subject is None or not isinstance(subject.expr, Var):
            return parsed
        rate = names.get(normal_name(subject.expr.name))
        if rate is None:
            return parsed
        found = self._floor_after(subject.end, min(stop, subject.end + 14))
        if found is None:
            return parsed
        return Parsed(swap(parsed.expr, rate, Max((rate, Const(found[0])))), found[1])

    def _floor_after(self, i: int, stop: int) -> tuple[Quantity, int] | None:
        """Read "shall not be less than 1%" and "shall be deemed to be zero if negative"."""
        words = [self.low(k) for k in range(i, stop)]
        if "zero" in words and {"less", "negative", "below"} & set(words):
            end = i + words.index("zero") + 1
            return replace(ZERO, form="percent"), end + 2 * (self.low(end) == "if")
        for k in range(i, stop):
            mention = self.by_first.get(k)
            if mention:
                negative = {"not", "no"} & set(words[: k - i])
                ok = negative and self.says(k - 2, "less", "than") and mention.form == "percent"
                return (mention.quantity, mention.last) if ok and mention.quantity else None
        return None

    def _zero_floor(self, i: int, stop: int) -> int | None:
        """Read "EURIBOR (which shall be deemed to be zero if negative)"."""
        if self.low(i) != "(":
            return None
        words: set[str] = set()
        for k in range(i + 1, min(stop, i + 25)):
            if self.low(k) == ")":
                found = "zero" in words and words & {"negative", "less", "below"}
                return k + 1 if found else None
            words.add(self.low(k))
        return None

    def _limit_at(self, i: int, stop: int) -> tuple[str, int] | None:
        """Return the kind of limit that starts at ``i`` and where its amount begins."""
        comma = self.low(i) in {",", "("}
        k = i + comma
        for _ in range(8):
            if self.low(k) == "no" and self.low(k + 1) in {"event", "case"}:
                if self.says(k + 2, "less", "than"):
                    return "floor", k + 4
                if self.says(k + 2, "more", "than"):
                    return "cap", k + 4
                k += 2
            elif self.low(k) in LIMIT_LEADS or (self.low(k) == "," and k > i):
                k += 1
            else:
                break
        for kind, leads in (("cap", CAP_LEADS), ("floor", FLOOR_LEADS)):
            for words in leads:
                if self.says(k, *words):
                    end = self._skip_limit_noun(k + len(words))
                    return (kind, end) if end < min(stop, len(self.tokens)) else None
        for words in LIMIT_OPENERS:
            begin = k - 1 if words == ("and",) and self.low(k - 1) == "and" else k
            if self.says(begin, *words):
                named = self._named_limit(begin + len(words), stop)
                if named:
                    return named
        if comma and self.says(k, "up", "to") and k + 2 in self.by_first:
            return "cap", k + 2
        return None

    def _skip_limit_noun(self, i: int) -> int:
        """Step over "a maximum of" in "not to exceed a maximum of $5,000"."""
        k = i
        while self.low(k) in ARTICLES | CAP_NOUNS | FLOOR_NOUNS | LIMIT_FILLERS:
            k += 1
        return k + 1 if k > i and self.low(k) == "of" else i

    def _named_limit(self, i: int, stop: int) -> tuple[str, int] | None:
        """Read "a maximum aggregate amount of $5" and "a 1.00% floor"."""
        k, kind = i, None
        while k < min(stop, i + 7):
            word = self.low(k)
            if word in CAP_NOUNS:
                kind = "cap"
            elif word in FLOOR_NOUNS:
                kind = "floor"
            elif word not in ARTICLES | LIMIT_FILLERS:
                break
            k += 1
        if kind:
            k += self.low(k) in {"of", "equal"}
            k += self.low(k) == "to"
            return (kind, k) if k < stop else None
        mention = self.by_first.get(k)
        after = self.low(mention.last) if mention else ""
        if after in FLOOR_NOUNS | CAP_NOUNS:
            return ("floor" if after in FLOOR_NOUNS else "cap"), k
        return None

    def threshold_at(self, i: int, unit: str | None = None) -> tuple[Quantity, int] | None:
        """Return a tier limit: money for a percentage, or a count such as "400,000 accesses"."""
        while self.low(i) in THRESHOLD_FILLERS:
            i += 1
        mention = self.by_first.get(i)
        if mention:
            ok = mention.form == "money" and mention.quantity
            return (mention.quantity, mention.last) if ok and mention.quantity else None
        number = self.reader.number_at(i)
        if number is None or number.end >= len(self.tokens):
            return None
        end = number.end
        if self.low(end) == "(" and self.low(end + 2) == ")":
            end += 3
        if end >= len(self.tokens) or self.tokens[end].kind != "word":
            return None
        same = unit is not None and singular(self.low(end)) == unit
        return (Quantity(number.value), end + 1) if same or number.value >= 10 else None


# ---------------------------------------------------------------------------------------- helpers


def _is_actor(expr: Expr) -> bool:
    """Tell whether "increased by X" names who does it rather than how much."""
    if not isinstance(expr, Var) or expr.hint or expr.counts:
        return False
    words = set(normal_name(expr.name).split())
    return not words & (MONEY_WORDS | COMPOUND_HEADS | {"excess", "difference", "shortfall"})


def _participle(word: str) -> bool:
    return word in PARTICIPLES or (word.endswith("ed") and len(word) > 4)


def _join(sign: str, left: Expr, right: Expr) -> Expr:
    if sign == "+":
        return Add((*(left.items if isinstance(left, Add) else (left,)), right))
    if sign == "-":
        return Sub(left, right)
    return _times(left, right) if sign == "*" else Div(left, right)


def _refers_back(expr: Expr) -> bool:
    """Tell whether this is only "the result" or "such amount", worked out in another place."""
    names = normal_name(expr.name).split() if isinstance(expr, Var) and not expr.hint else ["x"]
    return not names or (len(names) == 1 and names[0] in BACK_WORDS)


def _times(left: Expr, right: Expr) -> Expr:
    items = (*left.items,) if isinstance(left, Mul) else (left,)
    items += (*right.items,) if isinstance(right, Mul) else (right,)
    return Mul(items)


def _excess(left: Expr, right: Expr) -> Expr:
    return Max((Const(ZERO), Sub(left, right)))


def _starts_with_value(expr: Expr) -> bool:
    """Tell "the Rent plus 5%" from "the additional services plus 5%"."""
    left = expr
    while isinstance(left, Add | Sub):
        left = left.items[0] if isinstance(left, Add) else left.left
    if left is expr or not isinstance(left, Var) or left.hint or left.counts:
        return True
    ordered = normal_name(left.name).split()
    words = set(ordered)
    if ordered and {ordered[0], ordered[-1]} & NOT_VALUES:
        return False  # "the Retirement Date shall be reduced by 2%"
    return left.name[:1].isupper() or bool(words & VALUE_WORDS)


def _tell_apart(expr: Expr) -> Expr | None:
    """Give two different inputs with one short name their full names, or give up."""
    named: dict[str, Var] = {}
    for node in tuple(walk(expr)):
        if not isinstance(node, Var):
            continue
        other = named.setdefault(normal_name(node.name), node)
        if normal_name(other.text or other.name) == normal_name(node.text or node.name):
            continue
        if normal_name(other.text) in normal_name(node.text) or node.hint == "anaphor":
            continue
        full = {v: replace(v, name=" ".join(v.text.split())[:160]) for v in (other, node)}
        if any(not v.text or full[v].name == v.name for v in full):
            continue
        for old, new in full.items():
            expr = swap(expr, old, new)
    if isinstance(expr, Sub) and expr.left == expr.right:
        return None
    return expr


def _is_date(expr: Expr) -> bool:
    """Tell whether an input is only a point in time: "the previous year"."""
    words = expr.name.casefold().split() if isinstance(expr, Var) else []
    return words[:1] in (["previous"], ["preceding"], ["prior"], ["last"]) and words[-1] in {
        "year",
        "month",
        "quarter",
        "week",
    }


def _is_count(expr: Expr) -> bool:
    """Tell whether a calculation only counts: "the number of copies printed less ..."."""
    nodes = list(walk(expr))
    named = [n for n in nodes if isinstance(n, Var)]
    if not isinstance(expr, Sub | Add) or any(isinstance(n, Const) for n in nodes):
        return False
    return bool(named) and all(n.name.casefold().startswith("number of") for n in named)


def _is_about_money(expr: Expr) -> bool:
    """Keep "gross revenue less credits", drop "the Product, less the following deductions"."""
    nodes = list(walk(expr))
    if any(isinstance(n, Const) and n.quantity.value for n in nodes):
        return True
    named = [n for n in nodes if isinstance(n, Var)]
    if any(n.hint == "blank" for n in named):
        return True
    if isinstance(expr, Add):
        # "the audit plus applicable interest" lists what is owed without fixing any of it, but
        # "the Terpene Cost plus the Margin" adds two defined amounts.
        money = all(
            n.name[:1].isupper() or MONEY_WORDS & set(normal_name(n.name).split()) for n in named
        )
        return money or any(n.hint in {"rate", "percentage"} for n in named)
    enough = any if isinstance(expr, Mul | Max | Min) else all
    if all(n.name[:1].isupper() for n in named):
        enough = any  # "the Purchase Price less the Lender Contribution"
    counted = not isinstance(expr, Max | Min)  # "the greater of the orders and the units"
    return enough(
        n.hint in {"rate", "percentage"}
        or (counted and n.counts is not None)
        or bool(MONEY_WORDS & set(normal_name(n.name).split()))
        for n in named
    )


def _share_base(items: tuple[Expr, ...]) -> tuple[Expr, ...]:
    """In "1% of the Fees, up to 10%", the 10% is of the Fees too."""
    for item in items:
        if isinstance(item, Mul) and _is_share(item.items[0]) and len(item.items) > 1:
            base = item.items[1]
            return tuple(
                Mul((i, base))
                if isinstance(i, Const) and _is_share(i) and not i.quantity.per
                else i
                for i in items
            )
    return items


def _is_share(expr: Expr) -> bool:
    return isinstance(expr, Const) and expr.quantity.form == "percent"


def _unit_priced(expr: Expr) -> bool:
    """Tell whether this is a price for one of something, such as $0.35 per unit."""
    if not isinstance(expr, Const) or not expr.quantity.currency or not expr.quantity.per:
        return False
    return expr.quantity.per not in PERIODS and " per " not in expr.quantity.per


def _one_measure(items: tuple[Expr, ...]) -> tuple[Expr, ...]:
    """In "the greater of 6% of Net Sales and $0.35 per unit", count the units."""
    if all(_unit_priced(i) or isinstance(i, Var) for i in items):
        return items
    inputs = [n for i in items for n in walk(i) if isinstance(n, Var)]
    if any({"per", "price", "cost", "value"} & set(normal_name(n.name).split()) for n in inputs):
        return items  # the others may well be per unit too: "80% of the price per share"
    return tuple(_times(i, _number_of(i)) if _unit_priced(i) else i for i in items)


def _number_of(expr: Expr) -> Var:
    per = expr.quantity.per if isinstance(expr, Const) else None
    return Var(f"number of {_plural(per or 'unit')}", counts=per)


def _count_periods(expr: Expr, limit: Expr) -> Expr:
    """In "$500 per day up to a maximum of $10,000", count the days so that the cap can bite."""
    if any(isinstance(n, Const) and n.quantity.per for n in walk(limit)):
        return expr
    lead = expr.items[0] if isinstance(expr, Mul) else expr
    if not isinstance(lead, Const) or lead.quantity.per not in PERIODS:
        return expr
    if not lead.quantity.currency and not isinstance(expr, Mul):
        return expr  # a plain interest rate with a plain ceiling
    if any(isinstance(n, Var) and n.counts for n in walk(expr)):
        return expr
    return _times(expr, _number_of(lead))


def _clash(a: Expr, b: Expr) -> bool:
    """Tell whether this would compare a rate with a sum of money."""
    kinds = {_kind(a), _kind(b)}
    return len(kinds) == 2 and "?" not in kinds


def _kind(expr: Expr) -> str:
    """Money, a rate, or unknown because an input decides it."""
    nodes = list(walk(expr))
    if any(isinstance(n, Const) and n.quantity.currency for n in nodes):
        return "money"
    if any(isinstance(n, Var) and n.hint not in {"rate", "percentage"} for n in nodes):
        return "?"
    return "rate"


def _with_period(expr: Expr, per: str) -> Expr:
    lead = expr.items[0] if isinstance(expr, Mul) else expr
    if not isinstance(lead, Const) or lead.quantity.per:
        return expr
    dated = Const(replace(lead.quantity, per=per))
    return Mul((dated, *expr.items[1:])) if isinstance(expr, Mul) else dated


def singular(word: str) -> str:
    """Return "ton" for "tons"."""
    if word.endswith("ies"):
        return f"{word[:-3]}y"
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us")) else word


def _plural(word: str) -> str:
    return f"{word}es" if word.endswith(("s", "x", "ch", "sh")) else f"{word}s"


def _counted(words: Sequence[Token]) -> str | None:
    """Return what "the remaining number of months" counts."""
    for k, token in enumerate(words[:-1]):
        if token.low == "number" and words[k + 1].low == "of":
            nouns = [w for w in words[k + 2 :] if w.low not in LEADING | PERIOD_FILLERS | {"call"}]
            return singular(nouns[0].low) if nouns else None
    return None
