# ruff: noqa: RUF001 - contracts use curly quotes and long dashes, so the word lists do too
"""Payment schedules: stated instalments and lists of payments with their own dates or triggers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext

from .expr import CONTEXT, Const, Div, Expr, Quantity
from .formulas import Formula, FormulaReader
from .read import Mention, Reader
from .words import word_set

__all__ = ["Payment", "PaymentSchedule", "ScheduleReader"]


@dataclass(frozen=True, slots=True)
class Payment:
    """One line of a schedule. ``count`` is above one for equal instalments."""

    amount: Expr | None
    """``None`` when the text gives a number of payments but no amount."""
    count: int = 1
    frequency: str | None = None
    due: str | None = None
    """The date or event, in the document's own words."""
    start: int = 0
    end: int = 0


@dataclass(frozen=True, slots=True)
class PaymentSchedule:
    """Payments that belong together.

    ``stated_total`` is what the text says they add up to. When the lines come to something else,
    ``issues`` contains ``total_differs``.
    """

    payments: tuple[Payment, ...]
    stated_total: Quantity | None = None
    issues: tuple[str, ...] = ()

    @property
    def number_of_payments(self) -> int:
        """How many payments fall due in all."""
        return sum(p.count for p in self.payments)

    def total(self) -> Quantity | None:
        """Return the sum of all payments, or ``None`` if one is unknown or currencies differ.

        Bare percentages add up to a percentage.
        """
        amounts = [
            (p.amount.quantity, p.count) for p in self.payments if isinstance(p.amount, Const)
        ]
        if len(amounts) != len(self.payments) or len({q.currency for q, _ in amounts}) != 1:
            return None
        with localcontext(CONTEXT):
            value = sum((q.value * n for q, n in amounts), Decimal(0))
        return replace(amounts[0][0], value=value, per=None)


@dataclass(frozen=True, slots=True)
class Found:
    """A schedule and the token range it covers."""

    first: int
    last: int
    schedule: PaymentSchedule


_INSTALMENTS = word_set("installment installments instalment instalments payment payments")
_FREQUENCIES = {
    "monthly": "month",
    "quarterly": "quarter",
    "annual": "year",
    "yearly": "year",
    "weekly": "week",
    "semiannual": "half-year",
    "semi-annual": "half-year",
    "semi-monthly": "half-month",
    "semimonthly": "half-month",
    "biannual": "half-year",
    "annually": "year",
}
_HALVES = {"annual": "half-year", "annually": "half-year", "monthly": "half-month"}
_BETWEEN = word_set("equal consecutive successive substantially semi bi - ,")
_BETWEEN |= frozenset(_FREQUENCIES)
_DUE = word_set(
    "upon on within at by when following after prior before due no not beginning commencing "
    "starting payable thirty sixty ninety promptly immediately"
)
_ENDS = frozenset({";", "(", ")"})
_LINK_LIMIT = 45


class ScheduleReader:
    """Finds the payment schedules in one document."""

    def __init__(
        self,
        reader: Reader,
        mentions: Sequence[Mention],
        grammar: FormulaReader,
        formulas: Sequence[Formula],
    ) -> None:
        self.grammar = grammar
        skip = {k for f in formulas for k in range(f.first, f.last)}
        self.shares = self._shares(mentions, formulas)
        self.reader = reader
        self.tokens = reader.tokens
        self.low = reader.low
        self.money = [
            m for m in mentions if m.form == "money" and m.first not in skip and not m.range_end
        ]
        self.by_first = {m.first: m for m in self.money}
        self.starts = {m.first for m in self.money} | {m.first for m, _ in self.shares}
        self.by_last = {m.last: m for m in self.money}

    def _shares(
        self, mentions: Sequence[Mention], formulas: Sequence[Formula]
    ) -> list[tuple[Mention, Expr]]:
        """Return each percentage with the formula it opens: "30% of the Price"."""
        opened = {f.first: f.expr for f in formulas}
        within = [False] * (len(self.grammar.tokens) + 1)
        for f in formulas:
            within[f.first + 1 : f.last] = [True] * (f.last - f.first - 1)
        return [
            (m, opened.get(m.first, Const(m.quantity)))
            for m in mentions
            if m.form == "percent" and m.quantity and not m.range_end and not within[m.first]
        ]

    def schedules(self) -> list[Found]:
        """Return every schedule, in order and without overlaps."""
        found = self._instalments()
        taken = [(f.first, f.last) for f in found]
        found += [f for f in self._lists() if not any(a < f.last and f.first < b for a, b in taken)]
        return sorted(found, key=lambda f: f.first)

    # ---- "in eight equal monthly instalments of $5,000 each"

    def _instalments(self) -> list[Found]:
        found: list[Found] = []
        for i, token in enumerate(self.tokens):
            if token.low not in _INSTALMENTS or (found and i < found[-1].last):
                continue
            made = self._instalment_at(i)
            if made:
                found.append(made)
        return found

    def _instalment_at(self, i: int) -> Found | None:
        k, frequency = i - 1, None
        while k >= 0 and self.low(k) in _BETWEEN:
            frequency = frequency or self._frequency(k)
            k -= 1
            if self.low(k) == "-" and self.low(k + 1) == "-":
                return None  # a page number and a ruled line, not a count
        count, first = self._count_ending(k)
        is_instalment = "stal" in self.low(i)
        plain = all(
            self.low(j) in {"-", ","} for j in range(k + 1, i)
        )  # "two payments" on its own is too weak a sign
        if count is None or not 2 <= count <= 1200 or (plain and not is_instalment):
            return None
        sentence = self.tokens[i].sentence
        last, issues = i + 1, []
        amount: Expr | None = None
        total = self._total_before(first, sentence)
        j = i + 1
        while j < i + 6 and self.low(j) in {"of", "each", "in", "the", "amount", "equal", "to"}:
            j += 1
        each = self.by_first.get(j)
        if each and each.quantity:
            amount, last = Const(each.quantity), each.last
        elif each:
            amount, last = self.grammar.blank(each), each.last
        elif total and total.quantity:
            amount = Div(Const(total.quantity), Const(Quantity(Decimal(count))))
        if self.low(last) == "each":
            last += 1
        when = last
        while when < last + 4 and self.low(when) in {"to", "be", "made", "payable", "paid", "due"}:
            when += 1
        if frequency is None and (said := self._frequency(when)):
            frequency, last = said, when + 1  # "eight equal payments to be made quarterly"
        due, end = self._due_after(last, sentence)
        payment = Payment(
            amount,
            count,
            frequency,
            due,
            self.tokens[first].start,
            self.tokens[end - 1].end,
        )
        stated = total.quantity if total else None
        if stated and each and each.quantity:
            gap = abs(each.quantity.value * count - stated.value)
            if each.quantity.currency != stated.currency:
                issues.append("currencies_differ")
            elif gap > count * Decimal("0.01"):  # a cent of rounding on each payment is normal
                issues.append("total_differs")
        begin = total.first if total else first
        return Found(begin, end, PaymentSchedule((payment,), stated, tuple(issues)))

    def _frequency(self, i: int) -> str | None:
        """Return how often: "monthly", and "semi-annual" in one token or three."""
        word, back = self.low(i), i - 1
        back -= self.low(back) == "-"
        if word in _HALVES and self.low(back) in {"semi", "bi"}:
            return _HALVES[word] if self.low(back) == "semi" else None
        return _FREQUENCIES.get(word)

    def _count_ending(self, k: int) -> tuple[int | None, int]:
        """Return the number that ends at token ``k``: "eight", "eight (8)", "8"."""
        for begin in range(max(0, k - 5), k + 1):
            number = self.reader.number_at(begin)
            if number is None or number.value != number.value.to_integral_value():
                continue
            end = number.end
            if self.low(end) == "(" and self.low(end + 2) == ")":
                end += 3
            if end == k + 1:
                return int(number.value), begin
        return None, k

    def _total_before(self, first: int, sentence: int) -> Mention | None:
        """Read "$40,000 payable in eight instalments": the amount being split."""
        for k in range(first, max(0, first - 14), -1):
            if self.tokens[k - 1].sentence != sentence:
                return None
            mention = self.by_last.get(k)
            if mention:
                between = {self.low(j) for j in range(k, first)}
                paid = between & {"payable", "paid", "in", "pay", "payment"}
                return mention if paid and mention.quantity else None
        return None

    def _due_after(self, i: int, sentence: int) -> tuple[str | None, int]:
        """Return the due date or trigger that starts at token ``i``, and where it ends."""
        begin = i
        while self.low(begin) in {",", "payable", "due", "and", "to", "be", "paid", "which", "is"}:
            begin += 1
        if begin >= len(self.tokens) or self.low(begin) not in _DUE | {"the"}:
            return None, i
        if self.low(begin) == "the" and self.low(begin - 1) != "due":
            return None, i
        end = begin
        while end < len(self.tokens) and end - begin < _LINK_LIMIT:
            token = self.tokens[end]
            if token.low == "(" and self.low(end + 2) == ")" and self.tokens[end + 1].kind == "num":
                end += 3  # "within thirty (30) days"
                continue
            if token.sentence != sentence or token.low in _ENDS or end in self.starts:
                break
            if self._new_item(end):
                break
            end += 1
        while end > begin and self.low(end - 1) in {",", "and", "or", ".", ":", "-", "a", "the"}:
            end -= 1
        if end - begin < 2:
            return None, i
        return self.reader.text[self.tokens[begin].start : self.tokens[end - 1].end], end

    def _new_item(self, i: int) -> bool:
        """Return a comma or "and" that leads to the next amount."""
        if self.low(i) not in {",", "and"}:
            return False
        if i + 1 < len(self.tokens) and re.fullmatch(r"(?:19|20)\d\d", self.tokens[i + 1].text):
            return False  # the comma in "February 13, 2004"
        return any(k in self.starts for k in range(i + 1, i + 6))

    # ---- "$500,000 upon signing; $250,000 upon completion"

    def _lists(self) -> list[Found]:
        return self._money_lists() + self._share_lists()

    def _share_lists(self) -> list[Found]:
        """Read "30% on signature, 40% on delivery and 30% on acceptance".

        Percentages mean many things, so the list counts only when it comes to 100%.
        """
        found: list[Found] = []
        run: list[tuple[int, Payment, int]] = []
        total = Decimal(0)
        for m, expr in self.shares:
            sentence = self.tokens[m.first].sentence
            at = self._first_due(m.last, sentence)
            due, end = self._due_after(at, sentence) if at else (None, m.last)
            if run and (due is None or m.first - run[-1][2] > 6):
                run, total = [], Decimal(0)
            if due is None or m.quantity is None:
                continue
            start, stop = self.tokens[m.first].start, self.tokens[end - 1].end
            run.append((m.first, Payment(expr, 1, None, due, start, stop), end))
            total += m.quantity.value
            if total == 1 and len(run) > 1:
                payments = tuple(payment for _, payment, _ in run)
                found.append(Found(run[0][0], end, PaymentSchedule(payments)))
                run, total = [], Decimal(0)
        return found

    def _first_due(self, i: int, sentence: int) -> int | None:
        """Step over "of the Purchase Price" to the words that say when."""
        for k in range(i, min(i + 9, len(self.tokens))):
            if self.tokens[k].sentence != sentence or self.tokens[k].kind == "punct":
                return None
            if self.low(k) in _DUE - {"by", "in", "no", "not"}:
                return k
        return None

    def _money_lists(self) -> list[Found]:
        found: list[Found] = []
        run: list[tuple[Mention, str, int]] = []
        for m in self.money:
            due, end = self._due_after(m.last, self.tokens[m.first].sentence)
            begin = m.first
            if due is None:
                due, begin = self._due_before(m.first)
                end = m.last
            if run and (due is None or begin - run[-1][2] > 25):
                self._close(run, found)
                run = []
            if due is not None:
                run.append((replace(m, first=begin), due, end))
        self._close(run, found)
        return found

    def _close(self, run: list[tuple[Mention, str, int]], found: list[Found]) -> None:
        if len(run) < 2:
            return
        lines = []
        for m, due, end in run:
            amount: Expr = Const(m.quantity) if m.quantity else self.grammar.blank(m)
            start = self.tokens[m.first].start
            lines.append(Payment(amount, 1, None, due, start, self.tokens[end - 1].end))
        found.append(Found(run[0][0].first, run[-1][2], PaymentSchedule(tuple(lines))))

    def _due_before(self, first: int) -> tuple[str | None, int]:
        """Read "Upon signing: $500,000" and "on 1 May 2027, $20,000"."""
        k = first - 1
        while k > 0 and self.low(k) in {"$", "of", "sum", "the", "a", "pay", "shall"}:
            k -= 1
        if k <= 0 or self.low(k) not in {":", ",", "-", "–", "—"}:
            return None, first
        sentence, end = self.tokens[k].sentence, k
        for j in range(k - 1, max(-1, k - 25), -1):
            opens = j == 0 or self.tokens[j - 1].sentence != sentence
            opens = opens or self.low(j - 1) in {";", ")", ":", "and", ",", "."}
            if self.tokens[j].sentence != sentence or j in self.by_last:
                break
            if self.low(j) in _DUE and opens:
                return self.reader.text[self.tokens[j].start : self.tokens[end - 1].end], j
        return None, first
