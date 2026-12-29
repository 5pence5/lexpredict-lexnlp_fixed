"""Look at the table, the heading and the clause an amount stands in.

A percentage is not always money: it can be a target, a share of people or a tolerance. And an
amount in a contract can say who a rule is for ("families whose income does not exceed $38,000")
instead of what anyone pays. The rules here tell such figures from payments.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from .phrases import CLAUSE_WORDS, VALUE_WORDS
from .words import word_set

if TYPE_CHECKING:
    from .read import Reader

__all__ = ["Surroundings"]

_LONGEST_ROW, _LONGEST_TABLE = 1000, 4000  # characters
_IN_TABLE: Final = 12  # lines above a row where its table may be named

_BODILY = word_set("disability disabled incapacity invalidity impairment disablement")
_ERRORS = word_set("error errors deviation tolerance inaccuracy variance discrepancies")
_MEASURED = word_set(
    "availability punctuality uptime target targets baseline progress attendance accuracy "
    "completion score weight weighting weightings indicator occupancy utilisation utilization"
)
_SCORED = (
    "award criteria",
    "evaluation criteria",
    "selection criteria",
    "scoring",
    "weighting",
    "indicator",
    "baseline",
    "service level",
)
# A share of these is a head count or a quantity, whatever the words around it say.
_COUNTED = word_set(
    "people persons residents tenants households employees workers staff personnel crew members "
    "students pupils children women men patients clinics schools hospitals voters creditors "
    "holders lenders noteholders bondholders shareholders trips journeys crates units boxes "
    "use usage consumption emissions seedlings trees animals vehicles meters samples tests "
    "cases deliveries shipments calls "
    "requests seats rooms beds hectares acres land area forest water content capacity votes"
)
_WORTH = VALUE_WORDS | word_set(
    "order orders invoice invoices contract contracts work works supply supplies services goods "
    "products product credit credits money funds funding grant grants subsidy subsidies premiums "
    "duties dues tariff tariffs toll tolls pay earnings savings contribution contributions bills "
    "bill instalment instalments installments claims claim it them that this which same agreement "
    "salaries bonuses remuneration allowances securities bonds prizes takings income receipts"
)
_PAY_VERBS = word_set(
    "due "
    "pay pays paid payable remit remits remitted instalment installment instalments installments "
    "pre-payment prepayment"
)
_CONTENTS = word_set("content moisture humidity concentration purity slope gradient alcohol")
_CHANGED = word_set("reduced increased shortened extended reduction")
_QUANTITIES = word_set("time hours workload speed emissions consumption area capacity staff use")
_PRICED = word_set(
    "incentive incentives bonus bonuses rebate rebates fee fees price prices commission "
    "commissions royalty royalties discount discounts credit credits premium "
    "penalty rent interest salary"
)
_CONTAINING = word_set("with containing contains contain of")
_SUBJECTS = word_set(
    "income incomes earnings billings turnover sales assets worth salary salaries revenue revenues "
    "budget budgets value values costs balance portfolio"
)
_LIMIT_WORDS = word_set(
    "up to but not exceeding exceed exceeds over above under below less more than of least at "
    "does do greater or total totalling totaling worth a an the annual yearly and including in "
    "excess is are"
)
_NEEDS = word_set("require requires need needs qualify qualifies receive receives")
_DUTIES = word_set("shall must will may")
_APPROVED = word_set(
    "approved authorised authorized signed countersigned notified reported tendered submitted "
    "receive qualify require need supported evidenced"
)


class Surroundings:
    """Answers questions about the place of one amount in the document."""

    def __init__(self, reader: Reader, inside: Mapping[int, int]) -> None:
        """``inside`` maps each token of an amount to the first token of that amount."""
        self.text = reader.text
        self.tokens = reader.tokens
        self.low = reader.low
        self.inside = inside

    def _same(self, a: int, b: int) -> bool:
        return 0 <= a < len(self.tokens) and self.tokens[a].sentence == self.tokens[b].sentence

    # ---- tables

    def row(self, first: int) -> tuple[int, int, str] | None:
        """Return the table row of an amount: where it starts, its column and the mark used."""
        start = self.tokens[first].start
        begin = self.text.rfind("\n", max(0, start - _LONGEST_ROW), start) + 1
        end = self.text.find("\n", start, start + _LONGEST_ROW)
        line = self.text[begin : end if end >= 0 else start + _LONGEST_ROW]
        mark = "|" if "|" in line else "\t" if "\t" in line else ""
        return (begin, self.text.count(mark, begin, start), mark) if mark else None

    def heading(self, first: int) -> tuple[int, int] | None:
        """Return the tokens of the cell that heads the column of an amount."""
        row = self.row(first)
        if row is None or not row[0]:
            return None
        begin, column, mark = row
        end = begin - 1
        for line in reversed(self.text[max(0, begin - _LONGEST_TABLE) : begin].split("\n")[:-1]):
            start = end - len(line)
            cells = line.split(mark)
            if not line.strip():
                return None
            if mark not in line or len(cells) <= column:
                return None
            cell = cells[column]
            if cell.strip() and not any(c.isdigit() for c in cell):
                at = start + sum(len(c) + 1 for c in cells[:column])
                a = bisect_left(self.tokens, at, key=lambda t: t.start)
                b = bisect_left(self.tokens, at + len(cell), key=lambda t: t.start)
                return (a, b) if b > a else None
            end = start - 1
        return None

    def _above(self, first: int) -> str:
        """Return the lines of the table above an amount, in lower case."""
        begin = self.tokens[first].start
        block = self.text[max(0, begin - 1500) : begin].casefold()
        lines = block.rpartition("\n\n")[2].split("\n")
        return "\n".join(lines[-_IN_TABLE:])

    def is_band(self, first: int, last: int) -> bool:
        """Tell the "Up to $90 million" that opens a table row from what the row gives for it."""
        row = self.row(first)
        if row is None or row[1] != 0:
            return False
        begin, _, mark = row
        end = self.text.find("\n", self.tokens[first].start)
        end = len(self.text) if end < 0 else end
        after = self.text.find(mark, self.tokens[last - 1].end, end)
        lead = self.text[begin : self.tokens[first].start].split()
        k = bisect_left(self.tokens, after, key=lambda t: t.start)
        while after >= 0 and k < len(self.tokens) and self.tokens[k].start < end:
            if k in self.inside or self.low(k) in {"free", "nil", "none", "waived"}:
                return len(lead) <= 4
            k += 1
        return False

    # ---- percentages that nobody pays

    def is_measure(self, first: int, last: int, base: Sequence[str]) -> bool:
        """Tell a share of people, a target or a tolerance from a rate of payment.

        ``base`` holds the words the percentage is taken of.
        """
        near = {self.low(k) for k in range(first - 5, last + 4) if self._same(k, first)}
        if near & _BODILY:
            return True
        before = [self.low(k) for k in range(first - 1, max(-1, first - 6), -1)]
        if set(before) & _ERRORS or set(before[:3]) & _CONTENTS:
            return True
        if self._changes_quantity(first):
            return True
        if "discount" in before and "rate" in before and self._says_present_value(first):
            return True  # how future sums are weighed, not interest that is due
        if base:
            return self._counts(base) or before[:2] in (["to", "applies"], ["to", "apply"])
        word = self.tokens[last] if last < len(self.tokens) else None
        mixed = (
            word is not None
            and word.kind == "word"
            and before[:1] != []
            and before[0] in _CONTAINING - {"of"}
            and word.low not in CLAUSE_WORDS | _WORTH
            and word.low not in {"per", "of", "a", "interest", "on", "in", "and", "or", "to"}
            and word.sentence == self.tokens[first].sentence
        )
        return mixed or self._is_scored(first)

    def _changes_quantity(self, first: int) -> bool:
        """Read "Working time is reduced by 15%"."""
        for k in range(first - 1, max(-1, first - 12), -1):
            if not self._same(k, first) or self.low(k) in {",", ";"}:
                return False
            if self.low(k) in _CHANGED:
                subject = {self.low(n) for n in range(k - 1, max(-1, k - 6), -1)}
                return bool(subject & _QUANTITIES) and not subject & (_WORTH | _PRICED)
        return False

    def _says_present_value(self, first: int) -> bool:
        near = range(max(0, first - 30), first + 30)
        return any(self.low(k) == "present" and self.low(k + 1)[:5] == "value" for k in near)

    def _counts(self, base: Sequence[str]) -> bool:
        """Tell whether the noun of a phrase such as "clinics connected" is counted, not paid."""
        head: list[str] = []
        for word in base:
            if word in {"of", "in", "with", "who", "that", "for", "from", "to", "on", "at", "by"}:
                break
            head.append(word)
        if head[:1] == ["number"]:
            return True
        return bool(set(head) & _COUNTED) and not set(base) & _WORTH

    def _is_scored(self, first: int) -> bool:
        """Read the heading of the column, and the lines over the table."""
        if self.row(first) is None:
            return False
        head = self.heading(first)
        if head and {self.low(k) for k in range(*head)} & _PRICED:
            return False
        start = self.tokens[first].start
        start = self.text.rfind("\n", max(0, start - _LONGEST_ROW), start) + 1
        below = self.text[start : start + 1500].casefold().partition("\n\n")[0]
        if re.search(r"\btotal (?:score|weight|points)", below):
            return True
        if head and {self.low(k) for k in range(*head)} & _MEASURED:
            return True
        begin = self.text.rfind("\n", 0, self.tokens[first].start) + 1
        label = self.text[begin : self.tokens[first].start].split("\t")[0].casefold().split()
        if label[:2] in (["%", "of"], ["percentage", "of"], ["percent", "of"], ["share", "of"]):
            return not set(label) & {"fee", "price", "bonus", "salary", "royalty", "commission"}
        above = self._above(first)
        return any(words in above for words in _SCORED) and not any(
            words in above
            for words in ("bonus", "fee", "commission", "royalty", "credit", "rebate")
        )

    # ---- payments that no noun names

    def is_paid(self, first: int, last: int) -> bool:
        """Read the verb: "remits 8% of all receipts", "20% comes at signing"."""
        head = self.heading(first)
        if head and {self.low(k) for k in range(*head)} & _PRICED:
            return True
        for k in range(first - 1, max(-1, first - 9), -1):
            if not self._same(k, first) or self.low(k) in {";", "if", "."}:
                break
            word, after = self.low(k), self.low(k + 1)
            if word in {"transfer", "transfers"} and self.says_whole(last):
                return True
            if word in _PAY_VERBS or (
                word in {"hands", "hand", "turns", "turn"} and after == "over"
            ):
                return True
        for k in range(last, min(len(self.tokens), last + 12)):
            word, after = self.low(k), self.low(k + 1)
            if not self._same(k, first) or word in {";", ".", ","} or k in self.inside:
                break
            if word in {"payable", "due"}:
                return True
            if word in {"comes", "falls", "follows"} and after in {
                "at",
                "on",
                "upon",
                "when",
                "due",
            }:
                return True
            if word == "reach" and "account" in {self.low(n) for n in range(k, k + 6)}:
                return True
        return False

    def says_whole(self, k: int) -> bool:
        """Read "of the total" after a percentage."""
        k += 1 + (self.low(k + 1) == "the")
        return self.low(k) in {"total", "sum", "amount", "balance", "price"}

    def condition(self, first: int) -> tuple[int, int]:
        """Return the tokens of the "if" or "when" clause around an amount."""
        begin = first
        while begin > first - 40 and self._same(begin - 1, first):
            begin -= 1
            if self.low(begin) in {"if", "when", "whenever", "unless", "until", "whose", "with"}:
                break
        end = first
        while end < min(len(self.tokens), first + 40) and self._same(end, first):
            if self.low(end) in {",", ";", "then"} or (
                self.low(end) in _DUTIES and end not in self.inside
            ):
                break
            end += 1
        return begin, end

    # ---- amounts that say who or what a rule is for

    def qualifies(self, first: int, last: int) -> bool:
        """Tell "families whose income does not exceed $38,000 receive ..." from a payment."""
        k = first - 1
        while k > first - 16 and (self.low(k) in _LIMIT_WORDS or k in self.inside):
            k -= 1
        if not self._same(k, first) or k == first - 1:
            return False
        whose = self.low(k) in _SUBJECTS and any(
            self.low(n) in {"whose", "with", "having"} and self._same(n, first)
            for n in range(k - 1, k - 5, -1)
        )
        after = last
        while self.low(after) in {"each", "in", "value", "or", "more", "less", "a", "per", "year"}:
            after += 1
        verb, second = self.low(after), self.low(after + 1)
        if verb == "," and whose:
            return True
        needs = verb in _NEEDS or (
            verb in _DUTIES
            and (second in _APPROVED or (second == "be" and self.low(after + 2) in _APPROVED))
        )
        if whose:
            return needs or verb in _DUTIES
        # The limit must belong to the subject: no verb between the start of the clause and it.
        for n in range(k, max(-1, k - 15), -1):
            if not self._same(n, first) or self.low(n) in {";", ":", ","}:
                break
            if self.low(n) in CLAUSE_WORDS | _NEEDS:
                return False
        return needs
