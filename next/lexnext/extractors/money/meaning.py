"""What an amount is for, and which way it limits.

Two independent answers for every amount: ``bound`` (is it a cap, a floor, a trigger, or simply the
figure) and ``purpose`` (liability, rent, royalty and so on). Both come from the words around it,
and
both say which words decided.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from .around import Surroundings
from .purpose import Amount, features, load_model
from .read import Mention, Reader, Token
from .words import word_set

__all__ = ["BOUNDS", "PURPOSES", "Cue", "MeaningReader"]

BOUNDS = (
    "exact",
    "at_most",
    "at_least",
    "more_than",
    "less_than",
    "approximately",
    "range_low",
    "range_high",
    "not_a_limit",
)


@dataclass(frozen=True, slots=True)
class Cue:
    """An answer and the token range that gave it. An empty range means nothing said so."""

    label: str
    first: int = 0
    last: int = 0
    probability: float = 1.0


# ---------------------------------------------------------------------------------------- bounds

_NEGATIVE = word_set("not no never nor neither cannot without")
_FILLERS = word_set(
    "a an the of to in amount amounts sum sums equal equals aggregate total be is are being "
    "shall will ( ) [ ] i ii iii iv a b c x y 1 2 3 : , greater lesser higher lower larger "
    "smaller lower product either value cash purchase price payment fee rate limit limits "
    "combined single then us at by coverage paid principal face additional annual monthly "
    "yearly"
)
_DASHES = frozenset({"-", "–", "—"})  # noqa: RUF001
# "As described above" points to a place in the text, not to a limit.
_POINTING = word_set(
    "see defined described mentioned listed set shown stated specified referred given clause "
    "clauses section sections annex annexes article articles paragraph paragraphs schedule table "
    "appendix part period noted outlined provided indicated named said"
)
_SMALL_NUMBERS = word_set("one two three four five six seven eight nine ten twelve")
_LIMIT_NOUNS = {
    "maximum": "at_most",
    "limit": "at_most",
    "limits": "at_most",
    "cap": "at_most",
    "ceiling": "at_most",
    "minimum": "at_least",
    "floor": "at_least",
}
# Phrase before the amount -> meaning, and meaning after a negative.
_BEFORE: dict[tuple[str, ...], tuple[str, str | None]] = {
    ("up", "to"): ("at_most", None),
    ("up", "to", "and", "including"): ("at_most", None),
    ("exceed",): ("more_than", "at_most"),
    ("exceeds",): ("more_than", "at_most"),
    ("exceeded",): ("more_than", "at_most"),
    ("exceeding",): ("more_than", "at_most"),
    ("in", "excess", "of"): ("more_than", "at_most"),
    ("more", "than"): ("more_than", "at_most"),
    ("greater", "than"): ("more_than", "at_most"),
    ("higher", "than"): ("more_than", "at_most"),
    ("over",): ("more_than", "at_most"),
    ("above",): ("more_than", None),
    ("less", "than"): ("less_than", "at_least"),
    ("lower", "than"): ("less_than", "at_least"),
    ("fewer", "than"): ("less_than", "at_least"),
    ("below",): ("less_than", "at_least"),
    ("under",): ("less_than", None),
    ("at", "least"): ("at_least", None),
    ("at", "a", "minimum"): ("at_least", None),
    ("at", "minimum"): ("at_least", None),
    ("minimum",): ("at_least", None),
    ("minimum", "of"): ("at_least", None),
    ("floor", "of"): ("at_least", None),
    ("at", "most"): ("at_most", None),
    ("maximum",): ("at_most", None),
    ("maximum", "of"): ("at_most", None),
    ("to", "a", "limit", "of"): ("at_most", None),
    ("limited", "at"): ("at_most", None),
    ("cap", "of"): ("at_most", "not_a_limit"),
    ("capped", "at"): ("at_most", "not_a_limit"),
    ("ceiling", "of"): ("at_most", None),
    ("limited", "to"): ("at_most", "not_a_limit"),
    ("collar", "of"): ("at_least", None),
    ("collared", "at"): ("at_least", None),
    ("at", "or", "above"): ("at_least", None),
    ("at", "or", "over"): ("at_least", None),
    ("at", "or", "below"): ("at_most", None),
    ("at", "or", "under"): ("at_most", None),
    ("equal", "to", "or", "greater", "than"): ("at_least", None),
    ("greater", "than", "or", "equal", "to"): ("at_least", None),
    ("equals", "or", "exceeds"): ("at_least", None),
    ("equal", "or", "exceed"): ("at_least", None),
    ("equal", "to", "or", "less", "than"): ("at_most", None),
    ("less", "than", "or", "equal", "to"): ("at_most", None),
    ("approximately",): ("approximately", None),
    ("about",): ("approximately", None),
    ("around",): ("approximately", None),
    ("roughly",): ("approximately", None),
    ("circa",): ("approximately", None),
    ("estimated", "at"): ("approximately", None),
    (">",): ("more_than", "at_most"),
    ("<",): ("less_than", "at_least"),
    ("≥",): ("at_least", None),
    ("≤",): ("at_most", None),
    (">", "="): ("at_least", None),
    ("<", "="): ("at_most", None),
}
# Without these standing next to the amount, or before a colon, they point to a place in the text:
# "as shown below: $5".
_NEXT_TO = word_set("over under above about below")
_AFTER: dict[tuple[str, ...], str] = {
    ("or", "more"): "at_least",
    ("or", "greater"): "at_least",
    ("or", "higher"): "at_least",
    ("or", "above"): "at_least",
    ("and", "above"): "at_least",
    ("minimum",): "at_least",
    ("at", "a", "minimum"): "at_least",
    ("or", "less"): "at_most",
    ("or", "lower"): "at_most",
    ("or", "below"): "at_most",
    ("maximum",): "at_most",
}
_BEFORE_LAST = {phrase[-1] for phrase in _BEFORE}
_LONGEST = max(map(len, _BEFORE))
_LONGEST_ROW, _LONGEST_TABLE = 1000, 4000  # characters
_LIMIT_HEADING = re.compile(
    r"\s*(min(?:imum)?|max(?:imum)?)\b\.?"
    r"(?:\s+[^\W\d_]+)?(?:\s+(?:salary|pay|rate|wage|amount|fee|price|value|grant|sum|cost))?"
    r"\s*(?:\([^()]{0,12}\))?\s*",
    re.IGNORECASE,
)
_LIMIT_TITLE = re.compile(
    r"\s*(min(?:imum)|max(?:imum))(?:\s+[^\W\d_]+){1,2}\s*:?\s*", re.IGNORECASE
)
_OVER_ROWS = 10  # lines
_CAP_NOUNS = {
    "maximum": "at_most",
    "cap": "at_most",
    "ceiling": "at_most",
    "minimum": "at_least",
    "floor": "at_least",
}
_CLAUSE_BREAKS = frozenset({";", "."})
# After one of these a new condition starts, so a "not" before it does not reach the amount.
_CONDITIONS = word_set("unless until if when where once after which whose")
_TRIGGERS = word_set("if when whenever unless until")
_TRIGGER_ENDS = word_set("shall will must may then , ; .")
_LIST_ENDS = word_set("shall will must may is are . if unless provided")
_ANY_DISTANCE = word_set("no neither nor never none")
_DUTIES = word_set("shall will must may")
_NOT_FORBIDDING = word_set(
    "apply prohibit include be prevent limit restrict affect constitute mean require extend have"
)
_MARKS = word_set("a b c d e f g h i j k ii iii iv v vi vii viii ix x")
_LETTING = word_set("permit allow cause let suffer")

# -------------------------------------------------------------------------------------- purposes

# Phrases that show what money is for. The number is how telling the phrase is.
_PURPOSE_WORDS = """
liability 5: aggregate liability, total liability, liability of, liability, liable
liability 3: indemnification, indemnify, indemnified losses, indemnity, basket
insurance 6: insurance, limits of liability, product liability, policies, insured, coverage, per
    occurrence, each occurrence, policy limits, insurer, policy of, bodily injury, umbrella,
    self-insured
royalty 5: royalty, royalties, royalty rate, running royalty
royalty 2: net sales
commission 4: commission, commissions, referral fee, finder's fee
revenue_share 3: revenue share, share of revenue, net revenue, net revenues, gross profits,
    gross profit, net profits, net receipts, advertising revenue, revenues received, gross
    receipts, revenue
rent 4: rent, rental, lease payment, base rent
compensation 4: rsus, restricted stock, prize, win bonus, salary, base salary, wages, bonus,
    severance, compensation of, annual compensation, employee, per hour, hourly rate, executive
late_charge 5: late fee, late charge, late payment, late payments, past due, overdue, not paid
    when due, later than the due date, unpaid balance, unpaid amounts, not paid within, late
interest 4: interest, interest rate, interest at, rate of interest, prime rate, libor, sofr,
    applicable margin, base rate, per annum, per month
damages 5: liquidated damages, termination fee, cancellation fee, penalty, penalties, damages,
    termination charge, break-up fee, buy-out, early termination
deposit 5: deposit, security deposit, escrow, escrow amount, holdback, retainage, letter of
    credit
milestone 5: upon net sales first exceeding, first exceeding, milestone, milestones, milestone
    payment, milestone payments, first commercial sale, regulatory approval, upon completion
minimum_commitment 4: minimum purchase, minimum commitment, minimum guarantee, guarantee,
    minimum annual, minimum royalty, minimum fee, minimum revenue, minimum order, purchase
    commitment, guaranteed minimum, minimum quantity, recoupable guarantee, minimum aggregate,
    revenue targets
principal 4: principal amount, principal, loan, loans, promissory note, credit facility,
    indebtedness, borrowing, borrowed, notes, line of credit, advance
investment 3: capital contribution, contribution, purchase shares, subscription, gross proceeds,
    per share, invest, investment, capital, financing, offering
expense 4: development costs, administrative costs, capital expenditures, wind-down
expense 3: expenses, expense, out-of-pocket, reimburse, reimbursement, advertising, marketing,
    expenditures, expenditure, spend, promotion, fund, travel, third-party costs, costs
    incurred, cost of
discount 5: discount, discounts, discounted, credit, credits, rebate, rebates, refund, markdown,
    reduction, off the, off of, reduced by
adjustment 5: increase, increased, increases, increasing, adjusted, adjustment, escalation, cpi,
    consumer price index, price increase, decrease, decreased
tax 5: tax, taxes, vat, gst, withholding, sales tax, withholding tax, value added tax
ownership 6: voting, voting securities, owned, % interest, voting power, voting stock, voting
    shares, voting interest, outstanding shares, equity interest, equity interests, ownership,
    beneficial ownership, equity, capital stock, control, shareholders, ownership interest,
    stock, owns, owning, shares
audit 6: audit, underpayment, underpaid, understated, understatement, discrepancy, inspection,
    shortfall, audited, examination, underreported, underreporting, cost of the audit
performance 4: in volume, by volume, is detected, presentation time, uptime, availability,
    service level, service levels, capacity, specifications, accuracy, defect, impressions,
    quality, tolerance, yield, purity, response time, traffic, defective, efficiency, content,
    germplasm
financial_test 4: net worth, total assets, ebitda, leverage ratio, coverage ratio, working
    capital, shareholders' equity, consolidated, tangible net worth, combined capital, capital
    and surplus, total assets of, cash equivalents, sales exceed, annual sales
price 2: purchase price, price, prices, per unit, unit price, purchase, product, products, price
    list, contract price, cost plus, sale of, invoice
fee 5: fee, fees, sponsorship and advertising fees
fee 5: license fee, service fee, subscription fee, franchise fee, sponsorship fee, annual fee,
    initial fee, monthly fee, development fee, management fee, cash fee, agents' fee,
    exclusivity fee, setup fee
fee 1.6: services, payable for, payment, payments, pay, installments, consideration, charge,
    charged
"""


def _load_purposes() -> tuple[dict[str, list[tuple[tuple[str, ...], str, float]]], tuple[str, ...]]:
    index: dict[str, list[tuple[tuple[str, ...], str, float]]] = {}
    names = []
    for line in _PURPOSE_WORDS.strip().replace("\n    ", " ").splitlines():
        head, _, phrases = line.partition(": ")
        name, weight = head.split()
        if name not in names:
            names.append(name)
        for phrase in phrases.split(", "):
            words = tuple(phrase.replace("-", " - ").replace("s' ", "s ' ").split())
            strength = float(weight) * (1 + 0.35 * (len(words) - 1))
            index.setdefault(words[0], []).append((words, name, strength))
    for entries in index.values():
        entries.sort(key=lambda e: -len(e[0]))
    return index, (*names, "other")


_PHRASES, _LEARNED = _load_purposes()
# The model does not know the last five. The wording next to the amount decides them.
PURPOSES = (*_LEARNED, "penalty", "grant", "contribution", "refund", "security")
# A purpose is possible only in a document that has a word for it somewhere.
_EVIDENCE = {
    "principal": r"loan|principal|\bnotes?\b|borrow|credit|advance|debt|mortgage|\blend|\bbonds?\b",
    "rent": r"\brent|\bleas|tenan|landlord|occup|\bhir(?:e|ing)",
    "royalty": r"royalt|licen[cs]|sales|revenue|receipts",
    "interest": r"interest|libor|sofr|euribor|sonia|\brates?\b|annum|yield|coupon",
    "commission": r"commission|broker|agent|referral|finder",
    "tax": r"\btax|\bvat\b|\bgst\b|withh|\bdut(?:y|ies)|\blev(?:y|ies)",
    "insurance": r"insur|polic|coverage|occurrence|indemn",
    "audit": r"audit|underpa|understat|discrepan|inspect|shortfall|examin|under-?report",
    "deposit": r"deposit|escrow|retain|retention|holdback|security|letters? of credit",
}
_REACH = 80
_ASSUMING = word_set(
    "rate rates of is are assumed assumes to be being at a an the annual estimated forecast , : ("
)
# How much a word inside the calculation counts. These describe its inputs more than its purpose.
_INSIDE = {
    "financial_test": 0.35,
    "fee": 0.45,
    "ownership": 0.6,
    "deposit": 0.45,
    "revenue_share": 0.6,
}
# Some purposes only fit one sort of figure: a sum of money is not a shareholding.
_PERCENT_ONLY = frozenset({"ownership", "performance"})
_BY_RULE = 0.95  # a guess: too few to measure
_LINKS = word_set(
    "of up to a an the amount amounts for simple sum in total maximum not exceed exceeding more "
    "than less shall must be is at rate equal ( ) :"
)
_PENALTIES = word_set("penalty penalties fine fines")
_OFFICIAL = word_set("civil administrative criminal statutory regulatory")
_LENDER_FEES = word_set("commitment standby stand-by front-end arrangement")
_BENEFITS = word_set("pension retirement provident superannuation security welfare benefit")
_HANDING = word_set("hand hands handed turn turns turned pay pays paid carry carried make makes")
_TELLING = 2.0  # how strong a word in a heading has to be to settle the purpose
_GROWS = word_set("escalate escalates escalated escalation escalator")
_REFUNDS = word_set("refund refunds refunded")
_BONDS = word_set("bond bonds guarantee guarantees")
_BOND_KINDS = word_set("performance payment bank bid advance completion retention surety")
_WAGES = word_set("salary wage wages income remuneration")
_FUNDS = word_set("fund funds plan plans scheme schemes trust")


def _start(token: Token) -> int:
    return token.start


class MeaningReader:
    """Answers both questions for amounts in one document."""

    def __init__(self, reader: Reader, mentions: Sequence[Mention]) -> None:
        self.tokens = reader.tokens
        self.low = reader.low
        self.text = reader.text
        self.inside: dict[int, int] = {}
        for m in mentions:
            for k in range(m.first, m.last):
                self.inside[k] = m.first
        self.forms = {m.first: m.form for m in mentions}
        self._words = ""  # the text in lower case, once it is needed
        self._shown: dict[str, bool] = {}
        self.cues = self._purpose_cues()
        self.around = Surroundings(reader, self.inside)

    # ---- bounds

    def bound(self, first: int, last: int) -> Cue:
        """Return which way the amount at these tokens limits."""
        cue = self._before(first) or self._after(last) or self._named_limit(first)
        cell = self._cell(first)
        if cell and (cue is None or self.tokens[cue.first].start < cell[0]):
            # What is said on a line above holds for its own column only.
            cue = self._column_limit(*cell) or (None if cue and cue.first < first else cue)
        return (
            cue
            or self._shared(first)
            or self._over_list(first)
            or self._limit_of_subject(first)
            or self._limit_over_table(first)
            or Cue("exact")
        )

    def _cell(self, first: int) -> tuple[int, int] | None:
        """Return where the table row of an amount starts, and which column the amount is in."""
        start = self.tokens[first].start
        begin = self.text.rfind("\n", max(0, start - _LONGEST_ROW), start) + 1
        row = self.text[begin:start]
        if not begin or not ("\t" in row or "|" in row):
            return None
        return begin, row.count("|" if "|" in row else "\t")

    def _column_limit(self, row: int, column: int) -> Cue | None:
        """Read "Minimum" and "Maximum" over the columns of a table."""
        cut = row > _LONGEST_TABLE  # then the first line may be only part of one
        above = self.text[max(0, row - _LONGEST_TABLE) : row].split("\n")[cut:-1]
        end = row - 1
        for line in reversed(above):
            begin = end - len(line)
            cells = line.split("|" if "|" in line else "\t")
            if len(cells) <= column or not line.strip():
                return None
            found = _LIMIT_HEADING.fullmatch(cells[column])
            if found:
                at = begin + sum(len(c) + 1 for c in cells[:column]) + found.start(1)
                first = bisect_left(self.tokens, at, key=lambda t: t.start)
                label = "at_least" if found[1][:3].casefold() == "min" else "at_most"
                return Cue(label, first, first + 1)
            end = begin - 1
        return None

    def is_trigger(self, first: int) -> bool:
        """Tell "if 10% or more are returned", which sets something off, from a limit."""
        sentence = self.tokens[first].sentence
        for k in range(first - 1, max(-1, first - 40), -1):
            word = self.low(k)
            if self.tokens[k].sentence != sentence or word in _TRIGGER_ENDS:
                return False
            if word in _TRIGGERS or (word == "event" and self.low(k + 1) in {"that", "of"}):
                return True
        return False

    def _over_list(self, first: int) -> Cue | None:
        """Read "not exceeding: for Alder, $5; for Birch, $6", where one limit covers a list."""
        for k in range(first - 1, max(-1, first - 150), -1):
            word = self.low(k)
            if word == ":":
                named = self.low(k - 1) == "following" and self.low(k - 2) == "the"
                at = k - 2 if named else k
                return self._before(at) or self._named_limit(at) or self._limit_of_subject(at)
            if word in _LIST_ENDS:
                return None
        return None

    def _limit_of_subject(self, first: int) -> Cue | None:
        """Read "The upper limit of the grant for each village, whatever its size, is $75,000"."""
        k = first - 1
        while k > first - 16 and self._same(k, first) and k >= 0:
            if k not in self.inside and self.low(k) not in {",", "and", "or", "[", "("}:
                break
            k -= 1
        if self.low(first - 1) == ":":
            k = first - 1  # "Cap on travel costs, for each trip: $700"
        elif self.low(k + 1) == "," or self.low(k) not in {"is", "are", "be"}:
            # "is, barring intent, $5"
            comma = next((n for n in range(k, max(-1, k - 8), -1) if self.low(n) == ","), -1)
            if comma < 1 or not self._same(comma, first) or self.low(comma - 1) not in {"is", "be"}:
                return None
            k = comma - 1
        start = k
        while start > 0 and self._same(start - 1, first) and k - start < 45:
            if self.low(start - 1) in {";", ":"} or start - 1 in self.inside:
                break
            start -= 1
        if k - start >= 45:
            return None
        start += self.low(start) in {"the", "a", "any", "each"}
        for n in range(start, min(k, start + 3)):
            label = _LIMIT_NOUNS.get(self.low(n))
            if label and self._counts_things(n + 1):
                return None
            if label and self.low(first - 1) == ":" and n + 1 < k:
                # "Cap on travel costs: $700", but not "Cap Gemini SA ... Media: 10.2%"
                label = label if self.low(n + 1) in {"on", "of", "for", "per", "to"} else None
            if label:
                return Cue(label, n, n + 1)
        return None

    def _limit_over_table(self, first: int) -> Cue | None:
        """Read "MAXIMUM GRANT" as the heading of a short table."""
        if self._cell(first) is None:
            return None
        at = self.tokens[first].start
        begin = max(0, at - 1500)
        end = at
        for line in reversed(self.text[begin:at].split("\n")[1 if begin else 0 :][-_OVER_ROWS:]):
            found = _LIMIT_TITLE.fullmatch(line)
            if found:
                k = bisect_left(self.tokens, end - len(line) + found.start(1), key=_start)
                label = "at_least" if found[1][:3].casefold() == "min" else "at_most"
                return Cue(label, k, k + 1)
            if line.strip() and "\t" not in line and "|" not in line and line.strip()[0].isdigit():
                return None  # the heading of another part
            end -= len(line) + 1
        return None

    def _shared(self, first: int) -> Cue | None:
        """Read one cue for two amounts: "not less than $1m per claim and $2m in the aggregate"."""
        form = self.forms.get(first)
        begin = first
        for _ in range(6):
            partner = self._partner(begin, form)
            if partner is None:
                return None
            begin = partner
            cue = self._before(begin)
            if cue:
                return cue
        return None

    def _partner(self, first: int, form: str | None) -> int | None:
        """Return the amount of the same form that "and" joins to this one."""
        k, joined = first - 1, False
        while k > first - 14 and k >= 0 and self.tokens[k].sentence == self.tokens[first].sentence:
            if k in self.inside:
                begin = self.inside[k]
                each = {self.low(n) for n in range(k + 1, first)} & {"occurrence", "claim"}
                return begin if (joined or each) and self.forms[begin] == form else None
            joined = joined or self.low(k) in {"and", "/", "or"}
            if self.low(k) == "of" and joined:
                k -= 1
                continue
            if self.low(k) in _BEFORE_LAST | {";", ".", "is", "shall", "will", "if"} or (
                self.low(k) == "of" and joined is False
            ):
                return None
            k -= 1
        return None

    def _counts_things(self, k: int) -> bool:
        """Tell "a minimum of two children: $75", where the limit is on something else."""
        k += self.low(k) == "of"
        if k >= len(self.tokens) or k in self.inside:
            return False
        return self.tokens[k].kind == "num" or self.low(k) in _SMALL_NUMBERS

    def _before(self, first: int) -> Cue | None:
        sentence = self.tokens[first].sentence
        k, steps = first - 1, 0
        while k >= 0 and steps < 9 and self.tokens[k].sentence == sentence:
            if k in self.inside:
                return None
            word = self.low(k)
            if word in _BEFORE_LAST:
                for size in range(min(_LONGEST, k + 1), 0, -1):
                    begin = k - size + 1
                    hit = _BEFORE.get(tuple(self.low(j) for j in range(begin, k + 1)))
                    if hit and word == ">" and self._quotes_mail(begin):
                        return None
                    if hit and word == "over" and self.low(k - 1) in _HANDING:
                        return None  # "hands over 3%"
                    if hit and word in _NEXT_TO and self._points_away(k):
                        return None
                    if hit and steps and (self._counts_things(k + 1) or self._in_label(k, first)):
                        return None
                    if hit and not (
                        size == 1
                        and word in _NEXT_TO
                        and (self.low(k + 1) == ":" or (steps > 1 and word != "below"))
                    ):
                        plain, negated = hit
                        reach = 40
                        if negated == "not_a_limit":
                            reach = 2 if word == "of" else 6
                        if self._negated(begin, reach):
                            if negated == "not_a_limit" and self.low(begin - 2) in {
                                "but",
                                "without",
                            }:
                                return None  # "including but not limited to"
                            return Cue(negated or plain, begin, k + 1)
                        return Cue(plain, begin, k + 1)
            if word in _DASHES and self.low(k - 1) in {"maximum", "minimum"}:
                k, steps = k - 1, steps + 1  # "Maximum — $1,900"
                continue
            if word not in _FILLERS:
                return None
            k -= 1
            steps += 1
        return None

    def _in_label(self, k: int, first: int) -> bool:
        """Tell the "than" of "B or higher (but lower than A)<tab>0.7%" from a limit on the 0.7%."""
        gap = self.text[self.tokens[k].end : self.tokens[first].start]
        return self.low(k) == "than" and "\t" in gap

    def _points_away(self, k: int) -> bool:
        """Tell "as defined above $90" and "TOTAL OVER<tab>$120" from "above $90"."""
        gap = self.text[self.tokens[k].end : self.tokens[k + 1].start]
        if "\t" in gap or gap.count("\n") > 1 or "|" in gap:
            return True
        near = {self.low(n) for n in range(k - 1, k - 6, -1) if n >= 0 and self._same(n, k)}
        return self.low(k) in {"above", "below"} and bool(near & _POINTING)

    def _quotes_mail(self, i: int) -> bool:
        """Tell whether ">" at token ``i`` opens a line of a quoted message or closes a tag."""
        near = [self.low(k) for k in range(max(0, i - 8), i)]
        return i == 0 or near[-1] == ">" or "<" in near

    def _negated(self, begin: int, reach: int) -> bool:
        """Read "shall not in any event exceed", "in no event shall the Fee be more than"."""
        beyond = False  # past "to the extent", only "not liable" still counts
        for j in range(begin - 1, max(-1, begin - 1 - reach), -1):
            word = self.low(j)
            if self.tokens[j].sentence != self.tokens[begin].sentence or word in _CLAUSE_BREAKS:
                return self._listed_negative(begin)
            if word in _CONDITIONS:
                return False
            beyond = beyond or word == "extent"
            if word not in _NEGATIVE:
                continue
            if beyond:
                return any("liab" in self.low(k) for k in range(j, j + 4))
            if word in _ANY_DISTANCE or begin - j <= (10 if self._forbids(j) else 6):
                return True
            return self.low(j + 1) in _LETTING or self.low(j + 1) == "in"
        return False

    def _listed_negative(self, begin: int) -> bool:
        """Read "must not: (a) exceed $5; or (b) exceed 4%", where one "not" covers the list."""
        if self.low(begin - 1) != ")" or not self._mark_at(begin - 2):
            return False
        for k in range(begin - 3, max(-1, begin - 200), -1):
            word = self.low(k)
            first = word == ")" and self.low(k - 1) in {"a", "i", "1"} and self._mark_at(k - 1)
            if first or word == ":":
                at = k - 1 - (self.low(k - 2) == "(") if first else k
                lead = [self.low(n) for n in range(at - 1, max(-1, at - 6), -1)]
                for n, w in enumerate(lead):
                    if w in _CLAUSE_BREAKS:
                        break
                    if w in _NEGATIVE:
                        return w != "not" or lead[n + 1 : n + 2] != ["if"]
                if word == ":":
                    return False
            if word == "." and self.tokens[k].sentence != self.tokens[k + 1].sentence:
                return False
        return False

    def _mark_at(self, i: int) -> bool:
        """Tell whether token ``i`` is the letter or number of a list mark such as "(b)"."""
        mark = self.low(i)
        return mark in _MARKS or (len(mark) <= 2 and mark.isdecimal())

    def _forbids(self, j: int) -> bool:
        """Tell "shall not charge ...", which limits what follows, from "shall not apply to ..."."""
        return self.low(j - 1) in _DUTIES and self.low(j + 1) not in _NOT_FORBIDDING

    def _after(self, last: int) -> Cue | None:
        last += self.low(last) == "("  # "50% (or below)"
        for phrase, label in _AFTER.items():
            if all(self.low(last + n) == w for n, w in enumerate(phrase)):
                return Cue(label, last, last + len(phrase))
        return None

    def _named_limit(self, first: int) -> Cue | None:
        """Read "the Minimum Fee is $5,000", "a maximum annual fee of $5,000"."""
        sentence = self.tokens[first].sentence
        linked = False
        remark = -1  # where the bracket opens that the search is stepping over
        for k in range(first - 1, max(-1, first - 13), -1):
            word = self.low(k)
            if k > remark >= 0:
                continue
            if word == ")":
                remark = next((n for n in range(k, max(0, k - 12), -1) if self.low(n) == "("), -1)
                continue
            if (
                self.tokens[k].sentence != sentence
                or k in self.inside
                or word in {",", ";", "and", "or", "."}
            ):
                return None
            if word in {"limit", "restrict", "limiting"} and self.low(first - 1) == "to":
                near = {self.low(n) for n in range(k + 1, first)}
                return Cue("at_most", k, k + 1) if near & {"liability", "liabilities"} else None
            if word == "at" and self.low(k + 2) == "rate":
                return None  # "the Maximum Sum at the rate which is 2%"
            linked = linked or word in {
                "of",
                "is",
                "be",
                "equal",
                "equals",
                "means",
                "mean",
                ":",
                "to",
            }
            if linked and word in _CAP_NOUNS:
                if self._counts_things(k + 1):
                    return None  # "a maximum of 12 pupils: $410"
                return Cue(_CAP_NOUNS[word], k, k + 1)
        return None

    # ---- purposes

    def _purpose_cues(self) -> list[tuple[int, int, str, float]]:
        cues = []
        i = 0
        while i < len(self.tokens):
            step = 1
            for words, name, strength in _PHRASES.get(self.low(i), ()):
                if all(self.low(i + n) == w for n, w in enumerate(words)):
                    cues.append((i, i + len(words), name, strength))
                    step = len(words)
                    break
            i += step
        self._starts = [c[0] for c in cues]
        return cues

    def purpose(self, amount: Amount) -> Cue:
        """Return what an amount is for."""
        if amount.form != "money" and self._is_inflation(amount.first):
            return Cue("other")
        said = self._said(amount)
        if said:
            return said
        headed = self._heading_purpose(amount)
        if headed:
            return headed
        opinions = self.opinions(amount.first, amount.last, amount.end, amount.form)
        bound = self.bound(amount.first, amount.last).label
        found = tuple(features(self.tokens, self.inside, amount, opinions, bound))
        ruled_out: set[str] = set()
        while True:
            answer = load_model().predict(iter(found), ruled_out)
            if self._has_word_for(answer[0]):
                return Cue(*answer)
            ruled_out.add(answer[0])

    def _heading_purpose(self, amount: Amount) -> Cue | None:
        """Read the heading of a column, such as "Project Cost" beside "Deposit"."""
        head = self.around.heading(amount.first)
        if head is None or head[1] - head[0] > 6 or amount.form != "money":
            return None
        lo, hi = bisect_left(self._starts, head[0]), bisect_left(self._starts, head[1])
        found = [c for c in self.cues[lo:hi] if c[1] <= head[1] and c[3] >= _TELLING]
        found = [c for c in found if c[2] not in _PERCENT_ONLY]
        if found:
            begin, end, name, _ = max(found, key=lambda c: (c[3], c[0]))
            return Cue(name, begin, end, _BY_RULE)
        for k in range(*head):
            if self.low(k) in {"cost", "costs", "budget", "expenditure"}:
                return Cue("expense", k, k + 1, _BY_RULE)
        return None

    def purpose_of_condition(self, first: int, purpose: Cue) -> Cue:
        """In "if sales exceed $5, the royalty is 12%", the $5 is not a royalty."""
        begin, end = self.around.condition(first)
        lo, hi = bisect_left(self._starts, begin), bisect_left(self._starts, end)
        inside = {name for _, _, name, _ in self.cues[lo:hi]} | {"financial_test"}
        if purpose.label in inside:
            return purpose
        last = first
        while self.inside.get(last) == first:
            last += 1
        joined = self.low(last) in {"in", "of", "for"} and self.low(last + 1) != "connection"
        if joined and self.forms.get(first) == "money":  # "less than $5,000 in Counsel's fees"
            for begin, end, name, _ in self.cues[lo:hi]:
                if last < begin < last + 6 and name not in _PERCENT_ONLY:
                    return Cue(name, begin, end, _BY_RULE)
        return Cue("other", probability=_BY_RULE)

    def _has_word_for(self, purpose: str) -> bool:
        """Tell whether the document has any word for this purpose."""
        if purpose not in _EVIDENCE:
            return True
        if purpose not in self._shown:
            self._words = self._words or self.text.casefold()
            self._shown[purpose] = bool(re.search(_EVIDENCE[purpose], self._words))
        return self._shown[purpose]

    def _said(self, amount: Amount) -> Cue | None:
        """Read the noun that belongs to the amount: "a civil penalty of $5", "a grant of $5"."""
        first = amount.first
        k = first - 1
        while k > first - 8 and self._same(k, first) and self.low(k) in _LINKS:
            k -= 1
        noun, before = self.low(k), self.low(k - 1)
        if k > 0 and self._same(k, first):
            if noun in _PENALTIES and before in _OFFICIAL:
                return Cue("penalty", k - 1, k + 1, _BY_RULE)
            if noun in {"grant", "grants"} and self.low(k + 1) == "of" and amount.form == "money":
                return Cue("grant", k, k + 1, _BY_RULE)
            if noun in {"charge", "fee"} and before in _LENDER_FEES:
                return Cue("fee", k - 1, k + 1, _BY_RULE)
            named = self._head(k, amount)
            if named:
                return Cue(named, k, k + 1, _BY_RULE)
        # "3% of salary into the pension fund"
        for k in range(amount.last, min(len(self.tokens), amount.last + 14)):
            if not self._same(k, first) or self.low(k) in {";", ","}:
                break
            if self.low(k) in {"to", "into"}:
                near = [self.low(n) for n in range(k + 1, k + 6)]
                for n, word in enumerate(near):
                    if word in _BENEFITS and near[n + 1 : n + 2] and near[n + 1] in _FUNDS:
                        return Cue("contribution", k + 1 + n, k + 3 + n, _BY_RULE)
        return None

    def _head(self, k: int, amount: Amount) -> str | None:
        """Return the purpose that the noun or verb beside an amount gives it."""
        noun, first = self.low(k), amount.first
        links = {self.low(n) for n in range(k + 1, first)}
        if noun in _GROWS and amount.form in {"percent", "bps"} and links & {"at", "of"}:
            return "adjustment"  # "the Rent shall escalate at 3% per annum"
        if noun in _REFUNDS and (links & {"of", "equal", "is", "be"} or not links):
            return "refund"
        if noun in {"credit", "credits"} and "of" in links and amount.form == "percent":
            return "discount"
        if noun in {"tax", "vat", "gst"} and links & {"at", "of"} and amount.form == "percent":
            return "tax"
        if noun in {"cost", "costs"} and self.low(k - 1) in {"that", "which"}:
            return "price"  # "flats that cost up to $95,000"
        if noun in _BONDS:
            named = self.low(k - 1) in _BOND_KINDS
            plural = noun in {"bonds", "guarantees"} and self.low(k - 3) in _BOND_KINDS
            return "security" if named or plural else None
        if noun in {"receive", "receives", "earns"} and amount.form == "money":
            near = self._scores(
                first, amount.last, amount.end, "money", self.tokens[first].sentence
            )
            return None if near else "compensation"
        if noun == "separately" and self.low(k - 1) == "sold":
            return "price"
        if noun in {"damages", "rent"} and "of" in links:
            return noun
        if noun == "income" and self.low(k - 1) in {"net", "gross", "operating", "taxable"}:
            return None  # what a business earned
        if noun in _WAGES and links & {"is", "be", "of"} and amount.form == "money":
            return "compensation"
        return None

    def _is_labelled(self, first: int) -> bool:
        """Tell whether a label of its own names the amount: "Final cleaning: $85"."""
        if self.low(first - 1) not in {":", *_DASHES}:
            return False
        k = first - 2
        while k >= 0 and k > first - 10 and self._same(k, first) and self.tokens[k].kind == "word":
            k -= 1
        named = first - 2 - k
        return named > 0 and (k < 0 or not self._same(k, first)) and self.low(k) != ":"

    def _is_inflation(self, i: int) -> bool:
        """Tell "inflation is assumed to be 3.4%", which nobody pays, from a rate that is due."""
        k = i - 1
        while k > i - 9 and self.low(k) in _ASSUMING:
            k -= 1
        return self.low(k) in {"inflation", "rpi", "cpi", "rpix", "cpih"} and self._same(k, i)

    def _same(self, a: int, b: int) -> bool:
        return self.tokens[a].sentence == self.tokens[b].sentence

    def opinions(self, first: int, last: int, base_end: int | None, form: str) -> dict[str, float]:
        """Return how strongly the word lists speak for each purpose."""
        sentence = self.tokens[first].sentence
        scores = self._scores(first, last, base_end, form, sentence)
        if not scores and sentence and not self._is_labelled(first):
            # "(i) $25,000 on or before 1 February": what it is for was said just before.
            scores = self._scores(first, last, base_end, form, sentence - 1)
        return scores

    def _scores(
        self, first: int, last: int, base_end: int | None, form: str, sentence: int
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        stop = max(last, base_end or last)
        lo = bisect_left(self._starts, first - _REACH)
        hi = bisect_right(self._starts, stop + _REACH)
        for begin, end, name, strength in self.cues[lo:hi]:
            if self.tokens[begin].sentence != sentence:
                continue
            if form == "money" and name in _PERCENT_ONLY:
                continue
            if form == "money" and name in {"interest", "late_charge"} and self.low(begin) == "per":
                continue
            if end <= first:
                gap = first - end
                crossed = sum(1 for k in range(end, first) if self.low(k) == ";")
                score = strength * 1.15 * 0.95**gap * 0.4**crossed
            elif begin < stop:
                # "the greater of $5m and 10% of the Fees" is a cap on liability, not a fee
                score = strength * _INSIDE.get(name, 0.75) * 0.97 ** max(0, begin - last)
            else:
                gap = begin - stop
                crossed = sum(1 for k in range(stop, begin) if self.low(k) in {";"})
                score = strength * 0.9 * 0.92**gap * 0.3**crossed
            scores[name] = max(scores.get(name, 0), score) + 0.15 * min(scores.get(name, 0), score)
        return scores
