"""What an amount is for, and which way it limits.

Two independent answers for every amount: ``bound`` (is it a cap, a floor, a trigger, or simply the
figure) and ``purpose`` (liability, rent, royalty and so on). Both come from the words around it,
and
both say which words decided.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from .purpose import Amount, features, load_model
from .read import Mention, Reader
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
}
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


_PHRASES, PURPOSES = _load_purposes()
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


class MeaningReader:
    """Answers both questions for amounts in one document."""

    def __init__(self, reader: Reader, mentions: Sequence[Mention]) -> None:
        self.tokens = reader.tokens
        self.low = reader.low
        self.inside: dict[int, int] = {}
        for m in mentions:
            for k in range(m.first, m.last):
                self.inside[k] = m.first
        self.forms = {m.first: m.form for m in mentions}
        self.cues = self._purpose_cues()

    # ---- bounds

    def bound(self, first: int, last: int) -> Cue:
        """Return which way the amount at these tokens limits."""
        cue = self._before(first) or self._after(last) or self._named_limit(first)
        return cue or self._shared(first) or self._over_list(first) or Cue("exact")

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
                return self._before(k - 2 if named else k)
            if word in _LIST_ENDS:
                return None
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
        while k > first - 9 and k >= 0 and self.tokens[k].sentence == self.tokens[first].sentence:
            if k in self.inside:
                begin = self.inside[k]
                return begin if joined and self.forms[begin] == form else None
            joined = joined or self.low(k) in {"and", "/", "or"}
            if self.low(k) in _BEFORE_LAST | {";", ".", "is", "shall", "will", "if"} or (
                self.low(k) == "of" and joined is False
            ):
                return None
            k -= 1
        return None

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
                    if hit and not (
                        steps > 1 and size == 1 and word in {"over", "under", "above", "about"}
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
            if word not in _FILLERS:
                return None
            k -= 1
            steps += 1
        return None

    def _negated(self, begin: int, reach: int) -> bool:
        """Read "shall not in any event exceed", "in no event shall the Fee be more than"."""
        beyond = False  # past "to the extent", only "not liable" still counts
        for j in range(begin - 1, max(-1, begin - 1 - reach), -1):
            word = self.low(j)
            if self.tokens[j].sentence != self.tokens[begin].sentence or word in _CLAUSE_BREAKS:
                return False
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

    def _forbids(self, j: int) -> bool:
        """Tell "shall not charge ...", which limits what follows, from "shall not apply to ..."."""
        return self.low(j - 1) in _DUTIES and self.low(j + 1) not in _NOT_FORBIDDING

    def _after(self, last: int) -> Cue | None:
        for phrase, label in _AFTER.items():
            if all(self.low(last + n) == w for n, w in enumerate(phrase)):
                return Cue(label, last, last + len(phrase))
        return None

    def _named_limit(self, first: int) -> Cue | None:
        """Read "the Minimum Fee is $5,000", "a maximum annual fee of $5,000"."""
        sentence = self.tokens[first].sentence
        linked = False
        for k in range(first - 1, max(-1, first - 13), -1):
            word = self.low(k)
            if (
                self.tokens[k].sentence != sentence
                or k in self.inside
                or word in {",", ";", "and", "or", "."}
            ):
                return None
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
        opinions = self.opinions(amount.first, amount.last, amount.end, amount.form)
        bound = self.bound(amount.first, amount.last).label
        found = features(self.tokens, self.inside, amount, opinions, bound)
        return Cue(*load_model().predict(found))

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
        if not scores and sentence:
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
