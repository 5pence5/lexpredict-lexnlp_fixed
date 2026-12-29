"""Find caps on liability, and interest that a law sets, where no figure need be printed.

"The Supplier's total liability shall not exceed the Fees" sets a cap without printing a figure,
so it cannot be found from the amounts in the text. This reader starts from the word "liability"
instead, looks for the wording that limits it, and reads what follows: an amount, a formula, a
blank or a name. "Interest under the Late Payment of Commercial Debts (Interest) Act 1998" is a
rate of the same kind: the law gives the figure and the contract only names the law.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .expr import Const, Max, Min, Mul, Quantity, Var
from .phrases import ARTICLES
from .words import word_set

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from .expr import Expr
    from .formulas import Formula, FormulaReader
    from .read import Mention, Reader

__all__ = ["LiabilityCap", "LiabilityReader", "note_places", "statutory_interest"]

_SUBJECTS = word_set("liability liabilities liable")
# "tax liability" and "liability insurance" are not about what a party can be made to pay.
_OTHER_LIABILITY = word_set("tax taxes withholding contingent product public employer employers")
_NOT_THE_SUBJECT = word_set("insurance company companies partnership partnerships policy cover")
_CLAIMS = word_set("claim")  # "Unsecured Claims" are what an insolvent company owes
_OTHER_CLAIMS = word_set("insurance expense expenses")
_SCOPE_EDGES = word_set("for in respect of with regard relation to : , ; . and or as the case")
_NEGATIVES = word_set("not no neither nor never cannot")
_FACTS = word_set("did does do has have had")  # "did not exceed" reports something
_BE = word_set("be is are being")
_LIMITED = word_set("limited capped restricted")
_BIGGER = word_set("more greater excess")
_LEADS: tuple[tuple[str, ...], ...] = (
    ("in", "the", "aggregate"),
    ("in", "aggregate"),
    ("in", "total"),
    ("in", "any", "event"),
    ("in", "any", "case"),
    ("an", "amount", "equal", "to"),
    ("an", "amount", "equivalent", "to"),
    ("an", "aggregate", "amount", "equal", "to"),
    ("a", "sum", "equal", "to"),
    ("a", "sum", "equivalent", "to"),
    ("an", "amount", "not", "to", "exceed"),
    ("a", "maximum", "of"),
    ("a", "maximum", "amount", "of"),
    ("an", "aggregate", "of"),
    ("an", "amount", "of"),
    ("a", "sum", "of"),
    ("and", "will", "not", "exceed"),
    ("and", "shall", "not", "exceed"),
    (",",),
    (":",),
    ("[",),
    ("[", "to"),
)
_NAMED = word_set(
    "fee fees charge charges price prices amount amounts sum sums consideration compensation "
    "proceeds revenue revenues royalty royalties premium premiums payment payments cost costs "
    "value cap rent contribution contributions grant loan commission commissions remuneration "
    "payable paid"
)
_NOT_AN_AMOUNT = word_set(
    "extent scope terms following maximum minimum and or insurance set certain"
)
_FILLERS = word_set("a an the aggregate total amount sum of ( [ i a 1 us or )")
_CHOICES = word_set("greater lesser higher lower of ] , : b")
_SIZES = word_set("total aggregate maximum entire overall cumulative combined sole whole full")
_PERIODS = {"months": "month", "month": "month", "years": "year", "year": "year"}
_AFTER_PARTY = word_set(
    "under for on in arising shall will may must is to and whether hereunder howsoever , ( . with"
)
_NOT_A_PARTY = word_set("which amount losses that liability damages shall will not")
_TURNS = word_set("unless until if when except where")
_APOSTROPHES = ("'", "\u2019")
_POSSESSIVE = ("'s", "\u2019s")
_TAILS: tuple[tuple[str, ...], ...] = (
    ("to", "the", "extent", "it"),
    ("to", "the", "extent"),
    ("which",),
    ("that",),
    ("as",),
)
_NOTE_KINDS = word_set("explanatory drafting guidance drafter's")
_SAMPLE = re.compile(
    r"(?P<said>(?:(?<=[.;:(]\s)|(?<=[.;:(])|^[ \t]*)(?:for\s+example|by\s+way\s+of\s+(?:example|"
    r"illustration)|for\s+(?:the\s+)?purposes?\s+of\s+illustration)\b)"
    r"|^[ \t]*(?:(?:schedule|annex|exhibit|appendix|attachment)\s+\w{1,4}\s*[:.\u2013-]\s*)?"
    r"(?:(?:worked|illustrative|sample)\s+(?:examples?|calculations?|computations?|invoices?|forms?"
    r"|bills?)|examples?)\b(?:\s+\w{1,3}(?=[ \t]*[:\n])|\s+of\s+[^\n.;$]{1,50})?[ \t]*(?=:|\n|\Z)",
    re.IGNORECASE | re.MULTILINE,
)
_SENTENCE_END = re.compile(r"[.](?=\s+[A-Z(\d]|\s*\Z)|\n\s*\n")
_SAME_LINE = re.compile(r":[ \t]*\S")
_LINES = re.compile(r"[^\n]*(?:\n|\Z)")
_NEXT_PART = re.compile(
    r"(?:schedule|annex|exhibit|appendix|section|article|part)\b|\d+(?:\.\d+)*[.)]?\s+[A-Z]", re.I
)
_LAWS = word_set("act directive regulations legislation")
_NOT_A_CHARGE = word_set(
    "remedy purposes purpose exclude excluded excludes excluding not no without"
)
_LONGEST_CLAUSE = 160
_LONGEST_PARTY = 8


@dataclass(frozen=True, slots=True)
class LiabilityCap:
    """A limit on liability. All positions are token positions."""

    first: int
    last: int
    expr: Expr | None
    """What was read here, or ``None`` when another reader already found the amount."""
    words: tuple[int, int]
    party: tuple[int, int] | None
    is_draft: bool = False
    """The text offers a choice in square brackets, and only one of the options was read."""
    scope: tuple[int, int] | None = None
    """What the cap covers, when a list gives several caps: "damage to property"."""


def note_places(reader: Reader) -> list[tuple[int, int]]:
    """Return where notes to the drafter stand: "[Explanatory Note: the usual cap is £5]"."""
    low, tokens = reader.low, reader.tokens
    places: list[tuple[int, int]] = []
    for i, token in enumerate(tokens):
        if token.low not in {"note", "notes"} or (places and token.start < places[-1][1]):
            continue
        first = i - (low(i - 1) in _NOTE_KINDS)
        if low(first - 1) == "[" and (first < 2 or tokens[first - 2].kind != "sym"):
            depth, k = 1, i + 1
            while k < min(len(tokens), i + 600) and depth:
                depth += (low(k) == "[") - (low(k) == "]")
                k += 1
            if not depth:
                places.append((tokens[first - 1].start, tokens[k - 1].end))
        elif first < i and low(i + 1) in {":", "-", "\u2013"}:
            end = reader.text.find("\n", token.end)
            places.append((tokens[first].start, len(reader.text) if end < 0 else end))
    return sorted((*places, *_sample_places(reader.text)))


def _sample_places(text: str) -> Iterator[tuple[int, int]]:
    """Yield where worked examples and filled-in sample forms stand."""
    if not any(w in text for w in ("ample", "AMPLE", "llustrat", "LLUSTRAT")):
        return  # quicker than the pattern, and true of most contracts
    done = 0
    for m in _SAMPLE.finditer(text):
        if m.start() < done:
            continue
        begin = done = m.end()
        if m["said"]:  # "For example, if the rent is $900 ...": this sentence
            stop = _SENTENCE_END.search(text, begin)
            done = stop.start() + 1 if stop else len(text)
        elif _SAME_LINE.match(text, begin):
            done = text.find("\n", begin)  # "Example: the fee is $5"
            done = len(text) if done < 0 else done
        else:  # a heading, and the lines or the table under it
            for line in _LINES.finditer(text, begin, begin + 6000):
                words = line[0].strip()
                if (not words and done > begin + 1) or _NEXT_PART.match(words):
                    break
                done = line.end() if words else done
        yield m.start(), done


def statutory_interest(reader: Reader) -> Iterator[tuple[int, int, Var]]:
    """Yield "the Late Payment ... Act" with its tokens, where interest is charged under it."""
    low, tokens = reader.low, reader.tokens
    for i, token in enumerate(tokens):
        if token.low != "late" or low(i + 1) not in {"payment", "payments"}:
            continue
        near = range(i + 2, min(len(tokens), i + 14))
        law = next((k for k in near if low(k) in _LAWS and tokens[k].text[0].isupper()), None)
        if law is None or token.text == "late" or tokens[law].sentence != token.sentence:
            continue
        before = []
        for k in range(i - 1, max(-1, i - 30), -1):
            if tokens[k].sentence != token.sentence or low(k) == ";":
                break
            before.append(low(k))
        if "interest" not in before or _NOT_A_CHARGE & set(before):
            continue
        last = law + 1
        if low(last).isdigit() and len(low(last)) == 4:
            last += 1
        text = reader.text[token.start : tokens[last - 1].end]
        name = f"rate set by the {' '.join(text.split())}"
        yield i, last, Var(name, text, token.start, tokens[last - 1].end, hint="rate")


class LiabilityReader:
    """Finds the liability caps in one document."""

    def __init__(
        self,
        reader: Reader,
        mentions: Sequence[Mention],
        grammar: FormulaReader,
        formulas: Sequence[Formula],
    ) -> None:
        self.tokens = reader.tokens
        self.low = reader.low
        self.grammar = grammar
        found = {f.first: f.last for f in formulas}
        for m in mentions:
            if not any(f.first <= m.first < f.last for f in self._near(formulas, m.first)):
                found[m.first] = m.last
        self.known = sorted(found.items())
        self.starts = [first for first, _ in self.known]

    @staticmethod
    def _near(formulas: Sequence[Formula], i: int) -> Sequence[Formula]:
        k = bisect_left(formulas, i + 1, key=lambda f: f.first)
        return formulas[max(0, k - 1) : k]

    def caps(self) -> Iterator[LiabilityCap]:
        """Yield every cap, in order and without repeats."""
        done = 0
        for i, token in enumerate(self.tokens):
            if token.low not in _SUBJECTS | _CLAIMS or i < done or not self._is_subject(i):
                continue
            limit = self._limit_after(i)
            if limit is None:
                continue
            cue, k = limit
            limbs = self._limbs(k)
            for begin, end in limbs:
                cap = self._read_limb(i, cue, begin, end)
                if cap:
                    done = cap.last
                    yield cap
            cap = None if limbs else self._read(i, cue, k)
            if cap:
                done = cap.last
                yield cap

    def _limbs(self, k: int) -> list[tuple[int, int]]:
        """Return the parts of "limited to: (i) for damage to property, £5; (ii) otherwise, £9"."""
        k = self._skip_leads(k)
        if self._after_marker(k) == k:
            return []
        begins, j, sentence = [k], k + 1, self.tokens[k].sentence
        while j < min(len(self.tokens), k + 200) and self.tokens[j].sentence == sentence:
            inside = self._known_over(j)
            if inside:
                j = inside
                continue
            if self.low(j - 1) in {";", ",", "and", "or"} and self._after_marker(j) > j:
                begins.append(j)
            j += 1
        if len(begins) == 1:
            return []
        return [(self._after_marker(a), b) for a, b in zip(begins, [*begins[1:], j], strict=True)]

    def _after_marker(self, k: int) -> int:
        """Return the token after a list number such as "(i)" or "a)", or ``k`` without one."""
        j = k + (self.low(k) == "(")
        word = self.low(j)
        numbered = (len(word) == 1 and word.isalnum()) or (word and set(word) <= set("ivx"))
        return j + 2 if numbered and self.low(j + 1) == ")" else k

    def _known_over(self, k: int) -> int | None:
        """Return the end of the amount or formula that token ``k`` is in."""
        n = bisect_left(self.starts, k + 1) - 1
        return self.known[n][1] if n >= 0 and k < self.known[n][1] else None

    def _read_limb(self, i: int, cue: int, begin: int, end: int) -> LiabilityCap | None:
        """Read one part of a list of caps, and what that part covers."""
        n = bisect_left(self.starts, begin)
        if n == len(self.starts) or self.starts[n] >= end:
            return self._read(i, cue, begin)
        first, last = self.known[n]
        a, b = begin, first
        if b - a < 2:  # "(i) £5 for damage to property"
            a, b = last, end
        while a < b and self.low(a) in _SCOPE_EDGES:
            a += 1
        while a < b and self.low(b - 1) in _SCOPE_EDGES:
            b -= 1
        scope = (a, b) if a < b else None
        return LiabilityCap(first, last, None, (cue, cue + 1), self._party(i), scope=scope)

    def _is_subject(self, i: int) -> bool:
        if self.low(i) in _CLAIMS:  # "the claim shall not exceed the Price"
            near = [self.low(k) for k in range(i + 1, i + 14)]
            return "exceed" in near and self.low(i - 1) not in _OTHER_CLAIMS
        if self.low(i - 1) in _OTHER_LIABILITY or self.low(i + 1) in _NOT_THE_SUBJECT:
            return False
        return not (self.low(i - 1) == "limited" and self.low(i) == "liability")

    def _limit_after(self, i: int) -> tuple[int, int] | None:
        """Return the words that limit the liability named at token ``i``."""
        sentence, depth, turn, seen = self.tokens[i].sentence, 0, i, 0
        unclosed = self._unclosed(i)
        for k in range(i + 1, min(len(self.tokens), i + 3 * _LONGEST_CLAUSE)):
            word = self.low(k)
            if self.tokens[k].sentence != sentence or word == ";":
                return None
            if k not in unclosed:
                depth += (word == "(") - (word == ")")
            if depth > 0:
                continue
            seen += 1
            if seen > _LONGEST_CLAUSE:
                return None
            if word in _TURNS and self.low(k + 1) != "any":
                turn = k  # "not liable unless the losses exceed $5" is a threshold
            after = k + 1 + (self.low(k + 1) == "[")
            if word in _LIMITED and self.low(after) in {"to", "at"}:
                if self._is_limited(k):
                    return k, after + 1
            elif word == "exceed":
                if self._is_denied(turn, k):
                    return k, k + 1
            elif (
                word in _BIGGER
                and self.low(k + 1) in {"than", "of"}
                and (self.low(i) == "liable" or self.low(k - 1) in {"be", "not", "no", "in"})
                and self._is_denied(turn, k)
            ):
                return k, k + 2
        return None

    def _unclosed(self, i: int) -> set[int]:
        """Return the opening brackets after token ``i`` that its sentence never closes."""
        opened: list[int] = []
        for k in range(i + 1, min(len(self.tokens), i + 3 * _LONGEST_CLAUSE)):
            if self.tokens[k].sentence != self.tokens[i].sentence:
                break
            if self.low(k) == "(":
                opened.append(k)
            elif self.low(k) == ")" and opened:
                opened.pop()
        return set(opened)

    def _is_limited(self, k: int) -> bool:
        """Tell "shall be limited to" from "including but not limited to"."""
        for j in range(k - 1, k - 5, -1):
            if self.low(j) in _BE:
                if self.low(j - 1) in {"can", "could", "may", "might"}:
                    return False  # a note on what is possible
                return self.low(j + 1) not in _NEGATIVES and self.low(j - 1) not in _NEGATIVES
            if self.low(j) in _NEGATIVES | {",", "("}:
                return False
        return False

    def _is_denied(self, i: int, k: int) -> bool:
        """Tell "shall not exceed" and "in no event shall ... exceed" from "may exceed"."""
        for j in range(k - 1, max(i, k - 10), -1):
            if self.low(j) in _FACTS or self.low(j) == "may":
                return False
            if self.low(j) in _NEGATIVES:
                return self.low(j - 1) not in _FACTS
        if self.low(i) in _TURNS:
            return False
        sentence = self.tokens[i].sentence
        for j in range(i, max(-1, i - 30), -1):
            if self.tokens[j].sentence != sentence or self.low(j) == ";":
                return False
            if self.low(j) in {"no", "neither", "not", "nor"}:
                return True
        return False

    def _read(self, i: int, cue: int, k: int) -> LiabilityCap | None:
        """Read what the liability is limited to, from token ``k``."""
        stop = min(len(self.tokens), k + 90)
        k = self._skip_leads(k)
        draft = any(self.low(j) == "[" for j in range(cue, k))
        if k >= stop:
            return None
        party = self._party(i)
        n = bisect_left(self.starts, k)
        near = self.known[max(0, n - 1) : n + 1]
        for first, last in near:
            between = {self.low(j) for j in range(k, min(first, k + 6))}
            near_enough = k <= first <= k + 5 and between <= _FILLERS
            if k <= first <= k + 20 and "[" in {self.low(j) for j in range(cue, first)}:
                between = {self.low(j) for j in range(k, first)}
                near_enough = near_enough or between <= _FILLERS | _CHOICES
                draft = draft or near_enough
            if first <= k < last or near_enough:
                return LiabilityCap(first, last, None, (cue, k), party, draft)
        read = self._blank(k) or self._some_months(k) or self._choice(k, stop)
        read = read or self._named(k, stop)
        if read is None:
            return None
        expr, last = read
        return LiabilityCap(k, last, expr, (cue, k), party, draft)

    def _skip_leads(self, k: int) -> int:
        moved = True
        while moved:
            moved = False
            for lead in _LEADS:
                if all(self.low(k + n) == word for n, word in enumerate(lead)):
                    k += len(lead)
                    moved = True
        return k

    def _blank(self, k: int) -> tuple[Expr, int] | None:
        """Read "[***]" and "[ * ] Euros"."""
        if self.tokens[k].kind != "blank":
            return None
        named = self.grammar.reader.currency_at(k + 1, before_number=False)
        last = named.end if named else k + 1
        token = self.tokens[k]
        unit = named.code if named else None
        return Var("blank", token.text, token.start, token.end, hint="blank", unit=unit), last

    def _some_months(self, k: int) -> tuple[Expr, int] | None:
        """Read "12 months' Fees" and "twelve (12) months of the Charges"."""
        start = k + (self.low(k) in ARTICLES)
        number = self.grammar.reader.number_at(start)
        if number is None:
            return None
        k = number.end
        if self.low(k) == "(" and self.low(k + 2) == ")":
            k += 3
        period = _PERIODS.get(self.low(k).removesuffix("'s").removesuffix("\u2019s"))
        if period is None:
            return None
        k += 1
        while self.low(k) in {*_APOSTROPHES, *_POSSESSIVE, "s", "of", "the", "worth"}:
            k += 1
        noun = self.grammar.noun_at(k, k + 20, listed=False)
        if noun is None or not isinstance(noun.expr, Var) or not self._is_value(k, noun.end):
            return None
        name = f"{period}ly {noun.expr.name}"
        text = noun.expr.text
        monthly = Var(name, text, noun.expr.start, noun.expr.end, period=period)
        return Mul((Const(Quantity(number.value)), monthly)), noun.end

    def _choice(self, k: int, stop: int) -> tuple[Expr, int] | None:
        """Read "the lower of its insurance cover and the Grant", where nothing has a figure."""
        first = k + (self.low(k) in ARTICLES)
        if self.low(first) not in {"greater", "higher", "lesser", "lower"}:
            return None
        found = self.grammar.term_at(k, stop)
        if found is None or not isinstance(found.expr, Max | Min):
            return None
        return found.expr, found.end

    def _named(self, k: int, stop: int) -> tuple[Expr, int] | None:
        noun = self.grammar.noun_at(k, self._stop_before_figures(k, stop), listed=False)
        if noun is None or not isinstance(noun.expr, Var) or not self._is_value(k, noun.end):
            return None
        last, name = noun.end, noun.expr.name
        for tail in _TAILS:  # the words after "which" were not read
            size = len(tail)
            if last - size > k and tuple(self.low(last - size + n) for n in range(size)) == tail:
                last -= size
                name = re.sub(rf"\s+{' '.join(tail)}$", "", name, flags=re.IGNORECASE)
                break
        start, end = self.tokens[k].start, self.tokens[last - 1].end
        text = self.grammar.reader.text[start:end]
        return replace(noun.expr, name=name, text=text, start=start, end=end), last

    def _stop_before_figures(self, k: int, stop: int) -> int:
        """Return where a name must end so that it does not run into the next amount."""
        n = bisect_left(self.starts, k)
        if n == len(self.starts) or self.starts[n] >= stop:
            return stop
        stop, depth = self.starts[n], 0
        for j in range(stop - 1, k, -1):
            depth += (self.low(j) == ")") - (self.low(j) == "(")
            if depth < 0:
                return j  # "the Price (provided that ... 15%"
        return stop

    def _is_value(self, first: int, last: int) -> bool:
        while first < last and self.low(first) in ARTICLES:
            first += 1
        words = [self.low(k) for k in range(first, min(last, first + 9))]
        if not words or words[0] in _NOT_AN_AMOUNT:
            return False
        if words[0].endswith("ing") and not self.tokens[first].text.istitle():
            return False  # "paying its share", but not "the Funding Contribution"
        return bool(_NAMED & set(words))

    # ---- whose liability

    def _party(self, i: int) -> tuple[int, int] | None:
        """Return the words that say whose liability it is, when they are plain."""
        found = self._party_words(i)
        if found is None:
            return None
        first, last = found
        while last > first and self.low(last - 1) in {"as", "then", "hereunder"}:
            last -= 1
        words = {self.low(k) for k in range(first, last)}
        return None if not words or words & _NOT_A_PARTY else (first, last)

    def _party_words(self, i: int) -> tuple[int, int] | None:
        if self.low(i) == "liable":
            return self._subject_of_liable(i)
        if self.low(i + 1) == "of":
            last = i + 2
            while last < i + 2 + _LONGEST_PARTY and self.low(last) not in _AFTER_PARTY:
                last += 1
            named = self.low(last) in _AFTER_PARTY and last > i + 2
            return (i + 2, last) if named else None
        k = i - 1
        while self.low(k) in _SIZES or (self.low(k) in {"and", ","} and self.low(k - 1) in _SIZES):
            k -= 1
        if self.low(k) in {"its", "their", "our", "your", "his", "her"}:
            return k, k + 1
        last = k + 1
        if self.low(k) in _APOSTROPHES:
            k -= 1  # "the Parties' liability"
        elif not self.low(k).endswith(_POSSESSIVE):
            return None
        first = k + 1
        while first > max(0, k - 5) and self.tokens[first - 1].kind == "word":
            word = self.low(first - 1)
            if word in {"shall", "will", "that", "and", "event", "case", "of", "circumstances"}:
                break
            first -= 1
            if word in ARTICLES | {"each", "either", "neither", "any"}:
                break
        return (first, last) if first < last else None

    def _subject_of_liable(self, i: int) -> tuple[int, int] | None:
        k = i - 1
        while k > i - 6 and self.low(k) in _NEGATIVES | {"be", "is", "are", "in", "any", "event"}:
            k -= 1
        if self.low(k) in {"shall", "will"}:
            first = k
            while first > max(0, k - _LONGEST_PARTY) and self.tokens[first - 1].kind == "word":
                word = self.low(first - 1)
                if word in {"that", "and", "event", "circumstances", "case", "but"}:
                    break
                first -= 1
                if word in ARTICLES | {"each", "either", "neither", "any"}:
                    break
            if first < k:
                return first, k
        if self.low(i - 1) == "be" and self.tokens[i - 2].kind == "word":
            # "in no event shall the Supplier be liable"
            first = i - 1
            while first > max(0, i - _LONGEST_PARTY) and self.tokens[first - 1].kind == "word":
                if self.low(first - 1) in {"shall", "will"}:
                    return (first, i - 1) if first < i - 1 else None
                first -= 1
        return None
