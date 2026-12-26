"""Turns text into comparable tokens, each with its place in the original.

Two passages that say the same thing in the usual interchangeable ways, such as
"thirty (30) days prior to" and "30 days before", give the same token keys.
"""

# ruff: noqa: SIM905 - word lists read better as text

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from functools import lru_cache
from operator import attrgetter

from lexnext import DateValue, DurationValue, Extraction, MoneyValue, NumberValue, PercentValue
from lexnext.compare.figures import DIGITS, GROUPED_PRICE, Figure, digits, signed_start
from lexnext.compare.layout import page_numbers
from lexnext.compare.lexicon import BRITISH, FUNCTION_WORDS, OPERATORS, PRONOUNS, SYNONYMS

type Value = MoneyValue | PercentValue | DurationValue | DateValue | NumberValue

UNITS = {"minute", "hour", "day", "week", "fortnight", "month", "quarter", "year"}
_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORDS = {w: i for i, w in enumerate(_ONES)} | {w: 20 + 10 * i for i, w in enumerate(_TENS)}
_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 10**6,
    "billion": 10**9,
    "k": 1000,
    "m": 10**6,
    "mm": 10**6,
    "bn": 10**9,
}
_MONTHS = {
    name: i + 1
    for i, name in enumerate(
        "january february march april may june july august september october november "
        "december".split()
    )
} | {
    name: i + 1 for i, name in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())
}
_CURRENCIES = {
    "$": None,
    "us$": "USD",
    "usd": "USD",
    "c$": "CAD",
    "cad": "CAD",
    "a$": "AUD",
    "aud": "AUD",
    "\u00a3": "GBP",
    "gbp": "GBP",
    "\u20ac": "EUR",
    "eur": "EUR",
    "\u00a5": "JPY",
    "\u20b9": "INR",
    "s$": "SGD",
    "hk$": "HKD",
    "nz$": "NZD",
    "r$": "BRL",
    "chf": "CHF",
    "dollar": None,
    "pound": "GBP",
    "euro": "EUR",
}

_WORD_NUMBER = (
    r"(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty"
    r"|ninety|hundred|thousand|million|billion)(?:[\s-]+(?:and\s+)?(?=[a-z])|\b)){1,14}+"
)
_MONTH = r"(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b\.?"
_NUMBER = rf"(?:{_WORD_NUMBER}[^\S\t]*\(\s*(?:{DIGITS})\s*\)|(?:{DIGITS})|{_WORD_NUMBER})"
_SCALE = r"(?:\s*(?:million|billion|thousand|bn|mm|[mk])\b)?"
_SYMBOL = (
    r"(?:\b(?:US|C|A|S|HK|NZ|R)\$|\$|[\u00a3\u20ac\u00a5\u20b9]|\b(?:USD|GBP|EUR|CAD|AUD|CHF)\b)"
)

_LABEL_REF = (
    r"(?:\d{1,3}(?:\.\d{1,3})*(?:\s?\([a-zA-Z0-9]{1,5}\))*|\([a-zA-Z0-9]{1,5}\)(?:\([a-zA-Z0-9]{1,5}\))*"
    r"|[IVXLC]{1,7}\b|[A-Z]\b(?!['\u2019]))"
)
_REF_WORD = (
    r"(?:section|clause|article|paragraph|sub-?section|sub-?clause|sub-?paragraph|schedule|exhibit"
    r"|annex|appendix|attachment|part)s?"
)

# The heading some drafters repeat after a reference: Section 8.4 (Exceptions).
_REF_TITLE = r"(?:\s\([A-Z][^()\n]{2,60}\))?"

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "blank",
        re.compile(
            r"\[\s*(?:[\u25cf\u2022*_.\s]*|[A-Z][A-Z0-9 ,'\u2019/&.\-]+"
            r"|(?i:insert|enter|specify|number|name"
            r"|date|amount|address|party|state|jurisdiction)\b[^\]\n]{0,60})\s*\]|_{3,}|\{\{[^}\n]{1,60}\}\}"
        ),
    ),
    (
        "date",
        re.compile(
            rf"\b(?:(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?(?P<m1>{_MONTH}),?\s+(?P<y1>\d{{4}})"
            rf"|(?P<m2>{_MONTH})\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<y2>\d{{4}}))?\b"
            rf"|(?P<d4>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?(?P<m4>{_MONTH})"
            rf"|(?P<m3>{_MONTH})\s+(?P<y3>\d{{4}})"
            r"|(?P<iso>\d{4}-\d{2}-\d{2}))",
            re.I,
        ),
    ),
    (
        "money",
        re.compile(
            rf"(?:{_WORD_NUMBER}\s*(?:U\.?S\.?\s+)?(?:dollars?|pounds?|euros?)?\s*\(\s*)?"
            rf"(?P<symbol>{_SYMBOL})\s*(?P<minus>[-\u2212])?"
            rf"(?P<amount>{GROUPED_PRICE}|{DIGITS})(?P<scale>{_SCALE})(?:\s*\))?"
            rf"|(?<!\d)(?P<amount2>{GROUPED_PRICE}|{_NUMBER})(?P<scale2>{_SCALE})\s*(?:U\.?S\.?\s+)?"
            r"(?P<name>dollars?|pounds?(?:\s+sterling)?|euros?|USD|GBP|EUR)\b",
            re.I,
        ),
    ),
    (
        "percent",
        re.compile(
            rf"{_WORD_NUMBER}\s*(?:per\s?cent(?:um)?)?\s*\(\s*(?P<p1>{DIGITS})\s*(?:%|per\s?cent)?\s*\)"
            rf"\s*(?:%|per\s?cent(?:um)?\b)|{_WORD_NUMBER}\s*per\s?cent(?:um)?\s*\(\s*(?P<p2>{DIGITS})\s*%?\s*\)"
            rf"|{_WORD_NUMBER}\s*\(\s*(?P<p5>{DIGITS})\s*%\s*\)"
            rf"|(?P<p3>{DIGITS})\s*(?:%|per\s?cent(?:um)?\b)|(?P<p4>{_WORD_NUMBER})\s*per\s?cent(?:um)?\b",
            re.I,
        ),
    ),
    (
        "duration",
        re.compile(
            rf"(?<!\w)(?P<count>half\s+(?:an?\s+)?(?=[a-z])|{_NUMBER}|(?<!once\s)(?<!twice\s)(?<!times\s)an?(?=\s+(?:period\s+of\s+)?(?:year|month|week|fortnight)\b))[\s-]*"
            r"(?:(?P<how>full|further|additional|successive|clear)\s+)?"
            r"(?:(?P<adj>consecutive|calendar|business|working|banking)[\s-]+)?"
            r"(?P<unit>minute|hour|day|week|fortnight|month|quarter|year)(?:\(s\)|s)?['\u2019]?(?![\w])",
            re.I,
        ),
    ),
    (
        "reference",
        re.compile(
            rf"\b(?i:(?P<rword>{_REF_WORD}))\s+(?P<labels>{_LABEL_REF}{_REF_TITLE}"
            rf"(?:\s*(?:,\s*(?:and|or)?|and|or|to|through|-|\u2013)\s*{_LABEL_REF}{_REF_TITLE})*)"
        ),
    ),
    ("url", re.compile(r"\bhttps?://[^\s)>\]]+|\bwww\.[^\s)>\]]+", re.I)),
    # Points on a map, telephone numbers and codes such as "X-B-3" are names, not amounts.
    (
        "code",
        re.compile(
            r"\d{1,3}\s?[\u00b0\u00ba]\s?\d{1,2}\s?['\u2019\u2032\u00b0]\s?\d[\d.]*\s?"
            r"(?:[\"\u201d\u2033]|'')?(?:\s?[NSEW]\b)?"
            r"|\+\d[\d ()\-]{6,}\d\b|(?<![\w-])\(?\d{3,5}\)?[ \-]\d{3,4}[ \-]\d{3,4}(?![\w-])"
            r"|(?<![\w-])(?=[\dA-Z/\-]*\d)(?=[\dA-Z/\-]*[A-Z])(?:[A-Z]{1,3}\d*|\d+[A-Z]{0,2})"
            r"(?:[\-/](?:[A-Z]{1,3}\d*|\d+[A-Z]{0,2}))+(?![\w-])"
        ),
    ),
    ("count", re.compile(rf"(?<!\w){_WORD_NUMBER}[^\S\t]*\(\s*(?:{DIGITS})\s*\)", re.I)),
    # A list number inside a paragraph, such as "(ii)". It orders text and means nothing.
    ("list", re.compile(r"\((?:[a-z]|[ivx]{1,5}|\d{1,2})\)|(?<=\s)[ivx]{1,4}\)")),
    ("number", re.compile(rf"(?<!\w){_NUMBER}(?!\w)", re.I)),
    # Signs that can turn a statement round: comparisons, ticked boxes, a minus before money.
    (
        "sign",
        re.compile(
            r"[<>\u2264\u2265\u00b1\u2260\u2610-\u2612\u2713\u2714\u2717\u2718]"
            r"|-(?=(?:US|C|A)?[$\u00a3\u20ac])|\((?=[$\u00a3\u20ac][\d,.]+\))"
        ),
    ),
    ("word", re.compile(r"(?:[Nn]on-)?[^\W_]+(?:['\u2019][^\W_]+)*")),
)


@dataclass(frozen=True, slots=True)
class Token:
    """A word, value or reference and where it is."""

    start: int
    end: int
    key: str
    """Equal keys mean the same thing."""
    kind: str
    value: Value | None = None
    refs: tuple[str, ...] = ()
    """For a reference, the labels it names."""
    capital: bool = False
    cell: bool = False
    """A table price or percentage, whose unit can come from the heading."""

    @property
    def light(self) -> bool:
        """Whether the token carries no meaning of its own."""
        return self.kind == "word" and self.key in FUNCTION_WORDS and self.key not in OPERATORS


def _number(text: str) -> Decimal | None:
    inner = re.search(r"\(\s*([\d,.]+)\s*\)", text)
    raw = inner[1] if inner else text.strip()
    if raw[0].isdigit() or raw[0] == ".":
        return digits(raw)
    return _spelled_number(raw)


def _spelled_number(raw: str) -> Decimal | None:
    total = current = 0
    for word in re.findall(r"[a-z]+", raw.lower()):
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in _SCALES:
            total += max(current, 1) * _SCALES[word]
            current = 0
        elif word != "and":
            return None
    return Decimal(total + current)


_BOTH = re.compile(
    rf"(?P<words>{_WORD_NUMBER})[^()\d]{{0,20}}\([^\d)]{{0,6}}(?P<digits>{DIGITS})", re.I
)


def _times(amount: Decimal, factor: int) -> Decimal:
    """Scale a figure exactly, even when the caller uses a low decimal precision."""
    if factor == 1:
        return amount
    with localcontext(prec=len(amount.as_tuple().digits) + len(str(factor))):
        return amount * factor


def _contradiction(text: str) -> str:
    """Return a mark for "sixty (30) days", where words and figures disagree."""
    both = _BOTH.match(text)
    if both is None:
        return ""
    words, figures = _spelled_number(both["words"]), digits(both["digits"])
    if (
        words is None
        or words == figures
        or words in {_times(figures, 1000), _times(figures, 10**6)}
    ):
        return ""
    return f"!{words}"


def _scaled(number: str, scale: str | None) -> Decimal | None:
    amount = _number(number)
    factor = _SCALES.get((scale or "").strip().lower(), 1)
    return None if amount is None else _times(amount, factor)


def _date(match: re.Match[str]) -> DateValue | None:
    if match["iso"]:
        year, month, day = (int(part) for part in match["iso"].split("-"))
    else:
        name = match["m1"] or match["m2"] or match["m3"] or match["m4"]
        month = _MONTHS[name.lower().rstrip(".")]
        raw_year = match["y1"] or match["y2"] or match["y3"]
        raw_day = match["d1"] or match["d2"] or match["d4"]
        try:
            return DateValue(
                year=int(raw_year) if raw_year else None,
                month=month,
                day=int(raw_day) if raw_day else None,
            )
        except ValueError:
            return None
    try:
        return DateValue(year=year, month=month, day=day)
    except ValueError:
        return None


def _value(kind: str, m: re.Match[str]) -> Value | None:
    if kind == "date":
        return _date(m)
    if kind == "money":
        amount = _scaled(m["amount"] or m["amount2"], m["scale"] or m["scale2"])
        name = (m["symbol"] or m["name"]).lower().split()[0]
        if name not in _CURRENCIES:
            name = name.rstrip("s")
        return None if amount is None else MoneyValue(amount, _CURRENCIES.get(name))
    if kind == "percent":
        amount = _number(m["p1"] or m["p2"] or m["p5"] or m["p3"] or m["p4"])
        return None if amount is None else PercentValue(amount)
    if kind == "duration":
        raw = m["count"].lower()
        fixed = {"a": Decimal(1), "an": Decimal(1), "half": Decimal("0.5")}
        amount = fixed.get(raw.split()[0]) or _number(m["count"])
        unit = m["unit"].lower()
        if amount is None:
            return None
        if unit == "fortnight":
            unit, amount = "week", _times(amount, 2)
        business = (m["adj"] or "").lower() in {"business", "working", "banking"}
        return DurationValue(amount, unit, business=business)
    amount = _number(m[0])
    return None if amount is None else NumberValue(amount)


def show_value(value: Value) -> str:
    """Write a value the way a person would."""
    if isinstance(value, MoneyValue):
        sign = {"USD": "US$", "GBP": "\u00a3", "EUR": "\u20ac", None: "$"}.get(value.currency)
        amount = f"{value.amount.copy_abs():,f}"
        price = f"{sign}{amount}" if sign else f"{value.currency} {amount}"
        return "-" + price if value.amount < 0 else price
    if isinstance(value, PercentValue):
        return f"{value.percent:f}%"
    if isinstance(value, DurationValue):
        plural = "" if value.count == 1 else "s"
        kind = "business " if value.business else ""
        return f"{value.count:f} {kind}{value.unit}{plural}"
    if isinstance(value, NumberValue):
        return f"{value.amount:,f}"
    names = [n.capitalize() for n in list(_MONTHS)[:12]]
    parts = [str(value.day)] if value.day else []
    parts += [names[value.month - 1]] if value.month else []
    return " ".join([*parts, str(value.year)] if value.year else parts)


_KEEP_S = frozenset("""business always thus this various previous basis analysis process access loss
    address express less unless pass discuss possess across gross plus status whereas yes class
    goods damages premises terms means proceeds arrears""".split())  # fmt: skip


_IRREGULAR = {
    "paid": "pay", "made": "make", "given": "give", "gave": "give", "sent": "send",
    "done": "do", "kept": "keep", "taken": "take", "borne": "bear", "built": "build",
    "sold": "sell", "bought": "buy", "shown": "show", "held": "hold", "brought": "bring",
    "withheld": "withhold", "undertaken": "undertake", "chosen": "choose", "met": "meet",
    "begun": "begin", "arisen": "arise", "lent": "lend", "lost": "lose", "set": "set",
}  # fmt: skip


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    """Reduce a lower-case word to a form shared by its inflections."""
    word = _IRREGULAR.get(BRITISH.get(word, word), word)
    if len(word) > 5 and word.endswith(("ise", "ised", "ises", "ising", "isation")):
        word = re.sub(r"is(e|ed|es|ing|ation)$", r"iz\1", word)
    if len(word) <= 3 or word in _KEEP_S:
        return word
    if word.endswith("ies"):
        word = word[:-3] + "y"
    elif word.endswith(("sses", "shes", "ches", "xes", "zes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for ending in ("ing", "ed"):
        base = word[: -len(ending)]
        if word.endswith(ending) and len(base) >= 3 and re.search(r"[aeiouy]", base):
            if base[-1] == base[-2] and base[-1] not in "ls":
                base = base[:-1]
            word = base[:-1] + "y" if base[-1] == "i" else base
            break
    word = BRITISH.get(word, word)
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def _phrases() -> dict[str, list[tuple[tuple[str, ...], str]]]:
    table: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for group in SYNONYMS:
        key = group[0]
        for phrase in group:
            words = tuple(re.findall(r"[a-z]+", phrase))
            table.setdefault(words[0], []).append((words, key))
    for options in table.values():
        options.sort(key=lambda option: -len(option[0]))
    return table


_PHRASES = _phrases()
STEMMED = {
    stem(group_word): group[0]
    for group in SYNONYMS
    for group_word in group
    if " " not in group_word and group_word not in {"further", "can", "means", "following"}
}


def term_key(term: str) -> str:
    """Return the key of a defined term, the same for singular and plural."""
    return "term:" + " ".join(stem(w) for w in term.lower().split())


def _negative(value: MoneyValue | PercentValue) -> MoneyValue | PercentValue:
    if isinstance(value, MoneyValue):
        return replace(value, amount=value.amount.copy_abs().copy_negate())
    return replace(value, percent=value.percent.copy_abs().copy_negate())


class Tokenizer:
    """Tokenizes one document, given its defined terms and party names."""

    def __init__(
        self,
        terms: Iterable[str],
        facts: Sequence[Extraction[object]] = (),
        *,
        cells: Sequence[Figure] = (),
    ) -> None:
        names = sorted({t for t in terms if t.strip()}, key=lambda t: (-len(t), t))
        self._terms: re.Pattern[str] | None = None
        if names:
            forms = [r"\s+".join(map(re.escape, name.split())) for name in names]
            forms += [
                r"\s+".join(map(re.escape, n.upper().split())) for n in names if n != n.upper()
            ]
            forms += [f + "s" for f in forms if f[-1] not in "sS"]
            forms.sort(key=len, reverse=True)
            self._terms = re.compile(rf"(?<!\w)(?:{'|'.join(forms)})(?:['\u2019]s?)?(?!\w)")
        self._facts = sorted(
            (f for f in facts if isinstance(f.value, Value.__value__)), key=lambda f: f.start
        )
        self._cells = cells

    def _cell(self, start: int, end: int) -> Figure | None:
        """Return the complete table figure holding these digits, if any."""
        i = bisect_right(self._cells, start, key=attrgetter("start")) - 1
        if i < 0 or self._cells[i].end < end:
            return None
        return self._cells[i]

    def _given(self, text: str, start: int, end: int) -> Iterable[Token]:
        """Prefer supplied values and account for a sign just outside a supplied span."""
        if not self._facts and not self._cells:
            return
        key = attrgetter("start")
        first = bisect_left(self._facts, start, key=key)
        last = bisect_left(self._facts, end, lo=first, key=key)
        for fact in self._facts[first:last]:
            if fact.end > end:
                continue
            value, a, b = fact.value, fact.start, fact.end
            assert isinstance(value, Value.__value__)  # noqa: S101
            in_table = False
            if isinstance(value, MoneyValue | PercentValue):
                cell = self._cell(a, b)
                if cell and start <= cell.start and cell.end <= end:
                    # A fact for "$5" cannot stand in for the whole cell "($500)".
                    rest = text[cell.start : a] + text[b : cell.end]
                    if any(ch.isdecimal() for ch in rest):
                        continue
                    a, b = cell.start, cell.end
                    in_table = True
                    if cell.negative:
                        value = _negative(value)
                elif (left := signed_start(text, start, a)) < a:
                    value, a = _negative(value), left
            yield _valued(a, b, value, cell=in_table)
        first = bisect_left(self._cells, start, key=key)
        last = bisect_left(self._cells, end, lo=first, key=key)
        for cell in self._cells[first:last]:
            if cell.end <= end:
                yield _valued(cell.start, cell.end, cell.value, cell=True)

    def __call__(self, text: str, start: int, end: int) -> list[Token]:
        """Return the tokens of ``text[start:end]``, with positions in ``text``."""
        found: list[Token] = []
        taken = bytearray(end - start)
        for a, b in page_numbers(text):
            if start <= a and b <= end:
                # A column of rising prices can look like the page numbers in a contents list.
                last = bisect_left(self._cells, b, key=attrgetter("start")) - 1
                if last < 0 or self._cells[last].end <= a:
                    taken[a - start : b - start] = b"\1" * (b - a)

        def claim(a: int, b: int) -> bool:
            if any(taken[a - start : b - start]):
                return False
            taken[a - start : b - start] = b"\1" * (b - a)
            return True

        for given in self._given(text, start, end):
            if claim(given.start, given.end):
                found.append(given)
        for kind, pattern in _PATTERNS:
            if kind == "number" and self._terms:
                self._find_terms(text, start, end, claim, found)
            for m in pattern.finditer(text, start, end):
                a, b = m.span()
                if kind in {"money", "percent"}:
                    a = signed_start(text, start, a)
                while b > a and text[b - 1].isspace():
                    b -= 1
                if a == b or not claim(a, b):
                    continue
                if kind == "list":
                    continue
                token = self._token("number" if kind == "count" else kind, m, a, b)
                if token is None:
                    taken[a - start : b - start] = b"\0" * (b - a)
                else:
                    found.append(token)
        found.sort(key=lambda t: t.start)
        return _fold_phrases(found)

    def _find_terms(
        self,
        text: str,
        start: int,
        end: int,
        claim: Callable[[int, int], bool],
        found: list[Token],
    ) -> None:
        assert self._terms is not None  # noqa: S101
        for m in self._terms.finditer(text, start, end):
            if claim(m.start(), m.end()):
                name = re.sub(r"['\u2019]s?$", "", m[0])
                found.append(Token(m.start(), m.end(), term_key(name), "term", capital=True))

    @staticmethod
    def _token(kind: str, m: re.Match[str], a: int, b: int) -> Token | None:
        if kind == "code":
            return Token(a, b, "code:" + re.sub(r"[^\w+.]", "", m[0]).lower(), "code", capital=True)
        if kind == "blank":
            inside = re.sub(r"[\W_]+", " ", m[0]).strip().lower()
            return Token(a, b, f"blank:{inside}", "blank")
        if kind == "sign":
            return Token(a, b, f"sign:{m[0]}", "word")
        if kind == "url":
            return Token(a, b, re.sub(r"^https?://|^www\.|[/.,;]+$", "", m[0].lower()), "word")
        if kind == "word":
            low = m[0].lower().replace("\u2019", "'")
            low = re.sub(r"'s?$", "", low)
            if low.endswith("n't"):
                low = "not"
            return Token(a, b, low, "word", capital=m[0][0].isupper())
        if kind == "reference":
            follows = m.string[m.end() : m.end() + 60]
            if re.match(
                r"\s+(?:\([^)]*\)\s*)?(?:of|to)\s+(?:the\s+)?(?:[A-Z]\w+\s+){0,6}(?:Act|Code|Law|Regulations?|Rules?"
                r"|Directive|Order|Treaty)\b",
                follows,
            ):
                return None
            word = re.sub(r"s$", "", m["rword"].lower())
            if word == "part" and not m["rword"][0].isupper():
                return None
            part = word in {"schedule", "exhibit", "annex", "appendix", "attachment", "part"}
            if not part and re.fullmatch(r"[A-Z]", m["labels"], re.I):
                return None
            plain = re.sub(_REF_TITLE, "", m["labels"])
            labels = re.findall(rf"{_LABEL_REF}|\bto\b|\bthrough\b|[-\u2013]", plain)
            labels = ["to" if x in {"to", "through", "-", "\u2013"} else x for x in labels]
            clean = tuple(re.sub(r"\s", "", label) for label in labels)
            family = "schedule" if part else "clause"
            if part and len(clean) > 1 and any(c.startswith("(") for c in clean[1:]):
                # "Exhibit A, and (ii)": the list number is not part of the reference.
                cut = re.search(r"\s*(?:,|\band\b|\bor\b)[^(]*\(", m[0])
                if cut:
                    b = a + cut.start()
                    clean = clean[:1]
            return Token(a, b, f"ref:{family}", "reference", refs=(family, *clean))
        if kind == "number" and re.search(r"(?i)version\s$", m.string[max(0, a - 9) : a]):
            return Token(a, b, "version", "word")
        value = _value(kind, m)
        if value is None:
            return None
        if isinstance(value, MoneyValue | PercentValue) and (
            a < m.start() or (kind == "money" and m["minus"])
        ):
            value = _negative(value)
        token = _valued(a, b, value)
        extra = _contradiction(m[0])
        if kind == "duration":
            extra += "".join(
                f"+{word.lower()}"
                for word in (m["how"], m["adj"])
                if word and word.lower() in {"clear", "consecutive", "successive"}
            )
        return replace(token, key=token.key + extra) if extra else token


_SAME_LENGTH = {"year": (12, "month"), "quarter": (3, "month"), "week": (7, "day")}


def _key(value: Decimal) -> str:
    """Drop insignificant zeros without rounding, as Decimal.normalize() can do."""
    if not value:
        return "0"  # the sign on an accounting zero does not change its worth
    digits = f"{value:f}"
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def _valued(a: int, b: int, value: Value, *, cell: bool = False) -> Token:
    if isinstance(value, MoneyValue):
        return Token(
            a, b, f"money:{_key(value.amount)}:{value.currency}", "amount", value, cell=cell
        )
    if isinstance(value, PercentValue):
        return Token(a, b, f"percent:{_key(value.percent)}", "percent", value, cell=cell)
    if isinstance(value, DurationValue):
        # A year is twelve months and a week seven days. A month is never a number of days.
        factor, unit = _SAME_LENGTH.get(value.unit, (1, value.unit))
        key = f"duration:{_key(_times(value.count, factor))}:{unit}:{value.business}"
        return Token(a, b, key, "duration", value)
    if isinstance(value, DateValue):
        return Token(a, b, f"date:{value.year}-{value.month}-{value.day}", "date", value)
    return Token(a, b, f"number:{_key(value.amount)}", "number", value)


def _fold_phrases(tokens: list[Token]) -> list[Token]:
    """Replace interchangeable phrases by one shared key, and stem the rest."""
    result: list[Token] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.kind != "word":
            result.append(token)
            i += 1
            continue
        for words, key in _PHRASES.get(token.key, ()):
            part = tokens[i : i + len(words)]
            if len(part) == len(words) and all(
                t.kind == "word" and t.key == w for t, w in zip(part, words, strict=True)
            ):
                result.append(Token(token.start, part[-1].end, key, "word", capital=token.capital))
                i += len(words)
                break
        else:
            root = PRONOUNS.get(token.key) or stem(token.key)
            key = STEMMED.get(root, root)
            result.append(Token(token.start, token.end, key, "word", capital=token.capital))
            i += 1
    return result
