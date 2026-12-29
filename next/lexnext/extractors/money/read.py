# ruff: noqa: RUF001 - contracts use curly quotes and long dashes, so the word lists do too
"""Find every amount, percentage, multiple and ratio in a text, with its exact value.

The text is cut into tokens once and then read left to right by small hand-written readers. There
is no backtracking regular expression, so cost grows in step with length.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal

from lexnext.scanning import Scanner

from .currencies import (
    AMBIGUOUS_NAMES,
    COMMON_CODES,
    CURRENCIES,
    DOLLAR_PREFIXES,
    POUND_SUFFIXES,
    SPACED_PREFIXES,
    SUBUNITS,
    SYMBOL_READINGS,
    WORD_LIKE_CODES,
    names_index,
    symbols_index,
)
from .digits import LONGEST_NUMBER, read_digits
from .expr import Quantity
from .noise import is_cited_number, is_debris, is_label, repaired
from .phrases import BACK_STOPS, NAME_ENDS
from .tables import Cell, table_cells
from .words import word_set

__all__ = ["Mention", "Reader", "Token", "tokenize"]


@dataclass(frozen=True, slots=True)
class Token:
    """A word, number, sign or blank, and the sentence it is in."""

    kind: str  # word | num | frac | sym | blank | punct
    text: str
    low: str
    start: int
    end: int
    sentence: int


@dataclass(frozen=True, slots=True)
class Mention:
    """One quantity in the text. ``text[start:end]`` covers words and figures together.

    ``quantity`` is ``None`` when the number is redacted or left blank. ``currency_basis`` says
    how the currency is known: "stated" next to the amount, "document" from a statement elsewhere,
    "table" from the rest of the table the figure is in, "country" from the locale, "law" from the
    governing law, "places" from where the places and public bodies named are, or "assumed" when
    nothing tells.
    ``alternatives`` holds other valid readings, best first.
    """

    start: int
    end: int
    form: str
    quantity: Quantity | None
    currency: str | None = None
    currency_basis: str | None = None
    alternatives: tuple[Quantity, ...] = ()
    issues: tuple[str, ...] = ()
    first: int = 0  # token positions, for the other modules
    last: int = 0
    range_end: str | None = None  # "low" or "high" when it is one end of a range
    per: str | None = None  # "month" in "£500 per month"
    rate_end: int = 0  # where "per month" ends


# ------------------------------------------------------------------------------------------------
# ------------- tokens

_FRACTIONS = {
    "½": "1/2",
    "¼": "1/4",
    "¾": "3/4",
    "⅓": "1/3",
    "⅔": "2/3",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
    "⅕": "1/5",
    "⅖": "2/5",
    "⅗": "3/5",
    "⅘": "4/5",
    "⅙": "1/6",
    "⅚": "5/6",
}
_TOKEN = re.compile(
    r"""
      (?P<blank>\[[\s.*●•_]{0,40}[*●•_][\s.*●•_]{0,40}\]|\*{2,}|\*(?:\s\*)+|_{2,}|[●•]|\[(?i:redacted|omitted|blank|amount|x|\s{1,40})\]
         |(?:(?<=[$£€])|(?<=[$£€][ ]))(?:\.{4,}|…+|<[^\W\d_][^<>\n]{0,40}>|[Xx]{1,3}(?:,[Xx]{3})+))
    | (?P<abbr>(?:[^\W\d_]\.){2,})
    | (?P<num>\d+(?:[.,'’]\d+)*|(?<![^\W\d_])\.\d+)
    | (?P<frac>[½¼¾⅓⅔⅛⅜⅝⅞⅕⅖⅗⅘⅙⅚])
    | (?P<word>[^\W\d_]+(?:['’][^\W\d_]+)*)
    | (?P<sym>[$＄€£￡¥￥₹₨₩₽₺₪₫฿₦₱₴₡₲₵₸₭₮₼₾֏₣₤₧¢%‰])
    | (?P<punct>\S)
    """,
    re.VERBOSE,
)
_ABBREVIATIONS = word_set(
    "no nos inc ltd co corp llc sec secs art arts para paras cl mr mrs ms dr st vs v approx "
    "est e.g i.e viz fig figs vol ed cf al jan feb mar apr jun jul aug sep sept oct nov dec "
    "max min rs"
)
_OPENERS = frozenset("\"'“‘([•-–—")


def tokenize(text: str) -> list[Token]:
    """Cut a text into tokens and number its sentences."""
    tokens: list[Token] = []
    sentence, end = 0, 0
    for m in _TOKEN.finditer(text):
        kind = m.lastgroup or "punct"
        word = m.group()
        if tokens and _breaks(text, tokens, end, m.start(), word):
            sentence += 1
        tokens.append(
            Token(
                "word" if kind == "abbr" else kind,
                word,
                word.casefold(),
                m.start(),
                m.end(),
                sentence,
            )
        )
        end = m.end()
    return tokens


def _breaks(text: str, tokens: list[Token], end: int, start: int, word: str) -> bool:
    if start == end:
        return False
    last = tokens[-1]
    opens = word[0].isupper() or word[0].isdecimal() or word[0] in _OPENERS or word[0] in "$€£"
    if last.low in {".", "?", "!"}:
        if not opens:
            return False
        before = tokens[-2] if len(tokens) > 1 else None
        if last.low == "." and before is not None and before.end == last.start:
            # "Inc. The" may or may not end a sentence. Joining is the safer mistake: spans never
            # cross a real clause.
            if before.low in _ABBREVIATIONS or (len(before.text) == 1 and before.text.isalpha()):
                return False
            if before.low == "cent" and word == "(":
                return False  # "three per cent. (3%)"
            # "2. Fees" is a heading number, not the end of a sentence.
            if before.kind == "num" and (len(tokens) < 3 or tokens[-3].sentence != before.sentence):
                return False
        return True
    gap = text.count("\n", end, start)
    return gap >= 2 and (opens or last.low in {":", ";"}) and last.low != ","


# ------------------------------------------------------------------------------------------------
# ------------ numbers

_UNITS = {
    w: n
    for n, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    w: n
    for n, w in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"], 2
    )
}
_TENS = {w: n * 10 for w, n in _TENS.items()} | {"fourty": 40, "ninty": 90}
_SCALES = {
    "thousand": 10**3,
    "lakh": 10**5,
    "lakhs": 10**5,
    "lac": 10**5,
    "lacs": 10**5,
    "million": 10**6,
    "millions": 10**6,
    "crore": 10**7,
    "crores": 10**7,
    "billion": 10**9,
    "billions": 10**9,
    "trillion": 10**12,
}
# Read as scales only next to a currency: "5m" on its own is five metres.
_SHORT_SCALES = {
    "k": 10**3,
    "m": 10**6,
    "mm": 10**6,
    "mn": 10**6,
    "mln": 10**6,
    "mio": 10**6,
    "mrd": 10**9,
    "mld": 10**9,
    "mil": 10**6,
    "bn": 10**9,
    "b": 10**9,
    "bln": 10**9,
    "tn": 10**12,
    "cr": 10**7,
}
_DENOMINATORS = {
    "half": 2,
    "halves": 2,
    "third": 3,
    "thirds": 3,
    "quarter": 4,
    "quarters": 4,
    "fourth": 4,
    "fourths": 4,
    "fifth": 5,
    "fifths": 5,
    "sixth": 6,
    "eighth": 8,
    "eighths": 8,
    "tenth": 10,
    "tenths": 10,
    "twelfth": 12,
}
_HYPHENS = frozenset("-‐‑–—")
_ORDINAL_ENDINGS = frozenset({"st", "nd", "rd", "th"})


@dataclass(frozen=True, slots=True)
class _Number:
    value: Decimal
    end: int  # token position after the number
    words: bool = False
    fraction: bool = False
    scaled: bool = False
    issues: tuple[str, ...] = ()
    alternatives: tuple[Decimal, ...] = ()


_DIGIT_SPACES = frozenset(" \u00a0\u2007\u2009\u202f")
_DIGIT_GROUP = re.compile(r"\d{3}(?:[.,]\d{1,2})?")
_COUNT_AFTER_PRICE = word_set(
    "shares units items days weeks months years hours minutes seconds percent pct bp bps basis"
)
_LARGEST = Decimal(10) ** 30
_LARGEST_X = 1000  # "1000x". Anything above is an identifier.


# ------------------------------------------------------------------------------------------------
# ------------- reader

_NAMES = names_index()
_NAME_STARTS = frozenset(name[0] for name in _NAMES)
_LONGEST_NAME = max(map(len, _NAMES))
_SYMBOLS = symbols_index()
# These are trusted only straight after a number, and only with a clear sign that money is meant.
_RISKY_NAMES = word_set("pound pounds rand real sol")
# Currencies of countries that mostly write 1.500 for one thousand five hundred.
_POINT_GROUPS = word_set("EUR DKK BRL TRY IDR VND ARS CLP COP")
_HEADINGS = word_set(
    "section sections clause clauses article paragraph schedule exhibit item annex"
)
_NOT_MULTIPLES = word_set(
    "square per a an each every daily weekly monthly annually yearly during within in when to for "
    "and or on at by with before after until"
)
_CHANGE_STEMS = (
    *("increas", "decreas", "reduc", "chang", "rais", "lower", "amend", "adjust", "replac"),
    *("deleting", "revis", "grow", "grew", "rose", "ris", "step"),
)
_YEAR = re.compile(r"(?:19|20)\d\d")
_BEFORE_HALF = word_set("first second last latter former other better next each")


@dataclass(frozen=True, slots=True)
class _Currency:
    code: str | None
    end: int
    basis: str
    readings: tuple[str, ...] = ()
    factor: Decimal = Decimal(1)


_WRITTEN_POUNDS = re.compile(
    r"\b(?:hundred|thousand|million)\s+pounds\b(?!\s+(?:of|per|weight)\b)", re.IGNORECASE
)
_WEIGHTS = re.compile(r"\b(?:lbs?|weigh\w*|kilogram\w*|kgs?|tons?|tonnes?)\b", re.IGNORECASE)
_OLD_POUNDS = Scanner(r"\bpounds\s*\(\s*L\s*\d", re.IGNORECASE)  # "Pounds (L2,500)"
_SCREEN_SIZES = frozenset({"480", "576", "720", "1080", "1440", "2160"})  # "1080p"
_ROUNDING = word_set("nearest next higher highest")
# Half of one of these is a length, a time or an area, not a share.
_MEASURES = word_set(
    "mile kilometre kilometer metre meter yard foot inch acre hectare litre liter gallon pint "
    "ounce pound ton tonne second minute hour day week month year page mil"
)
_BODY = word_set("ear eye hand arm leg foot finger thumb toe tooth nose lung kidney joint")
_TO_FILL_IN = word_set("insert note figure amount tbc tba complete")


_NUMBER_OPENERS = _UNITS.keys() | _TENS.keys() | {"a", "an", "half"}
# Currencies other than dollars that have cents.
_HUNDREDTHS = {
    "ZAR": re.compile(r"\b(?:[Rr]and|ZAR)\b|\bR ?\d+[.,]\d"),
    "EUR": re.compile(r"€|\bEUR\b|\b[Ee]uros?\b"),
    "KES": re.compile(r"\bKenyan? [Ss]hillings?\b|\bK(?:ES|sh)\b", re.IGNORECASE),
}
_TIMES = {"twice": 2, "double": 2, "triple": 3, "treble": 3, "thrice": 3}
_WORD_OPENERS = _NUMBER_OPENERS | _TIMES.keys() | _NAME_STARTS


# "5,000", "5 000", "50.00", "7500" (not a year) or "3 million"
_LIKE_MONEY = (
    r"(?:\d{1,3}(?:[,.\u00a0 ]\d{3})+(?!\d)|\d+[.,]\d\d(?!\d)|(?!(?:19|20)\d\d\b)\d{4,}"
    r"|\d+(?:\.\d+)?\s?(?:thousand|million|billion|trillion|[mk])\b)"
)
_EAST_AFRICA = re.compile(r"kenya|tanzania|uganda|\b(?:KES|TZS|UGX|Kshs?)\b", re.IGNORECASE)
_AND_SHILLINGS = re.compile(r"\bpounds?,?\s+(?:and\s+)?[\w-]+\s+shillings?\b", re.IGNORECASE)
_PENCE: dict[str, str | int]
_PENCE = {"halfpenny": "0.5", "twopence": 2, "threepence": 3, "fourpence": 4, "fivepence": 5}
_PENCE |= {"sixpence": 6, "sevenpence": 7, "eightpence": 8, "ninepence": 9, "tenpence": 10}
_AFTER_BRACKET = {"thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
_PAID = r"\b(?i:fees?|prices?|pay|paid|payments?|sums?|amounts?|salary|rent|cost|costs|charges?)\b"


class Reader:
    """Reads the quantities of one document."""

    def __init__(self, text: str, *, dollar: str = "USD", dollar_basis: str = "assumed") -> None:
        self.text = text
        mended, self._mended = repaired(text)
        self.tokens = tokenize(mended)
        self._lows = [token.low for token in self.tokens]
        self._african: bool | None = None
        self._captions: list[tuple[int, int, int]] | None = None
        self._cents: str | None = None  # the currency that "cents" belong to, or ""
        self._codes: dict[str, bool] = {}  # whether a rare code means money here
        self.dollar, self.dollar_basis = dollar, dollar_basis
        self.has_pounds = "£" in text or "GBP" in text or "terling" in text
        if not self.has_pounds and "$" not in text:
            # "two thousand pounds" is money unless the document weighs something
            self.has_pounds = bool(_WRITTEN_POUNDS.search(text) and not _WEIGHTS.search(text))
        self.has_pounds = self.has_pounds or bool(_OLD_POUNDS.search(text))
        self.has_pounds = self.has_pounds or bool(_AND_SHILLINGS.search(text))
        self.comma_decimal = bool(
            re.search(r"\d\.\d{3},\d\d(?!\d)|\d\.\d{3}\.\d{3}(?![\d.])", text)
        )
        self.comma_groups = bool(re.search(r"\d,\d{3}\.\d\d(?!\d)|\d,\d{3},\d{3}", text))
        self.yuan = bool(re.search(r"\b(?:RMB|CNY|renminbi|yuan)\b", text, re.IGNORECASE))
        found = self._document_dollar()
        if found:
            self.dollar, self.dollar_basis = found, "document"

    # ---- small helpers

    def low(self, i: int) -> str:
        """Return token ``i`` in lower case, or nothing when there is no such token."""
        try:
            return self._lows[i] if i >= 0 else ""
        except IndexError:
            return ""

    def _says(self, i: int, *words: str) -> bool:
        return all(self.low(i + k) == w for k, w in enumerate(words))

    def _adjacent(self, i: int) -> bool:
        """Tell whether token ``i`` is written directly after the one before it."""
        return 0 < i < len(self.tokens) and self.tokens[i - 1].end == self.tokens[i].start

    def _same_sentence(self, i: int, j: int) -> bool:
        return (
            0 <= i < len(self.tokens)
            and 0 <= j < len(self.tokens)
            and (self.tokens[i].sentence == self.tokens[j].sentence)
        )

    # ---- currencies

    def _document_dollar(self) -> str | None:
        """Return what the document says "$" stands for, if it says so."""
        cues = {"references", "reference", "amounts", "amount", "sums", "currency", "payments", "$"}
        verbs = {"mean", "means", "refer", "refers", "are", "in", "is"}
        found: set[str] = set()
        start = 0
        while start < len(self.tokens):
            stop = start
            while (
                stop < len(self.tokens)
                and self.tokens[stop].sentence == self.tokens[start].sentence
            ):
                stop += 1
            words = {t.low for t in self.tokens[start:stop]}
            if words & cues and words & verbs and words & {"dollars", "$", "dollar"}:
                kinds = {t.kind for t in self.tokens[start:stop]}
                if "all" in words or "$" in words or "references" in words or "reference" in words:
                    for i in range(start, stop):
                        named = self._currency_name(i)
                        if (
                            named
                            and named.basis == "stated"
                            and named.code in SYMBOL_READINGS["$"]
                            and ("num" not in kinds or "references" in words or "all" in words)
                        ):
                            found.add(named.code)
            start = stop
        return found.pop() if len(found) == 1 else None

    def _settle(self, key: str, end: int) -> _Currency:
        """Resolve a shared symbol or name."""
        if key in {"$", "dollar"}:
            others = tuple(c for c in SYMBOL_READINGS["$"] if c != self.dollar)
            return _Currency(
                self.dollar,
                end,
                self.dollar_basis,
                () if self.dollar_basis == "document" else others,
            )
        readings = SYMBOL_READINGS.get(key) or AMBIGUOUS_NAMES[key]
        if key == "¥" and self.yuan:
            readings = ("CNY", "JPY")
        return _Currency(
            readings[0], end, "assumed" if len(readings) > 1 else "stated", readings[1:]
        )

    def _currency_name(self, i: int) -> _Currency | None:
        if i >= len(self.tokens) or self.low(i) not in _NAME_STARTS:
            return None
        words = tuple(t.low for t in self.tokens[i : i + _LONGEST_NAME])
        for size in range(len(words), 0, -1):
            code = _NAMES.get(words[:size])
            if code is None:
                continue
            if words[size - 1] in _RISKY_NAMES and not self.has_pounds and size == 1:
                return None
            end = i + size
            if code.startswith("?"):
                if words[0] == "pounds" and self.low(end) == "sterling":
                    end += 1
                return self._settle(code[1:], end)
            return _Currency(code, end, "stated")
        return None

    def _means_money(self, code: str) -> bool:
        """Tell whether the document uses these three letters as a currency.

        "KES 5,000", "KES 3 million", the name of the currency or a word such as "fee" just before
        the code show that it does. "SIT 7" alone does not.
        """
        if code in COMMON_CODES:
            return True
        if code not in self._codes:
            before = "" if code in WORD_LIKE_CODES else rf"|{_PAID}[^\n]{{0,30}}?\b{code}[ \t]\d"
            money = _LIKE_MONEY
            if code == "MUR":  # "MUR 7887" is a case of the US Federal Election Commission
                money, before = money.replace(r"|(?!(?:19|20)\d\d\b)\d{4,}", ""), ""
            shown = rf"\b{code}\s?{money}|(?<![\w.,]){money}\s?{code}\b{before}"
            words = self.text.casefold()
            self._codes[code] = bool(re.search(shown, self.text)) or any(
                name in words for name in CURRENCIES[code].names
            )
        return self._codes[code]

    def currency_at(self, i: int, *, before_number: bool) -> _Currency | None:
        """Return a currency sign, code or name starting at token ``i``."""
        if i >= len(self.tokens):
            return None
        token = self.tokens[i]
        if token.kind == "word":
            if self.low(i + 1) in {"$", "＄"} and (
                self._adjacent(i + 1)
                or token.text in SPACED_PREFIXES
                or (token.text in CURRENCIES and token.text not in WORD_LIKE_CODES)
            ):
                own = token.text if token.text in CURRENCIES else None
                code = DOLLAR_PREFIXES.get(token.text, own)
                if code:
                    return _Currency(code, i + 2, "stated")
            if (
                token.text in CURRENCIES
                and not (before_number and token.text in WORD_LIKE_CODES)
                and self._means_money(token.text)
            ):
                end = i + 1
                if self.low(end) in {"€", "£"} and before_number:
                    end += 1
                return _Currency(token.text, end, "stated")
            if token.text in _SYMBOLS:
                end = i + 1 + (self.low(i + 1) == "." and self._adjacent(i + 1) and before_number)
                code = _SYMBOLS[token.text]
                return (
                    self._settle(code[1:], end)
                    if code.startswith("?")
                    else _Currency(code, end, "stated")
                )
            return self._currency_name(i)
        if token.kind == "sym" and token.low in _SYMBOLS:
            code = _SYMBOLS[token.low]
            # "US $" and "$US" put the country on the other side of the sign.
            if code == "?$" and self._adjacent(i + 1) and before_number:
                after = DOLLAR_PREFIXES.get(self.tokens[i + 1].text)
                if after:
                    return _Currency(after, i + 2, "stated")
            if token.low == "£" and self._adjacent(i + 1) and before_number:
                other = POUND_SUFFIXES.get(self.tokens[i + 1].text)
                if other:
                    return _Currency(other, i + 2, "stated")
            return (
                self._settle(code[1:], i + 1)
                if code.startswith("?")
                else _Currency(code, i + 1, "stated")
            )
        return None

    # ---- numbers

    def number_at(self, i: int, *, with_currency: bool = False, spaced: int = 1) -> _Number | None:
        """Return a number in digits or words, with any scale word and fraction.

        ``spaced`` is how many groups must follow before "10 000" is read as one number.
        """
        if i >= len(self.tokens):
            return None
        token = self.tokens[i]
        if token.kind == "num":
            return self._digits(i, with_currency, spaced)
        if token.kind == "frac":
            return _Number(_ratio(_FRACTIONS[token.text]), i + 1, fraction=True)
        return self._words(i) if token.kind == "word" else None

    def _digits(self, i: int, with_currency: bool, spaced: int) -> _Number | None:
        text, end = self.tokens[i].text, i + 1
        # Scanned contracts split groups: "$30, 000". French style uses spaces: "1 000 000".
        if len(text) > LONGEST_NUMBER:
            return None
        while (
            with_currency
            and self.low(end) == ","
            and self._adjacent(end)
            and end + 1 < len(self.tokens)
            and self.text[self.tokens[end].end : self.tokens[end + 1].start] in _DIGIT_SPACES
            and re.fullmatch(r"\d{3}(?:\.\d+)?", self.tokens[end + 1].text)
        ):
            group = self.tokens[end + 1].text
            if len(text) + 1 + len(group) > LONGEST_NUMBER:
                return None
            text, end = f"{text},{group}", end + 2
        if with_currency and text.isdecimal() and end == i + 1:
            text, end = self._mend(i)
        if text.isdecimal() and len(text) <= 3 and end == i + 1:
            text, end = self._spaced_digits(i, with_currency, spaced)
        if not with_currency and end == i + 1:
            text, end = self._grouped_decimals(i)
        read = read_digits(text, self.comma_decimal)
        if read is None:
            return None
        value, others, issues = read
        if self._adjacent(end) and self.low(end) in _ORDINAL_ENDINGS:
            return None
        fraction = False
        if (
            self.low(end) == "/"
            and end + 1 < len(self.tokens)
            and self.tokens[end + 1].text.isdecimal()
        ):
            denominator = self.tokens[end + 1].text
            if len(denominator) > LONGEST_NUMBER:
                return None
            below = Decimal(denominator)
            years = 1900 <= value <= 2100 and below == value + 1
            if not below or not text.isdecimal() or years:
                return None  # "2019/2020" is a financial year
            if is_cited_number(self.text, self.tokens[i].start, denominator):
                return None
            value, end, fraction = value / below, end + 2, True
            end += self._adjacent(end) and self.low(end) in {"th", "ths"}  # "1/12th"
        elif end < len(self.tokens) and self.tokens[end].kind == "frac":
            value, end = value + _ratio(_FRACTIONS[self.tokens[end].text]), end + 1
        else:
            # "1 1/2" and "1-1/2"
            j = end + (self.low(end) in _HYPHENS)
            part = self._simple_fraction(j)
            if part is not None and text.isdecimal():
                value, end = value + part, j + 3
            elif self.low(end) == "and" and (part := self._simple_fraction(end + 1)) is not None:
                value, end = value + part, end + 4
        scale = self._scale(end, with_currency)
        if scale:
            value, end = value * scale, end + 1
            if self.low(end) == "." and self.low(end - 1) in {"mio", "mrd", "mld"}:
                end += 1  # "3,5 Mio. EUR"
            others = tuple(o * scale for o in others)
        return _Number(
            value, end, fraction=fraction, scaled=bool(scale), issues=issues, alternatives=others
        )

    def _spaced_digits(self, i: int, with_currency: bool, spaced: int) -> tuple[str, int]:
        """Read grouped digits, including the final cents in "1 234 567,89 €"."""
        first = joined = self.tokens[i].text
        end = i + 1
        while (
            end < len(self.tokens)
            and len(joined) <= LONGEST_NUMBER
            and self.text[self.tokens[end - 1].end : self.tokens[end].start] in _DIGIT_SPACES
            and _DIGIT_GROUP.fullmatch(self.tokens[end].text)
        ):
            group = self.tokens[end].text
            joined += group
            end += 1
            if len(group) > 3:
                break
        if end - i <= spaced:
            return first, i + 1
        if with_currency:
            # A second quantity can look like another group in "$5 500 shares" or "$5 100%".
            after = self.low(end)
            if (
                after in _COUNT_AFTER_PRICE
                or after in {"%", "％", "‰"}
                or (after == "per" and self.low(end + 1) in {"cent", "centum"})
                or (after in {"s", "d"} and self._adjacent(end))
                or (after == "/" and self.low(end + 1).isdecimal())
            ):
                return first, i + 1
        return joined, end

    def _grouped_decimals(self, i: int) -> tuple[str, int]:
        """Read "27.183 4 cents", where a space also groups the digits after the point."""
        text, end = self.tokens[i].text, i + 1
        if (
            re.fullmatch(r"\d{1,3}\.\d{3}", text)
            and end + 1 < len(self.tokens)
            and re.fullmatch(r"\d{1,3}", self.tokens[end].text)
            and self.text[self.tokens[i].end : self.tokens[end].start] in _DIGIT_SPACES
            and (self.low(end + 1) in SUBUNITS or self.low(end + 1) in {"%", "percent"})
        ):
            return text + self.tokens[end].text, end + 1
        return text, end

    def _mend(self, i: int) -> tuple[str, int]:
        """Join a figure that a scanner split: "£71 .8 million" and "$1 ,250"."""
        text, end = self.tokens[i].text, i + 1
        if self._adjacent(end) and self._adjacent(end + 1):
            sign, rest = self.low(end), self.tokens[end + 1].text  # "$2~75" and "$1;200"
            thousands = re.fullmatch(r"\d{3}(?:,\d{3})*", rest) if len(text) <= 3 else None
            if (sign == "~" and re.fullmatch(r"\d\d", rest)) or (sign == ";" and thousands):
                return f"{text}{'.' if sign == '~' else ','}{rest}", end + 2
        if end >= len(self.tokens) or self.text[self.tokens[i].end : self.tokens[end].start] != " ":
            return text, end
        after = self.tokens[end].text
        if after.startswith(".") and after[1:].isdecimal() and self.low(end + 1) in _SCALES:
            return text + after, end + 1
        if after == "," and len(text) <= 3 and self._adjacent(end + 1):
            groups = self.tokens[end + 1].text
            if re.fullmatch(r"\d{3}(?:,\d{3})*(?:\.\d+)?", groups):
                return f"{text},{groups}", end + 2
        return text, end

    def _simple_fraction(self, i: int) -> Decimal | None:
        if (
            i + 2 < len(self.tokens)
            and self.low(i + 1) == "/"
            and self._adjacent(i + 1)
            and self._adjacent(i + 2)
        ):
            top, below = self.tokens[i].text, self.tokens[i + 2].text
            if (
                len(top) <= LONGEST_NUMBER
                and len(below) <= LONGEST_NUMBER
                and top.isdecimal()
                and below.isdecimal()
            ):
                numerator, denominator = Decimal(top), Decimal(below)
                if 0 < numerator < denominator:
                    return numerator / denominator
        return None

    def _scale(self, i: int, with_currency: bool) -> int | None:
        word = self.low(i)
        if word not in _SCALES and word not in _SHORT_SCALES:
            return None
        if i and not self._adjacent(i):
            gap = self.text[self.tokens[i - 1].end : self.tokens[i].start]
            if "\t" in gap or self._new_paragraph(i):
                return None
            if word in _SHORT_SCALES and ("\n" in gap or "\r" in gap):
                return None  # the B at the start of the next row is not a billion
        if word in _SCALES:
            return _SCALES[word]
        if word == "b" and not self._adjacent(i) and self.low(i + 1) == ")":
            return None  # "a) $5 b) $6"
        after = i + 1 + (self.low(i + 1) == "." and word in {"mio", "mrd", "mld"})
        if with_currency or self.currency_at(after, before_number=False):
            return _SHORT_SCALES[word]
        return None

    def _words(self, i: int) -> _Number | None:  # noqa: PLR0915
        """Return a number in words: "two million five hundred thousand", "two-thirds"."""
        if self._lows[i] not in _NUMBER_OPENERS:
            return None
        fraction = self._word_fraction(i)
        if fraction:
            return fraction
        start = i
        if self.low(i) in {"a", "an"} and self.low(i + 1) in {"hundred", *_SCALES}:
            i += 1
        total, current = Decimal(0), Decimal(0)
        last, end, scaled = "", i, False
        while i < len(self.tokens) and self._same_sentence(start, i):
            word = self.low(i)
            if word in _HYPHENS and last and i + 1 < len(self.tokens):
                # "Twenty-Five", but not "five - ten"
                following = self.low(i + 1)
                if following == "and" and self.low(i + 2) in _HYPHENS and self._adjacent(i + 1):
                    part = self._word_fraction(i + 3)  # "one-and-one-half"
                    if part:
                        current, end = current + part.value, part.end
                    break
                joins = (last == "tens" and _UNITS.get(following, 0) in range(1, 10)) or (
                    self._adjacent(i)
                    and self._adjacent(i + 1)
                    and (following == "hundred" or following in _SCALES)
                )
                if not joins:
                    break
                i += 1
                continue
            if word in _UNITS:
                if last == "unit" or (last == "tens" and not 1 <= _UNITS[word] <= 9):
                    break
                current, last = current + _UNITS[word], "unit"
            elif word in _TENS:
                if last in {"unit", "tens"}:
                    break
                current, last = current + _TENS[word], "tens"
            elif word == "point" and last in {"unit", "tens"} and self._decimals(i + 1):
                digits = self._decimals(i + 1)
                shift = Decimal(1).scaleb(-len(digits))
                current, end = current + int(digits) * shift, i + 1 + len(digits)
                if self.low(end) in _SCALES and not total:  # "one point five million"
                    current, end, scaled = current * _SCALES[self.low(end)], end + 1, True
                break
            elif word == "hundred":
                if last == "" and start == i:
                    break
                current, last = (current or Decimal(1)) * 100, "scale"
                if current > _LARGEST:
                    return None
            elif word in _SCALES:
                if last == "" and start == i:
                    break
                if not current and total:
                    total = total * _SCALES[word]
                else:
                    total += (current or Decimal(1)) * _SCALES[word]
                current, last, scaled = Decimal(0), "scale", True
                if total > _LARGEST:
                    return None
            elif word == "," and last == "scale" and self._smaller_follows(i + 1, total, current):
                i += 1  # "one hundred thousand, seven hundred"
                continue
            elif word == "and" and last:
                extra = self._word_fraction(i + 1) or (
                    self.number_at(i + 1)
                    if self.tokens[i + 1 : i + 2] and self.low(i + 2) == "/"
                    else None
                )
                extra = extra or self._hundredths(i + 1)
                if extra and extra.fraction and extra.value < 1:
                    current, end = current + extra.value, extra.end
                    end += self.low(end) in {"th", "ths"} and self._adjacent(end)
                    if self.low(end) in _SCALES and not total:  # "two and a half million"
                        current, end = current * _SCALES[self.low(end)], end + 1
                        scaled = True
                    break
                if self.low(i + 1) == "no" and self.low(i + 2) == "/":
                    end = i + 4 + 2 * (self.low(i + 4) in {"'", "’"} and self.low(i + 5) == "s")
                    break
                if last != "scale" or not (self.low(i + 1) in _UNITS or self.low(i + 1) in _TENS):
                    break
                i += 1
                continue
            else:
                break
            i += 1
            end = i
        if not last:
            return None
        return _Number(total + current, end, words=True, scaled=scaled)

    def _decimals(self, i: int) -> str:
        """Return the digits spoken one by one after "point": "two five" is "25"."""
        digits = ""
        while len(digits) < 6 and _UNITS.get(self.low(i + len(digits)), 10) < 10:
            digits += str(_UNITS[self.low(i + len(digits))])
        return digits

    def _smaller_follows(self, i: int, total: Decimal, current: Decimal) -> bool:
        """Tell whether the number goes on after a comma: "two thousand, five hundred"."""
        if self.low(i) not in _UNITS.keys() | _TENS.keys() or not total or current:
            return False
        words = [self.low(k) for k in range(i, i + 5)]
        return bool({"hundred", *_SCALES} & set(words)) and "(" not in words[:2]

    def _hundredths(self, i: int) -> _Number | None:
        """Read "seventy-three one-hundredths"."""
        for size in (1, 3):  # "five", "seventy-three"
            words = [self.low(k) for k in range(i, i + size)]
            tens, units = _TENS.get(words[0], 0), _UNITS.get(words[-1], 0)
            value = tens + units if size == 3 and words[1] in _HYPHENS and tens else tens or units
            k = i + size
            k += 2 * (self.low(k) == "one" and self.low(k + 1) in _HYPHENS)
            if value and self.low(k) in {"hundredth", "hundredths"}:
                return _Number(Decimal(value) / 100, k + 1, words=True, fraction=True)
        return None

    def _word_fraction(self, i: int) -> _Number | None:
        if i >= len(self.tokens):
            return None
        word = self.low(i)
        if word == "half" and self.low(i - 1) not in _BEFORE_HALF:
            return _Number(Decimal("0.5"), i + 1, words=True, fraction=True)
        if word in _UNITS or word in {"a", "an"}:
            j = i + 1 + (self.low(i + 1) in _HYPHENS)
            below = _DENOMINATORS.get(self.low(j))
            top = _UNITS.get(word, 1)
            if below and 0 < top < below:
                return _Number(Decimal(top) / below, j + 1, words=True, fraction=True)
        return None

    # ---- whole quantities

    def quantity_at(self, i: int, *, nested: bool = False) -> Mention | None:
        """Return the quantity starting exactly at token ``i``."""
        return self._quantity_or_number(i, nested=nested)[0]

    def _quantity_or_number(
        self, i: int, *, nested: bool = False
    ) -> tuple[Mention | None, _Number | None]:
        """Keep a bare number for a possible range instead of reading its digits twice."""
        first = i
        if self._negative_at(i):
            i += 1
        token = self.tokens[i]
        if token.low == "[" and not nested:
            found = self._bracketed_percent(i)
        elif token.kind == "punct" or (token.kind == "sym" and token.low in {"%", "¢", "‰"}):
            return None, None
        else:
            found = self._money_from_sign(i)
            if found is None:
                number = self.number_at(i)
                found = self._from_number(i, number, nested=nested)
                if found is None:
                    return None, number
        if found and first != i and "minus_sign_before" not in found.issues:
            found = self._negative(found, first)
        if found and not nested:
            found = self._join_bracketed(found)
        return found, None

    def _negative_at(self, i: int) -> bool:
        """Tell an attached sign in "-$5" from a list marker, range or subtraction."""
        sign = self.tokens[i]
        if sign.low == "negative":
            return (
                self._same_sentence(i, i + 1)
                and "\n" not in self.text[sign.end : self.tokens[i + 1].start]
            )
        if sign.low not in {"-", "−"} or not self._adjacent(i + 1):
            return False
        if not i:
            return True
        before = self.tokens[i - 1]
        if self._adjacent(i):
            if before.low in _HYPHENS and i > 1:
                return self.tokens[i - 2].kind == "num" or self.low(i - 2) == "%"
            return before.low in {"(", "[", ":", ",", "=", "<", ">", "≤", "≥", "+", "×", "|"}
        if self._cell_break(i):
            return True
        if before.kind == "word":
            # Leave subtraction from a named input such as EBITDA or SOFR to the formula grammar.
            if sign.low == "−":
                return before.low in BACK_STOPS or before.low in NAME_ENDS
            if before.low in _SCALES or before.low in _SHORT_SCALES:
                return False
        return before.kind not in {"num", "frac"} and before.low not in {
            "%",
            ")",
            "]",
            "bp",
            "bps",
            "percent",
            "cent",
        }

    def _negative(self, found: Mention, first: int) -> Mention:
        """Apply a sign to every reading, including alternative currencies."""

        def negative(q: Quantity) -> Quantity:
            return replace(q, value=q.value.copy_abs().copy_negate())

        return replace(
            found,
            start=self.tokens[first].start,
            first=first,
            quantity=negative(found.quantity) if found.quantity else None,
            alternatives=tuple(negative(q) for q in found.alternatives),
            issues=(*found.issues, "minus_sign_before"),
        )

    def _bracketed_percent(self, i: int) -> Mention | None:
        """Read "[0.50]%" and "[four] per cent", figures that are still to be agreed."""
        number = self.number_at(i + 1)
        if number is None or self.low(number.end) != "]":
            return None
        k = number.end + 1
        if self.low(k) in {"%", "percent"}:
            return self._make(i, k + 1, "percent", number)
        if self.low(k) == "per" and self.low(k + 1) == "cent":
            return self._make(i, k + 2, "percent", number)
        return None

    def _make(
        self,
        first: int,
        last: int,
        form: str,
        number: _Number | None,
        currency: _Currency | None = None,
        issues: tuple[str, ...] = (),
    ) -> Mention:
        code = currency.code if currency else None
        quantity: Quantity | None = None
        others: tuple[Quantity, ...] = ()
        if number is not None:
            factor = {"percent": Decimal("0.01"), "bps": Decimal("0.0001")}.get(form, Decimal(1))
            if currency:
                factor = currency.factor
            number = self._maybe_thousands(first, last, code, number)
            quantity = Quantity(number.value * factor, code, None, form)
            others = tuple(replace(quantity, value=v * factor) for v in number.alternatives)
            if currency and currency.readings:
                others += tuple(Quantity(quantity.value, c, None, form) for c in currency.readings)
            issues = (*number.issues, *issues)
        return Mention(
            self.tokens[first].start,
            self.tokens[last - 1].end,
            form,
            quantity,
            code,
            currency.basis if currency else None,
            others,
            issues,
            first,
            last,
        )

    def _maybe_thousands(self, first: int, last: int, code: str | None, n: _Number) -> _Number:
        """Read "€1.500" as 1,500, which is what it means in most countries that use the euro."""
        if code not in _POINT_GROUPS or n.scaled or n.words or self.comma_groups:
            return n
        texts = [t.text for t in self.tokens[first:last] if t.kind == "num"]
        if len(texts) != 1 or not re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", texts[0]):
            return n
        if n.value.copy_abs() != Decimal(texts[0]):
            return n
        return replace(
            n,
            value=n.value * 1000,
            alternatives=(n.value,),
            issues=(*n.issues, "point_read_as_thousands"),
        )

    def _money_from_sign(self, i: int) -> Mention | None:
        currency = self.currency_at(i, before_number=True)
        if currency is None or currency.end >= len(self.tokens):
            return None
        j = currency.end
        if (
            self.tokens[i].kind == "word"
            and self.tokens[i].text not in CURRENCIES
            and j == i + 1
            and self.tokens[i].text not in _SYMBOLS
        ):
            # A currency name before a number is rare, and "dollars 5" is usually a table row.
            return None
        if self.tokens[i].kind == "word" and (
            self._new_paragraph(j)
            or (
                self.tokens[j - 1].kind == "word"
                and j > i + 1
                and "\n" in self.text[self.tokens[j - 1].end : self.tokens[j].start]
            )
        ):
            return None  # "in pounds sterling", and then a row that starts with a year
        if self.numbers_a_line(j):
            return None  # "Cost £", and then "1. Track"
        if self._cell_break(j) and self.tokens[j].kind == "num":
            figure, code = self.tokens[j].text, self.tokens[i].kind == "word"
            if (code and len(figure) == 1) or (code and _YEAR.fullmatch(figure)):
                return None  # "RM/DM", and then a column of levels; "GBP" over a year
        if self.low(j) == "[" and self._adjacent(j):
            drafted = self.number_at(j + 1)  # "£[5,000]", still to be agreed
            if drafted and not drafted.words and self.low(drafted.end) == "]":
                return self._make(i, drafted.end + 1, "money", drafted, currency)
            closing = self._placeholder_end(j)  # "£[insert amount]"
            return self._make(i, closing, "money", None, currency) if closing else None
        if self.low(i - 1) == "[" and self.low(j) == "]":
            if self.tokens[j + 1 : j + 2] and self.tokens[j + 1].kind == "blank":
                return self._make(i, j + 2, "money", None, currency)  # "[EUR]________"
            if self._adjacent(j) and self._adjacent(i):
                return None  # "[EUR]" says which currency, or lets the reader choose one
            return self._make(i, j, "money", None, currency)  # "[£    ]"
        if self.low(j) in _TO_FILL_IN and self.low(i - 1) == "[" and not self._new_paragraph(j):
            closing = self._placeholder_end(i - 1)  # "[£insert figure]"
            return self._make(i, closing - 1, "money", None, currency) if closing else None
        signed = (
            self.low(j) in {"-", "−"}
            and self._adjacent(j + 1)
            and self.tokens[j + 1].kind == "num"
            and "\n" not in self.text[self.tokens[j - 1].end : self.tokens[j].start]
        )
        if signed and self._adjacent(j) and self.tokens[j - 1].kind == "word":
            return None  # an identifier like "RM-83A", as distinct from "USD -83"
        j += signed
        blank = self.tokens[j].kind == "blank"
        number = None if blank else self.number_at(j, with_currency=True)
        if number is not None and number.words:
            return None
        end = j + 1 if number is None else number.end
        if number and currency.code == "GBP" and self.tokens[i].kind == "sym":
            number = self._old_money(number)
            end = number.end
        nil = number is None and not blank
        if nil and not self._nil_dash(j):
            return None
        if nil:
            number = _Number(Decimal(0), j + 1)
        if blank and self._scale(end, True):
            end += 1
        after = self.currency_at(end, before_number=False)
        if after and (after.basis == "stated" or after.code == currency.code):
            clash = currency.basis == "stated" and after.code != currency.code
            # In "$5 $6" and "$ - $ -" the second sign belongs to the next figure.
            signs = self.tokens[currency.end - 1].kind == self.tokens[end].kind == "sym"
            clash = clash or signs or self._new_paragraph(end)
            if "\t" in self.text[self.tokens[end - 1].end : self.tokens[end].start]:
                clash = True
            following = self.number_at(after.end) if after.end < len(self.tokens) else None
            if following and (self._cell_break(after.end) or self._count_follows(after.end)):
                following = None  # "$3,500 USD", and then "16." opens the next clause
            if not clash and not (following and after.end == end + 1 and not self._adjacent(end)):
                currency, end = replace(after, basis=after.basis), after.end
        elif self.tokens[i].low == "$" and self._country_after(end):
            currency = _Currency(DOLLAR_PREFIXES[self.tokens[end].text], end + 1, "stated")
            end += 1
        found = self._make(i, end, "money", number, currency)
        return self._negative(found, i) if signed else found

    def _new_paragraph(self, i: int) -> bool:
        """Tell whether a blank line stands before token ``i``."""
        if not 0 < i < len(self.tokens):
            return False
        return self.text.count("\n", self.tokens[i - 1].end, self.tokens[i].start) >= 2

    def _country_after(self, i: int) -> bool:
        """Tell whether token ``i`` is the country in "$100 US.", and not the start of a name."""
        if i >= len(self.tokens) or self.tokens[i].text not in DOLLAR_PREFIXES:
            return False
        if self._adjacent(i) or "\n" in self.text[self.tokens[i - 1].end : self.tokens[i].start]:
            return False
        return i + 1 == len(self.tokens) or self.tokens[i + 1].low in {".", ",", ";", ")"}

    def _nil_dash(self, i: int) -> bool:
        """Tell whether token ``i`` is the dash that means nothing in an account: "$ -"."""
        if self.low(i) not in {"-", "–", "—"} or self._adjacent(i + 1):
            return False
        if self._new_paragraph(i):
            return False
        if i + 1 >= len(self.tokens):
            return True
        after = self.tokens[i + 1]
        between = self.text[self.tokens[i].end : after.start]
        return "\n" in between or after.low in {"|", "$", "£", "€"} or after.kind == "num"

    def _old_money(self, pounds: _Number) -> _Number:
        """Read the shillings and pence of "£3 10s. 6d."."""
        if pounds.scaled or pounds.fraction or pounds.value != int(pounds.value):
            return pounds
        value, i = pounds.value, pounds.end
        for letter, most, parts in (("s", 20, 20), ("d", 12, 240)):
            k = i + (self.low(i) == ",")
            if self.low(k + 1) != letter:
                break
            digits = self.tokens[k].text
            if len(digits) > LONGEST_NUMBER or not digits.isdecimal():
                break
            figure = int(digits)
            if figure >= most:
                break
            value, i = value + Decimal(figure) / parts, k + 2
            i += self.low(i) == "." and self._adjacent(i)
        return pounds if i == pounds.end else replace(pounds, value=value, end=i, alternatives=())

    def _placeholder_end(self, i: int) -> int | None:
        """Return the end of a note such as "[insert amount]" that stands for a figure."""
        noted, plain = False, True
        for k in range(i + 1, min(i + 60, len(self.tokens))):
            word = self.low(k)
            if word == "]":
                return k + 1 if noted or (plain and i + 1 < k < i + 10) else None
            if word in {"[", "%", "percent"} or (k > i + 1 and word in _SYMBOLS):
                return None  # "$[insert $ amount equal to 25% of the Price]"
            noted = noted or word in _TO_FILL_IN
            plain = plain and self.tokens[k].kind == "word"
        return None

    def _from_number(self, i: int, number: _Number | None, *, nested: bool) -> Mention | None:
        blank = self.tokens[i].kind == "blank"
        if not blank and number is None:
            return None
        end = i + 1 if number is None else number.end
        first_end = end
        # "five hundred (500) dollars"
        inner = (
            self.bracketed_number(end)
            if self.low(end) == "(" and (not self._cell_break(end) or (number and number.words))
            else None
        )
        issues: tuple[str, ...] = ()
        if inner is not None:
            second, end = inner
            if number is not None and second is not None and second.value != number.value:
                issues = ("words_and_figures_differ",)
                if number.words and self.low(i - 1) in _UNITS.keys() | {"comma", "point"}:
                    number = second  # "twelve comma four seven (12.47) per cent"
        if inner is not None and number is not None and self.low(end) in _AFTER_BRACKET:
            # "five (5) million pounds"
            value = number.value * _AFTER_BRACKET[self.low(end)]
            number, first_end, end = replace(number, value=value, scaled=True), end + 1, end + 1
        unit = self._unit_at(i, end, number)
        if unit is None and end != first_end:
            unit, end, issues = self._unit_at(i, first_end, number), first_end, ()
        if unit is None and number and self.low(end) in {"pound", "pounds"}:
            # An adjoining subunit settles this use of "pounds" even in a document about weights.
            total, after = self._shillings_and_pence(number.value, end + 1, shillings=False)
            if after > end + 1:
                pounds = _Currency("GBP", end + 1, "stated")
                return self._make(i, after, "money", replace(number, value=total), pounds, issues)
        if unit is None and nested:
            return None
        if unit is None:
            return self._part_of_rate(i, number) or self._words_then_money(i, number)
        form, last, currency = unit
        shillings = self.low(last - 1) in {"shilling", "shillings"}
        in_words = shillings or self.low(last - 1) in {"pound", "pounds", "sterling"}
        if currency and number and currency.code == "GBP" and in_words:
            worth = number.value * currency.factor
            total, after = self._shillings_and_pence(worth, last, shillings=shillings)
            if after > last:
                number, last = replace(number, value=total / currency.factor), after
        if currency and currency.factor == 1 and number and self.low(last) == "and":
            # "one hundred dollars and eighty-nine cents"
            small = self.number_at(last + 1)
            if small and small.value < 100 and self.low(small.end) in SUBUNITS:
                cents = small.value * Decimal("0.01")
                number, last = replace(number, value=number.value + cents), small.end + 1
            elif self.low(last + 1) in {"no", "00", "xx"} and self._says(last + 2, "/", "100"):
                last += 4  # "Eighty Thousand Dollars and No/100's"
                if self.low(last) in {"'", "’"} and self.low(last + 1) == "s":
                    last += 2
                last += self._adjacent(last) and self.low(last) in {"s", "ths"}
        return self._make(i, last, form, number, currency, issues)

    def bracketed_number(self, i: int) -> tuple[_Number | None, int] | None:
        """Return the number in brackets at ``i`` and the position after the bracket."""
        if self.low(i) != "(" or i + 1 >= len(self.tokens):
            return None
        if self.tokens[i + 1].kind == "blank" and self.low(i + 2) == ")":
            return None, i + 3
        number = self.number_at(i + 1)
        if number is None:
            return None
        end = number.end + (self.low(number.end) == "%")  # "eight (8%) percent"
        return (number, end + 1) if self.low(end) == ")" else None

    def _unit_at(
        self, first: int, i: int, number: _Number | None
    ) -> tuple[str, int, _Currency | None] | None:
        """Return the unit that follows a number, if there is one."""
        if number and self.low(first - 1) == "by" and self.low(first - 2) == "multiplied":
            named = self._written_unit(first, i, number)
            return named or ("multiple", i, None)
        return self._written_unit(first, i, number)

    def _written_unit(
        self, first: int, i: int, number: _Number | None
    ) -> tuple[str, int, _Currency | None] | None:
        if i >= len(self.tokens):
            return None
        if (
            self.low(i) == "_"
            and self.low(first - 1) == "_"
            and self.low(i + 1) in {"%", "percent"}
        ):
            return "percent", i + 2, None  # "_1_%", a form filled in
        word, following = self.low(i), self.low(i + 1)
        if word in {"%", "percent", "pct", "percentum", "％"}:
            return "percent", i + 1 + 2 * self._says(i + 1, "per", "cent"), None
        if word == "per" and following in {"cent", "centum"}:
            # "90 per cent. (90%)": the older British style keeps a full stop
            stop = self.low(i + 2) == "." and self.low(i + 3) == "("
            return "percent", i + 2 + stop, None
        if word in {"percentage", "percent"} and following in {"point", "points"}:
            return "percent", i + 2, None
        if word in {"basis", "basis-point"} and following in {"point", "points"}:
            return "bps", i + 2, None
        if word in {"bps", "bp"}:
            return "bps", i + 1, None
        pence = word == "p" and self._adjacent(i) and number and not number.words
        pence = pence and self.tokens[i - 1].text not in _SCREEN_SIZES
        if self._adjacent(i - 1) and self.tokens[i - 2].kind == "word":
            pence = False  # the postcode "SW1P"
        if pence and (self.has_pounds or following in {"per", "a", "/"}):
            pounds = _Currency("GBP", i + 1, "stated" if self.has_pounds else "assumed")
            return "money", i + 1, replace(pounds, factor=Decimal("0.01"))
        if word in {"mill", "mills"} and following in {"per", "/"} and number:
            # a tenth of a cent, used in electricity rates
            return "money", i + 1, replace(self._settle("$", i + 1), factor=Decimal("0.001"))
        if word in SUBUNITS:
            base = SUBUNITS[word]
            if base == "dollar" and (own := self._cents_of()):
                return "money", i + 1, _Currency(own, i + 1, "document", factor=Decimal("0.01"))
            currency = (
                _Currency("EUR", i + 1, "stated") if base == "euro" else self._settle(base, i + 1)
            )
            return "money", i + 1, replace(currency, factor=Decimal("0.01"))
        if number is None:
            named = self.currency_at(i, before_number=False)
            if named and self.tokens[i].kind == "sym" and word != "€":
                return None  # a sign belongs to the amount after it
            return ("money", named.end, named) if named else None
        if word in {"shilling", "shillings"} and not self._east_africa():
            return "money", i + 1, _Currency("GBP", i + 1, "stated", factor=Decimal("0.05"))
        j = i + 1 if word == "of" and number.scaled else i
        currency_ = self.currency_at(j, before_number=False)
        if currency_ and self.tokens[j].kind == "word" and self._new_line_code(i, j):
            currency_ = None
        if currency_ and not self._starts_next_amount(j, currency_):
            return "money", currency_.end, currency_
        if word == "times" and following not in _NOT_MULTIPLES:
            return "multiple", i + 1, None
        if word == "x" and self._adjacent(i) and not number.words:
            # not "16677X 105" (an identifier), "10-2x1x1.jpg" or "TMS320C54x"
            inside = self._adjacent(first) and self.tokens[first - 1].text[-1].isalnum()
            if first > 1 and self._adjacent(first) and self.low(first - 1) == "-":
                before = self.tokens[first - 2].text  # "0318-552X" numbers a journal
                inside = inside or (len(before) == 4 and self._adjacent(first - 1))
            joined = self._adjacent(i + 1) and self.tokens[i + 1].kind != "punct"
            return (
                None if inside or joined or number.value > _LARGEST_X else ("multiple", i + 1, None)
            )
        split = self.number_at(i + 3) if self._says(i, "-", "for", "-") else None
        if split and split.value and not split.words:  # "a 2-for-1 split"
            return "ratio", split.end, None
        if word in {":", "to"} and number.value > 0:
            below = self.number_at(i + 1)
            if (
                below
                and below.value == 1
                and below.end == i + 2
                and self._reads_as_ratio(first, i + 1)
            ):
                return "ratio", below.end, None
        return None

    def _new_line_code(self, end: int, j: int) -> bool:
        """Tell "12" at the end of one line from "EUR - pay table" at the start of the next."""
        figure = self.tokens[end - 1]
        between = self.text[figure.end : self.tokens[j].start]
        return "\n" in between and figure.kind == "num" and len(figure.text) < 3

    def _cents_of(self) -> str | None:
        """Return what "cents" are part of where the text names one such currency, no dollar."""
        if self._cents is None:
            dollars = "$" in self.text or re.search(r"\bdollars?\b", self.text, re.IGNORECASE)
            named = {code for code, form in _HUNDREDTHS.items() if form.search(self.text)}
            self._cents = "" if dollars or len(named) != 1 else named.pop()
        return self._cents or None

    def numbers_a_line(self, j: int) -> bool:
        """Tell whether token ``j`` is the "1" of "1. Track" at the start of a line."""
        number = self.tokens[j].text
        if not number.isdecimal() or len(number) > 2 or j + 2 >= len(self.tokens):
            return False
        above = "\n" in self.text[self.tokens[j - 1].end : self.tokens[j].start]
        return above and self.low(j + 1) == "." and self.tokens[j + 2].text[0].isupper()

    def _east_africa(self) -> bool:
        """Tell whether a shilling may be a Kenyan, Tanzanian or Ugandan one."""
        if self._african is None:
            self._african = bool(_EAST_AFRICA.search(self.text))
        return self._african

    def _cell_break(self, i: int) -> bool:
        """Tell whether a line or tab separates this token from the last."""
        gap = self.text[self.tokens[i - 1].end : self.tokens[i].start]
        return "\t" in gap or "\n" in gap or "\r" in gap

    def _shillings_and_pence(
        self, value: Decimal, i: int, *, shillings: bool
    ) -> tuple[Decimal, int]:
        """Shillings and names like "sixpence" mark old money. Plain pence are decimal."""

        def following(at: int) -> int:
            at += self.low(at) == ","
            return at + (self.low(at) == "and")

        k = following(i)
        small = self.number_at(k)
        if (
            not shillings
            and small
            and small.value < 20
            and self.low(small.end) in {"shilling", "shillings"}
        ):
            value, i = value + small.value / 20, small.end + 1
            shillings = True
            k = following(i)
            small = self.number_at(k)
        if self.low(k) in _PENCE:
            return value + Decimal(_PENCE[self.low(k)]) / 240, k + 1
        parts = 240 if shillings else 100
        if small and small.value < parts and self.low(small.end) in {"penny", "pence"}:
            return value + small.value / parts, small.end + 1
        return value, i

    def _count_follows(self, i: int) -> bool:
        """In "5 USD 30 days later", the 30 is a count, not the amount."""
        unit = self.low(i + 1)
        return (
            unit in _COUNT_AFTER_PRICE
            or unit in SUBUNITS
            or unit in {"%", "％", "‰"}
            or (unit == "per" and self.low(i + 2) in {"cent", "centum"})
            or bool(re.fullmatch(r"(?:19|20)\d\d", self.low(i)))
        )

    def _starts_next_amount(self, first: int, currency: _Currency) -> bool:
        """In "5 USD 20", the code belongs to the 20, even with space on both sides."""
        i = currency.end
        marker = self.tokens[first]
        prefix = marker.kind == "sym" or marker.text in CURRENCIES or marker.text in _SYMBOLS
        if prefix and "\t" in self.text[self.tokens[first - 1].end : marker.start]:
            return True
        if i >= len(self.tokens) or self.tokens[i].kind != "num":
            return False
        if self._adjacent(i) or (prefix and self._cell_break(first)):
            return True
        if self._adjacent(first) or self._cell_break(i) or self._count_follows(i):
            return False
        # "5 USD 10 EUR" gives both currencies after their amounts.
        end = i + 1 + (self.low(i + 1) in _SCALES)
        return prefix and not self.currency_at(end, before_number=False)

    def _reads_as_ratio(self, first: int, below: int) -> bool:
        if "." in self.tokens[first].text or "." in self.tokens[below].text:
            return True
        near = self.tokens[max(0, first - 25) : below + 12]
        return any(t.low in {"ratio", "coverage", "leverage"} for t in near)

    def _part_of_rate(self, i: int, number: _Number | None) -> Mention | None:
        """Read "one half of one percent" as 0.5%, and "one-third of" as a share of 33.33%."""
        if number is None or not number.fraction or number.value >= 1:
            return None
        end = number.end
        inner = self.bracketed_number(end)
        if inner:
            end = inner[1]
        if self.low(end) != "of":
            return None
        whole = self.quantity_at(end + 1, nested=True) if end + 1 < len(self.tokens) else None
        if (
            whole
            and whole.quantity
            and whole.form in {"percent", "bps"}
            and whole.quantity.value <= Decimal("0.01")
        ):
            return self._make(
                i,
                whole.last,
                whole.form,
                replace(number, value=number.value * whole.quantity.value * 100),
            )
        if self.low(i - 1) in _ROUNDING:
            return None  # "rounded to the nearest 1/100th of a share"
        side = self.low(i - 1) in {"north", "south", "east", "west"}
        if (side and self.low(end) == "of") or self.low(end + 1) in {"lot", "lots"}:
            return None  # "the West Half of Lot 9" is a piece of land
        if self.low(end + 1) in {"a", "an", "one"} and self.low(end + 2) in _MEASURES | _BODY:
            return None  # "a quarter of a mile"
        return self._make(i, end, "percent", replace(number, value=number.value * 100))

    def _words_then_money(self, i: int, number: _Number | None) -> Mention | None:
        """Read "Two Thousand Five Hundred ($2,500.00)": the unit appears only in the figures."""
        if (
            number is None
            or not number.words
            or self.low(number.end) != "("
            or number.end + 1 >= len(self.tokens)
        ):
            return None
        inner = self._money_from_sign(number.end + 1)
        if inner is None or inner.quantity is None or self.low(inner.last) != ")":
            return None
        same = inner.quantity.value == number.value
        if same or number.value >= 100:  # "Section Two ($500)" is not a repeat
            stated = replace(inner.quantity, value=number.value)
            last = inner.last + 1
            again = self.currency_at(last, before_number=False)  # "Fifty ($50) Dollars"
            if again and again.code == inner.currency and self.tokens[last].kind == "word":
                last = again.end
            return replace(
                inner,
                quantity=stated,
                alternatives=inner.alternatives if same else (inner.quantity,),
                issues=inner.issues if same else (*inner.issues, "words_and_figures_differ"),
                start=self.tokens[i].start,
                end=self.tokens[last - 1].end,
                first=i,
                last=last,
            )
        return None

    def _join_bracketed(self, found: Mention) -> Mention:
        """Join "ten percent" and the "(10%)" that repeats it."""
        i = found.last
        if self.low(i) != "(" or i + 1 >= len(self.tokens):
            return found
        gap = self.text[found.end : self.tokens[i].start]
        if "\t" in gap or self._new_paragraph(i):
            return found
        if ("\n" in gap or "\r" in gap) and any(
            token.kind == "num" for token in self.tokens[found.first : i]
        ):
            return found  # "$500" and "($500)" on consecutive rows are two entries
        j = i + 1
        while found.form == "percent" and self.low(j) in {"+", "/", "-", "±"}:
            j += 1  # "five percent (+/-5%)"
        named = self.currency_at(j, before_number=False)
        if (
            found.form == "money"
            and named
            and self.low(named.end) == ")"
            and named.basis == "stated"
        ):
            quantity = replace(found.quantity, currency=named.code) if found.quantity else None
            return self._extend(
                replace(found, currency=named.code, currency_basis="stated"),
                quantity,
                (),
                named.end + 1,
            )
        if (
            found.form == "percent"
            and self.low(j) in {"i", "l"}
            and self.low(j + 1) == "%"
            and self.low(j + 2) == ")"
        ):
            return self._extend(found, found.quantity, (), j + 3)  # a scanned "(1%)"
        old = found.currency == "GBP" and self.low(j) == "l" and self._adjacent(j + 1)
        second = self.quantity_at(j, nested=True)
        if second is None:
            j += old  # "Pounds (L2,500)", as a typewriter had no pound sign
            number = self.number_at(j)
            if number and self.low(number.end) == ")" and found.quantity and found.form != "bps":
                shown = found.quantity.value * (100 if found.form == "percent" else 1)
                scanned = found.form == "percent" and number.value == shown * 100 + 16
                if number.value == shown or scanned:  # a scanner reads "30%" as "3016"
                    return self._extend(found, found.quantity, (), number.end + 1)
            return found
        if second.form != found.form or self.low(second.last) != ")":
            return found
        a, b = found.quantity, second.quantity
        keeper = second if second.currency_basis == "stated" else found
        issues: tuple[str, ...] = ()
        others = found.alternatives
        if a and b:
            ours = {found.currency, *(q.currency for q in found.alternatives)}
            theirs = {second.currency, *(q.currency for q in second.alternatives)}
            if not ours & theirs:
                if a.value == b.value:
                    return self._extend(found, a, ("currencies_differ",), second.last + 1)
                return found  # "$100 (EUR 90)" is a conversion, not a repeat
            if a.value != b.value:
                kinds = {self.tokens[m.first].kind for m in (found, second)}
                in_words = "word" in kinds or found.form == "percent"
                if min(a.value, b.value) == 0 or not in_words:
                    return found  # figures then figures: two separate amounts
                issues, others = ("words_and_figures_differ",), (b, *others)
            a = replace(a, currency=keeper.currency)
        joined = replace(
            found,
            currency=keeper.currency,
            currency_basis=keeper.currency_basis,
            alternatives=others,
        )
        return self._extend(joined, a or b, issues, second.last + 1)

    def _extend(
        self, found: Mention, quantity: Quantity | None, issues: tuple[str, ...], last: int
    ) -> Mention:
        settled = found.currency_basis == "stated"
        others = tuple(q for q in found.alternatives if not settled or q.currency == found.currency)
        return replace(
            found,
            quantity=quantity,
            alternatives=others,
            issues=(*found.issues, *issues),
            end=self.tokens[last - 1].end,
            last=last,
        )

    # ---- the whole document

    def mentions(self) -> Iterator[Mention]:
        """Return every quantity, in order and without overlaps."""
        previous: Mention | None = None
        for found in self._all_mentions():
            if self._is_noise(found, previous):
                continue
            at = bisect_left(self._mended, found.start)
            if at < len(self._mended) and self._mended[at] < found.end:
                read = (*found.issues, "letter_read_as_digit")
                yield self._captioned(replace(found, issues=read))
            else:
                yield self._captioned(found)
            previous = found

    def _captioned(self, found: Mention) -> Mention:
        """Apply "(Rs. in lakhs)" and "Amounts in EUR thousand." to the figures below."""
        if self._captions is None:
            self._captions = [
                (m.end(), _caption_end(self.text, m.end()), _SCALES[m["scale"].casefold()])
                for m in _CAPTION.finditer(self.text)
            ]
        if found.form != "money" or found.quantity is None or "\n" not in self.text:
            return found
        for begin, end, scale in self._captions:
            if not begin <= found.start < end or "scale_from_heading" in found.issues:
                continue
            scaled = any(
                self.low(k) in _SCALES | _SHORT_SCALES for k in range(found.first, found.last)
            )
            power = len(str(scale)) - 1
            if not scaled and not _in_full(found.quantity.value, max(6, power)):
                return _rescaled(found, power)
        return found

    def _is_noise(self, found: Mention, previous: Mention | None) -> bool:
        if is_debris(self.text, found.start, found.end):
            return True
        if found.form == "bps":
            return is_label(self.text, found.start, found.end)
        if found.form != "money":
            return False
        if self.tokens[found.first].text == "000":
            return True  # "in '000 EUR"
        if is_label(self.text, found.start, found.end):
            return True
        # "6,400 EUR (sjx thousand four hundred Euros)": a repeat with a slip in it
        if not previous or previous.form != "money" or found.currency != previous.currency:
            return False
        opened = self.low(previous.last) == "(" and self.low(found.last) == ")"
        words = range(previous.last + 1, found.last)
        return (
            opened
            and found.first - previous.last < 6
            and found.first > previous.last + 1
            and all(self.tokens[k].kind == "word" or self.low(k) in _HYPHENS for k in words)
            and any(self.low(k) in _SCALES or self.low(k) == "hundred" for k in words)
        )

    def _all_mentions(self) -> Iterator[Mention]:
        # Both readers produce spans in order. Keep one written amount pending so its
        # heading can still supply a scale. Inserting cells into a long list costs a
        # shift of every written amount that follows, once for every bare figure.
        written = self._written()
        upcoming = next(written, None)
        near: Mention | None = None
        for cell in table_cells(self.text):
            while upcoming and upcoming.start < cell.end:
                if near:
                    yield near
                near = upcoming
                upcoming = next(written, None)
            if near and near.end > cell.start:
                if cell.accounting and cell.start <= near.start and near.end <= cell.end:
                    # A complete cell such as "($100)" supplies a sign that prose lacks.
                    near = self._from_table(cell) or near
                elif cell.value is None and near.form == "money" and near.quantity:
                    if cell.scale and not _in_full(near.quantity.value, cell.scale):
                        near = _rescaled(near, cell.scale)
                    near = _column_currency(near, cell.code)
            elif own := self._from_table(cell):
                if near:
                    yield near
                near = own
        if near:
            yield near
        if upcoming:
            yield upcoming
        yield from written

    def _from_table(self, cell: Cell) -> Mention | None:
        """Turn a bare figure that its table shows to be money into a mention."""
        if cell.value is not None and _in_full(cell.value.scaleb(-cell.scale), cell.scale):
            cell = replace(cell, value=cell.value.scaleb(-cell.scale), scale=0)
        first = bisect_left(self.tokens, cell.start, key=lambda t: t.start)
        last = bisect_left(self.tokens, cell.end, key=lambda t: t.start)
        if last <= first or self.tokens[first].start != cell.start or cell.value is None:
            return None
        if self.tokens[last - 1].end != cell.end:
            return None
        issues: tuple[str, ...] = ("scale_from_heading",) if cell.scale else ()
        if cell.accounting:
            issues = (*issues, "accounting_parentheses")
        elif cell.value.is_signed():
            issues = (*issues, "minus_sign_before")
        currency = None
        if cell.form == "money":
            if cell.accounting:
                currency = self.currency_at(first + (self.low(first) == "("), before_number=True)
            if currency is None:
                currency = (
                    _Currency(cell.code, last, "table")
                    if cell.code
                    else replace(self._settle("$", last), basis="table")
                )
        found = self._make(first, last, cell.form, _Number(cell.value, last), currency, issues)
        return _column_currency(found, cell.code)

    def _written(self) -> Iterator[Mention]:
        """Return the quantities that say what they are beside the number."""
        i, count = 0, len(self.tokens)
        while i < count:
            if self._plain_word(i):
                i += 1
                continue
            found, number = self._quantity_or_number(i)
            if found is None and number is None:
                twice = self._twice_at(i)
                if twice:
                    yield twice
                i += 1
                continue
            pair = self._range_at(i, found, number)
            if pair:
                yield from pair
                i = pair[1].last
                continue
            if found:
                yield found
                i = found.last
                continue
            # Step over a plain number whole, so its tail is not read again as something else.
            i = number.end if number else i + 1

    def _plain_word(self, i: int) -> bool:
        """Tell quickly that no quantity starts at token ``i``. Most words are like that."""
        token = self.tokens[i]
        return (
            token.kind == "word"
            and token.low != "negative"
            and token.low not in _WORD_OPENERS
            and token.text not in CURRENCIES
            and token.text not in _SYMBOLS
            and self.low(i + 1) not in {"$", "＄"}
        )

    def _changes_before(self, i: int) -> bool:
        """Tell "increased from $5 to $6", an old and a new amount, from a range."""
        if self.low(i - 1) != "from":
            return False
        near = [self.low(k) for k in range(max(0, i - 12), i) if self._same_sentence(k, i)]
        return any(w.startswith(_CHANGE_STEMS) for w in near)

    def _twice_at(self, i: int) -> Mention | None:
        factor = _TIMES.get(self.low(i))
        nouns = {"the", "its", "his", "her", "their", "such", "that", "your", "our", "any"}
        if factor and self.low(i + 1) in nouns:
            return self._make(i, i + 1, "multiple", _Number(Decimal(factor), i + 1))
        return None

    def _range_at(
        self, i: int, low: Mention | None, number: _Number | None
    ) -> tuple[Mention, Mention] | None:
        """Read "$5-10 million", "between 5 and 10 percent", "$1,000 to $2,000"."""
        end = low.last if low else number.end if number else i
        joiner = self.low(end)
        if end == i or not (
            joiner in {"to", "through", *_HYPHENS} or (joiner == "and" and self._between_before(i))
        ):
            return None
        j = end + 1
        if (
            j >= len(self.tokens)
            or not self._same_sentence(i, j)
            or (joiner in _HYPHENS and (self._cell_break(end) or self._cell_break(j)))
            or (low and low.form in {"multiple", "ratio"})
        ):
            return None
        if self._changes_before(i):
            return None
        apart = not self._adjacent(end) and joiner in _HYPHENS
        if apart and number and _YEAR.fullmatch(self.tokens[i].text) and not low:
            return None  # "2031 - EUR 48,200" gives the amount for a year
        high = self.quantity_at(j)
        if low and high:
            if low.form != high.form or low.quantity is None or high.quantity is None:
                return None
            possible = {low.currency, *(q.currency for q in low.alternatives)}
            if low.form == "money" and high.currency not in possible:
                return None
            if low.form == "money" and joiner != "and":
                low = self._borrow_scale(low, high)
            if low.quantity is None or high.quantity is None:
                return None
            if (
                low.form == "money"
                and high.currency_basis == "stated"
                and low.currency != high.currency
            ):
                low = replace(low, currency=high.currency, currency_basis="stated", alternatives=())
                low = (
                    replace(low, quantity=replace(low.quantity, currency=high.currency))
                    if low.quantity
                    else low
                )
            if low.quantity and high.quantity and low.quantity.value > high.quantity.value:
                return None
            return replace(low, range_end="low"), replace(high, range_end="high")
        if number and self.low(i - 1) in _HEADINGS:
            return None  # "Section 4 - 5%"
        if number and high and high.quantity and high.form in {"percent", "bps", "money"}:
            return self._lend_unit(i, number, high)
        if low and low.quantity and low.form == "money" and low.currency:
            top = self.number_at(j + self._negative_at(j), with_currency=True)
            if top and (top.scaled or joiner in _HYPHENS or self._negative_at(j)) and not top.words:
                return self._lend_scale(low, j, top)
        return None

    def _between_before(self, i: int) -> bool:
        return any(self.low(k) in {"between", "from"} for k in range(max(0, i - 3), i))

    def _lend_unit(self, i: int, number: _Number, high: Mention) -> tuple[Mention, Mention] | None:
        if high.quantity is None:
            return None
        if number.fraction or self.tokens[high.first + self._negative_at(high.first)].kind == "sym":
            return None  # "10 to $20": the first number is something else
        currency = (
            _Currency(high.currency, number.end, high.currency_basis)
            if high.currency_basis
            else None
        )
        low = self._make(i, number.end, high.form, number, currency)
        if self._negative_at(i):
            low = self._negative(low, i)
        if high.form == "money":
            low = self._borrow_scale(low, high)
        if low.quantity is None or low.quantity.value > high.quantity.value:
            return None
        return replace(low, range_end="low"), replace(high, range_end="high")

    def _borrow_scale(self, low: Mention, high: Mention) -> Mention:
        """Read "$1.5 to $2 million" as 1.5 million, and keep the literal reading too."""
        if low.quantity is None or abs(low.quantity.value) >= 1000:
            return low
        if any(self._scale(k, True) for k in range(low.first, low.last)):
            return low
        for k in range(high.first, high.last):
            scale = self._scale(k, True)
            if scale and scale >= 1000:
                value = low.quantity.value * scale
                literal = (low.quantity, *low.alternatives)
                return replace(
                    low, quantity=replace(low.quantity, value=value), alternatives=literal
                )
        return low

    def _lend_scale(self, low: Mention, j: int, top: _Number) -> tuple[Mention, Mention] | None:
        if low.quantity is None:
            return None
        currency = _Currency(low.currency, top.end, low.currency_basis or "assumed")
        high = self._make(j, top.end, "money", top, currency)
        if self._negative_at(j):
            high = self._negative(high, j)
        low = self._borrow_scale(low, high)
        if not low.quantity or not high.quantity or low.quantity.value > high.quantity.value:
            return None
        return replace(low, range_end="low"), replace(high, range_end="high")


def _ratio(text: str) -> Decimal:
    top, below = text.split("/")
    return Decimal(top) / Decimal(below)


def _column_currency(mention: Mention, code: str | None) -> Mention:
    """Let an explicit column unit settle an ambiguous sign, as in "$5" under "Price (CAD)"."""
    if (
        not code
        or not mention.quantity
        or mention.currency_basis not in {"assumed", "country", "law", "places"}
    ):
        return mention
    if mention.currency != code and not any(q.currency == code for q in mention.alternatives):
        return mention
    return replace(
        mention,
        currency=code,
        currency_basis="table",
        quantity=replace(mention.quantity, currency=code),
        alternatives=tuple(
            replace(q, currency=code)
            for q in mention.alternatives
            if q.currency == mention.currency
        ),
    )


_CAPTION = re.compile(
    r"\((?:amounts?[ \t]+|figures?[ \t]+)?(?:Rs\.?|INR|₹)?[ \t]*in[ \t]+(?:Rs\.?[ \t]*)?"
    r"(?P<scale>lakhs?|lacs?|crores?)\)",
    re.IGNORECASE,
)
_CAPTION_REACH = 3000


def _caption_end(text: str, begin: int) -> int:
    """Return where the table under a caption ends: at the first sentence or empty lines."""
    stop = re.compile(r"\n[ \t]*\n[ \t]*\n|\.[ \t]*\n").search(text, begin)
    return min(stop.start() if stop else len(text), begin + _CAPTION_REACH)


def _in_full(printed: Decimal, scale: int) -> bool:
    """Tell that a figure is printed in full although its table says "$ million"."""
    return scale >= 6 and abs(printed) >= 1_000_000


def _rescaled(mention: Mention, scale: int) -> Mention:
    """Apply "in thousands", said over a table, to a figure in it."""
    if mention.quantity is None:
        return mention
    return replace(
        mention,
        quantity=replace(mention.quantity, value=mention.quantity.value.scaleb(scale)),
        alternatives=tuple(replace(q, value=q.value.scaleb(scale)) for q in mention.alternatives),
        issues=(*mention.issues, "scale_from_heading"),
    )
