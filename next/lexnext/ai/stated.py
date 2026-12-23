"""Check that a typed value is really stated in a verbatim quote.

This is a checker, not an extractor. Each ``readings_*`` function lists every value a careful
English reader could take from the text, and :func:`stated` says whether a given value is one of
them. When the text is malformed or a figure might be part of a larger one, there is no reading:
accepting a value the quote does not state is worse than rejecting one it does.

How ambiguous text is read
--------------------------
Figures
    * ``1,000`` is one thousand only. ``1.000`` is 1 or 1000. ``1,5`` and ``1,50`` are decimal
      commas. ``1.000.000,00``, ``1'000'000``, ``1 000 000`` and ``10,00,000`` are grouped numbers.
    * In percentages a dot is always a decimal point: ``5.125%`` is never 5125%.
    * Groups of three digits split by one space are one number, so ``15 000`` does not state 15.
    * ``(5,000)`` is 5000 or -5000, but negative only in ``$(5,000)`` or ``(5)%``, and positive
      only when it restates a number (``five thousand (5,000)``). ``minus 5`` gives both signs;
      ``-5`` is negative.
    * A fraction without a finite decimal expansion (one third) has no reading.
    * Ordinals (``1st``, ``twenty-first``) are not numbers. Chains such as ``2024-03-01`` or
      ``10:30`` are not numbers either. ``5%`` states the number 5, and ``$5 million`` the number
      5000000 but not 5.
Lists
    * In "5, 7 and 10 days" every member shares the unit. Such a list must rise, end in "and" or
      "or", and either open the text or follow a word such as "within" or "of". In "Section 5 and
      10 days" the 5 is no duration.
Money
    * A bare ``$`` or "dollars" gives currency ``None`` and ``USD``, never another dollar.
      ``¥`` gives ``None``, ``JPY`` and ``CNY``; ``Rs`` and "rupees" give ``None`` and ``INR``.
    * ``R5,000`` and ``R5 million`` are rand. ``R5`` alone may be a label and has no reading.
    * A quote that names its currency does not support currency ``None``.
    * ``$5 to $7 million`` states five million and seven million, not five dollars.
Dates
    * All-figure dates give both day-first and month-first readings when both are possible.
    * Two-digit years 00-68 are 20xx and 69-99 are 19xx.
    * A full date does not support a partial one: "1 March 2024" does not state "March 2024". A
      model that drops the day has lost information, and callers should see that.
    * An impossible date (30 February) has no reading, not even its month and year. The same holds
      when the day is there but cannot be read ("the last day of March 2024", "the ___ day of March
      2024").
Durations
    * Units are never converted. "Working" and "banking" days are business days. "Trading" and
      "court" days are neither business nor plain days, so they have no reading.
    * "One year and six months" has no reading, since neither part alone is the duration. "One year
      or six months" has two.
    * "A year" is one year, but not in a rate ("$5 a year", "twice a year").

Every scan is linear in the length of the text, and no ``str`` makes these functions raise.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Context, Decimal, Inexact
from typing import Final

from lexnext.core.values import (
    DURATION_UNITS,
    DateValue,
    DurationValue,
    MoneyValue,
    NumberValue,
    PercentValue,
)

__all__ = [
    "Value",
    "readings_date",
    "readings_duration",
    "readings_money",
    "readings_number",
    "readings_percent",
    "stated",
]

_UNIT_RANK: Final = {name: rank for rank, name in enumerate(DURATION_UNITS)}


def _check_decimal(value: object, name: str) -> None:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal, not {type(value).__name__}")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")


type Value = Decimal | NumberValue | MoneyValue | PercentValue | DateValue | DurationValue


# --------------------------------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return text.split()


_SMALL: Final = {
    word: number
    for number, word in enumerate(
        _words(
            "zero one two three four five six seven eight nine ten eleven twelve thirteen "
            "fourteen fifteen sixteen seventeen eighteen nineteen"
        )
    )
}
_TENS: Final = {
    word: 10 * number
    for number, word in enumerate(
        _words("twenty thirty forty fifty sixty seventy eighty ninety"), start=2
    )
}
_HUNDRED: Final = frozenset({"hundred", "hundreds"})
_SCALES: Final = {
    word + plural: scale
    for word, scale in {
        "thousand": 10**3,
        "lakh": 10**5,
        "lac": 10**5,
        "million": 10**6,
        "crore": 10**7,
        "billion": 10**9,
        "trillion": 10**12,
    }.items()
    for plural in ("", "s")
}
_FIGURE_SCALES: Final = {
    **_SCALES,
    "hundred": 100,
    "hundreds": 100,
    "dozen": 12,
    "k": 10**3,
    "bn": 10**9,
}
# These also mean metres, millimetres, clause letters and so on: they scale only an amount of money.
_MONEY_SCALES: Final = {
    "m": 10**6,
    "mm": 10**6,
    "mn": 10**6,
    "mln": 10**6,
    "mio": 10**6,
    "mil": 10**6,
    "b": 10**9,
    "mrd": 10**9,
    "t": 10**12,
    "tn": 10**12,
    "trn": 10**12,
    "cr": 10**7,
}
_ORDINALS: Final = {
    word: number
    for number, word in enumerate(
        _words(
            "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
            "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
            "twentieth"
        ),
        start=1,
    )
} | {"thirtieth": 30}
_LATE_ORDINALS: Final = frozenset(
    _words(
        "fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth thousandth millionth "
        "billionth"
    )
)
_DENOMINATORS: Final = {
    "half": 2,
    "third": 3,
    "quarter": 4,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "sixteenth": 16,
    "twentieth": 20,
    "hundredth": 100,
    "thousandth": 1000,
}
_PLURAL_DENOMINATORS: Final = {
    "halves" if word == "half" else word + "s": n for word, n in _DENOMINATORS.items()
}
_CARDINALS: Final = frozenset({*_SMALL, *_TENS, *_HUNDRED, *_SCALES, "dozen"})
_NUMBER_WORDS: Final = _CARDINALS | {*_ORDINALS, *_LATE_ORDINALS, "hundredths", "thousandths"}
_VULGAR: Final = {
    char: (int(numerator), int(denominator))
    for char in "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
    for numerator, denominator in [unicodedata.normalize("NFKC", char).split("\u2044")]
}

_UNITS: Final = {
    alias: unit
    for unit, aliases in {
        "second": "second seconds sec secs",
        "minute": "minute minutes min mins",
        "hour": "hour hours hr hrs",
        "day": "day days",
        "week": "week weeks wk wks",
        "month": "month months mth mths mo mos",
        "quarter": "quarter quarters qtr qtrs",
        "year": "year years yr yrs",
    }.items()
    for alias in aliases.split()
}
_BUSINESS: Final = frozenset({"business", "working", "banking"})
_NEUTRAL: Final = frozenset(
    _words(
        "calendar consecutive successive continuous full whole complete clear additional further "
        "more fiscal financial contract"
    )
)

_SYMBOLS: Final[dict[str, tuple[str | None, ...]]] = {
    "$": (None, "USD"),
    "£": ("GBP",),
    "€": ("EUR",),
    "¥": (None, "JPY", "CNY"),
    "₹": ("INR",),
    "₩": ("KRW",),
    "₽": ("RUB",),
    "₺": ("TRY",),
    "₪": ("ILS",),
    "₫": ("VND",),
    "₴": ("UAH",),
    "฿": ("THB",),
    "₦": ("NGN",),
    "₱": ("PHP",),
}
_DOLLAR_PREFIXES: Final = {
    "us": "USD",
    "a": "AUD",
    "au": "AUD",
    "c": "CAD",
    "ca": "CAD",
    "can": "CAD",
    "cdn": "CAD",
    "hk": "HKD",
    "nz": "NZD",
    "s": "SGD",
    "sg": "SGD",
    "nt": "TWD",
    "r": "BRL",
    "mx": "MXN",
    "j": "JMD",
    "tt": "TTD",
    "bz": "BZD",
}
_DOLLAR_CODES: Final = frozenset(
    _words(
        "USD AUD CAD HKD NZD SGD TWD BRL MXN JMD TTD BZD BBD BSD BMD KYD FJD GYD LRD NAD SBD SRD "
        "XCD"
    )
)
# ALL (lek) and TOP (pa'anga) are left out: in capitals they are nearly always English words.
_CODES: Final = _DOLLAR_CODES | frozenset(
    _words(
        "AED AFN AMD ANG AOA ARS AWG AZN BAM BDT BGN BHD BIF BND BOB BTN BWP BYN CDF CHF CLP CNY "
        "COP CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FKP GBP GEL GHS GIP GMD GNF GTQ HNL "
        "HTG HUF IDR ILS INR IQD IRR ISK JOD JPY KES KGS KHR KMF KPW KRW KWD KZT LAK LBP LKR LSL "
        "LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MYR MZN NGN NIO NOK NPR OMR PAB PEN PGK "
        "PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SCR SDG SEK SHP SLE SOS SSP STN SYP SZL THB TJS "
        "TMT TND TRY TZS UAH UGX UYU UZS VES VND VUV WST XAF XOF XPF YER ZAR ZMW"
    )
)
_LOWER_CODES: Final = frozenset(_words("usd eur gbp chf jpy aud hkd sgd nzd inr cny"))
_CURRENCY_NAMES: Final[dict[str, tuple[str | None, ...]]] = {
    "dollar": (None, "USD"),
    "euro": ("EUR",),
    "pound": ("GBP",),
    "pounds sterling": ("GBP",),
    "pound sterling": ("GBP",),
    "british pound": ("GBP",),
    "yen": ("JPY",),
    "japanese yen": ("JPY",),
    "yuan": ("CNY",),
    "renminbi": ("CNY",),
    "chinese yuan": ("CNY",),
    "rmb": ("CNY",),
    "rupee": (None, "INR"),
    "indian rupee": ("INR",),
    "pakistani rupee": ("PKR",),
    "franc": (None,),
    "swiss franc": ("CHF",),
    "peso": (None,),
    "mexican peso": ("MXN",),
    "philippine peso": ("PHP",),
    "dirham": (None,),
    "uae dirham": ("AED",),
    "riyal": (None,),
    "saudi riyal": ("SAR",),
    "kroner": (None,),
    "danish kroner": ("DKK",),
    "norwegian kroner": ("NOK",),
    "kronor": ("SEK",),
    "swedish kronor": ("SEK",),
    "rand": ("ZAR",),
    "ringgit": ("MYR",),
    "baht": ("THB",),
    "zloty": ("PLN",),
    "shekel": ("ILS",),
    "ruble": ("RUB",),
    "rouble": ("RUB",),
    "naira": ("NGN",),
    "won": ("KRW",),
    "reais": ("BRL",),
    "us dollar": ("USD",),
    "american dollar": ("USD",),
    "united states dollar": ("USD",),
    "canadian dollar": ("CAD",),
    "australian dollar": ("AUD",),
    "new zealand dollar": ("NZD",),
    "singapore dollar": ("SGD",),
    "hong kong dollar": ("HKD",),
    "taiwan dollar": ("TWD",),
}
_CURRENCY_PHRASES: Final = {
    tuple(name.split()): codes
    for singular, codes in _CURRENCY_NAMES.items()
    for name in (singular, singular + "s")
}
_CURRENCY_NOUNS: Final = frozenset(phrase[-1] for phrase in _CURRENCY_PHRASES)
_DOLLAR_ADJECTIVES: Final = {
    "us": "USD",
    "american": "USD",
    "canadian": "CAD",
    "cdn": "CAD",
    "australian": "AUD",
}
_RAND_SCALES: Final = frozenset({"thousand", "million", "billion"})
_CENTS: Final = frozenset({"cent", "cents", "¢", "pence", "penny"})

_MONTHS: Final = {
    alias: number
    for number, aliases in enumerate(
        (
            "january jan",
            "february feb",
            "march mar",
            "april apr",
            "may",
            "june jun",
            "july jul",
            "august aug",
            "september sep sept",
            "october oct",
            "november nov",
            "december dec",
        ),
        start=1,
    )
    for alias in aliases.split()
}
_YEAR_CUES: Final = frozenset(
    _words("in of year during since by from until before after calendar fiscal fy")
)

# Words that lead into a list of amounts or days. After any other word the first number may be a
# label, as in "Section 5 and 10 days".
_LIST_CUES: Final = frozenset(
    _words("within of for at by than least most either between every each the")
)
_DAY_LIST_CUES: Final = frozenset(_words("on of by before after from until either between the"))

# --------------------------------------------------------------------------------------------------
# Exact arithmetic
# --------------------------------------------------------------------------------------------------

_MAX_DIGITS: Final = 60
"""Longer figures have no reading. Everything below then stays exact inside ``_EXACT``."""

_EXACT: Final = Context(prec=500, traps=[])
_ONE: Final = Decimal(1)
_HUNDREDTH: Final = Decimal("0.01")


def _times(left: Decimal, right: Decimal) -> Decimal:
    return _EXACT.multiply(left, right)


def _plus(left: Decimal, right: Decimal) -> Decimal:
    return _EXACT.add(left, right)


def _ratio(numerator: int, denominator: int) -> Decimal | None:
    """Return the exact quotient, or ``None`` when its decimal expansion never ends."""
    context = Context(prec=500, traps=[])
    quotient = context.divide(Decimal(numerator), Decimal(denominator))
    return None if context.flags[Inexact] else quotient


# --------------------------------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------------------------------

_FIGURE, _WORD, _FRACTION, _SYMBOL, _END = range(5)

# Dash variants, minus signs and slash variants fold to ASCII. Long dashes stay apart: they are
# never signs.
_FOLD: Final = (
    {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
    | dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2212\ufe63\u2043"), "-")
    | dict.fromkeys(map(ord, "\u2015\u2e3a\u2e3b\ufe58"), "\u2014")
    | dict.fromkeys(map(ord, "\u2044\u2215"), "/")
    | dict.fromkeys(map(ord, "\u2018\u2019\u02bc\u2032"), "'")
    | {0xFFE1: "£", 0xFFE5: "¥", 0xFE69: "$", 0xFE6A: "%"}
)
_INVISIBLE: Final = re.compile("[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")
_US: Final = re.compile(r"\bU\.S\.(?:A\.)?", re.IGNORECASE)
_TOKEN: Final = re.compile(
    r"(?P<gap>\s*)(?:(?P<figure>[0-9]+(?:[.,'][0-9]+)*)|(?P<fraction>[¼½¾⅐-⅞])"
    r"|(?P<word>(?:(?![¼½¾⅐-⅞])[^\W\d_])+)|(?P<symbol>\S))"
)
_KINDS: Final = {"figure": _FIGURE, "fraction": _FRACTION, "word": _WORD, "symbol": _SYMBOL}
_DASHES: Final = frozenset("-\u2014")
# Symbols that may stand between two figures without making them one token.
_SEPARATORS: Final = frozenset('()[]{}<>;|~\u2014%"\u201c\u201d') | frozenset(_SYMBOLS)

_GROUPED: Final = re.compile(
    r"[1-9][0-9]{0,2}(?:(?:,[0-9]{3})+|(?:'[0-9]{3})+)(?:\.[0-9]+)?"  # 1,000,000.00 and 1'000.00
    r"|[1-9][0-9]?(?:,[0-9]{2})+,[0-9]{3}(?:\.[0-9]+)?"  # 10,00,000.00
)
_GROUPED_BY_DOTS: Final = re.compile(
    r"[1-9][0-9]{0,2}(?:(?:\.[0-9]{3}){2,}|(?:\.[0-9]{3})+,[0-9]+)"
)
_PLAIN: Final = re.compile(r"(?:0|0?[1-9]|[1-9][0-9]+)")
_DECIMAL_POINT: Final = re.compile(r"(?:0|[1-9][0-9]*)\.[0-9]+")
_DECIMAL_COMMA: Final = re.compile(r"(?:[1-9][0-9]*,[0-9]{1,2}|0,[0-9]+)")
_ONE_DOT_GROUP: Final = re.compile(r"[1-9][0-9]{0,2}\.[0-9]{3}")
_GROUP_START: Final = re.compile(r"[1-9][0-9]{0,2}")
_GROUP_END: Final = re.compile(r"[0-9]{3}(?:\.[0-9]+|,(?:[0-9]{1,2}|[0-9]{4,}))")
_LOOSE_GROUPS: Final = re.compile(r"[0-9]{3}(?:,[0-9]{3})*(?:\.[0-9]+)?")
_SLASH_DENOMINATORS: Final = frozenset(_words("2 3 4 5 6 7 8 9 10 12 16 20 32 64 100 1000"))
_SHORT: Final = re.compile(r"[0-9]{1,4}")


def _parse_figure(figure: str) -> tuple[list[Decimal], list[Decimal]]:
    """Return the likely readings of a figure, then those that need a dot to group thousands."""
    if len(figure) > _MAX_DIGITS:
        return [], []
    if _PLAIN.fullmatch(figure) or _DECIMAL_POINT.fullmatch(figure):
        likely = [Decimal(figure)]
    elif _GROUPED.fullmatch(figure):
        likely = [Decimal(figure.replace(",", "").replace("'", ""))]
    elif _GROUPED_BY_DOTS.fullmatch(figure):
        likely = [Decimal(figure.replace(".", "").replace(",", "."))]
    elif _DECIMAL_COMMA.fullmatch(figure):
        likely = [Decimal(figure.replace(",", "."))]
    else:
        return [], []
    return likely, [Decimal(figure.replace(".", ""))] if _ONE_DOT_GROUP.fullmatch(figure) else []


@dataclass(slots=True)
class _Item:
    """One number in the text. With no values, it marks a number that could not be read safely."""

    start: int
    end: int
    values: list[Decimal]
    # Readings that take a dot as the thousands separator.
    dotted: list[Decimal] = field(default_factory=list)
    words: bool = False
    fraction: bool = False  # a bare fraction, which may be followed by "of"
    quarters: Decimal | None = None  # "three quarters" is 0.75, or three of the unit
    article: bool = False  # the numerator was "a"
    mantissa: Decimal | None = None  # the number before its scale word
    scale: Decimal = _ONE
    signs: tuple[int, ...] = (1,)

    def scaled(self, scale: Decimal) -> None:
        self.mantissa = self.values[0] if self.values else None
        self.values = [_times(value, scale) for value in self.values]
        self.dotted = []
        self.scale = scale
        self.fraction = False
        self.quarters = None

    def signed(self, *, dotted: bool = True) -> list[Decimal]:
        values = self.values + self.dotted if dotted else self.values
        return [
            value if sign > 0 else value.copy_negate() for value in values for sign in self.signs
        ]


@dataclass(slots=True)
class _Group:
    """A number, perhaps restated in brackets: "thirty (30)". Its unit should be at ``end``."""

    items: list[_Item]
    start: int
    end: int


type _Codes = tuple[str | None, ...]


class _Text:
    """The tokens of a text and the numbers in it."""

    def __init__(self, text: str) -> None:
        text = _INVISIBLE.sub("", text.replace("\r\n", "\n")).translate(_FOLD)
        text = _US.sub("US", text)
        self.kind: list[int] = []
        self.low: list[str] = []
        self.raw: list[str] = []
        self.gap: list[int] = []  # how much white space comes before the token
        for match in _TOKEN.finditer(text):
            name = match.lastgroup or "symbol"
            raw = match[name]
            self.kind.append(_KINDS[name])
            self.raw.append(raw)
            self.low.append(raw.lower())
            self.gap.append(len(match["gap"]))
        self.size = len(self.kind)
        if self.gap:
            self.gap[0] = 1
        # Padding makes small look-aheads safe, and look-behinds too, since index -1 is padding.
        self.kind += [_END] * 8
        self.low += [""] * 8
        self.raw += [""] * 8
        self.gap += [1] * 8
        self.has_currency = any(
            low in _SYMBOLS or low in _CURRENCY_NOUNS or self._code(i)
            for i, low in enumerate(self.low)
        )
        self._range_right = -1
        self.items = self._scan()
        self.groups = self._group()
        self.listed = self._lists()

    # -- small helpers -----------------------------------------------------------------------------

    def _code(self, i: int) -> str | None:
        raw = self.raw[i]
        if raw in _CODES:
            return raw
        return raw.upper() if raw in _LOWER_CODES or raw in ("Eur", "Usd", "Gbp") else None

    def glued(self, i: int) -> bool:
        return self.gap[i] == 0

    def next_word(self, i: int) -> int:
        """Return the word that carries on at ``i``, perhaps after a hyphen, or -1."""
        if self.kind[i] == _WORD:
            return i
        if self.low[i] == "-" and self.glued(i) and self.kind[i + 1] == _WORD:
            return i + 1
        return -1

    def lower_at(self, i: int) -> str:
        return self.low[i] if i >= 0 else ""

    # -- currencies --------------------------------------------------------------------------------

    def currency_before(self, i: int) -> tuple[_Codes, int] | None:
        """Return the currency written just before token ``i`` and where it starts.

        Codes are empty for a symbol with an unknown prefix ("X$").
        """
        p = i - 1
        low = self.lower_at(p)
        if low == "." and self.glued(p) and self.low[p - 1] == "rs":
            p, low = p - 1, "rs"
        if low in _SYMBOLS:
            codes: _Codes = _SYMBOLS[low]
            q = p - 1
            if low != "$":
                return (codes, q) if self._code(q) in codes else (codes, p)
            if self.kind[q] != _WORD:
                return codes, p
            code = self._code(q)
            if self.glued(p):
                known = code or _DOLLAR_PREFIXES.get(self.low[q])
                return ((known,), q) if known else ((), q)
            if self.raw[q] == "US":
                return ("USD",), q
            return ((code,), q) if code in _DOLLAR_CODES else (codes, p)
        if self.kind[p] != _WORD:
            return None
        if self.glued(p) and self.low[p - 1] == "$":
            code = self._code(p) or _DOLLAR_PREFIXES.get(low)
            return ((code,), p - 1) if code else None
        if code := self._code(p):
            return (code,), p
        if self._is_rand(p):
            return ("ZAR",), p
        named: dict[str, _Codes] = {
            "rs": (None, "INR"),
            "rm": ("MYR",),
            "euro": ("EUR",),
            "rmb": ("CNY",),
        }
        return (named[low], p) if low in named else None

    def _is_rand(self, p: int) -> bool:
        """Whether the word at ``p`` is the R of "R5,000" and not of a label such as "R5"."""
        if self.raw[p] != "R" or not self.glued(p + 1) or self.kind[p + 1] != _FIGURE:
            return False
        if self.glued(p) and self.low[p - 1] not in {"(", '"', "\u201c"}:
            return False
        figure = self.low[p + 1]
        if "," in figure:
            return _GROUPED.fullmatch(figure) is not None
        return self.low[p + 2] in _RAND_SCALES or (
            self.low[p + 2] == "000" and self.gap[p + 2] == 1
        )

    def currency_after(self, i: int) -> tuple[_Codes, int] | None:
        """Return the currency written at token ``i`` and where it ends."""
        if self.low[i] == "-" and self.glued(i) and self.kind[i + 1] == _WORD:
            i += 1
        low = self.low[i]
        if low == "(" and (inner := self._plain_currency(i + 1)) and self.low[inner[1]] == ")":
            return inner[0], inner[1] + 1
        return self._plain_currency(i)

    def _plain_currency(self, i: int) -> tuple[_Codes, int] | None:
        low = self.low[i]
        if low in _SYMBOLS:
            return _SYMBOLS[low], i + 1
        if self.kind[i] != _WORD:
            return None
        if self.low[i + 1] == "$" and self.glued(i + 1):
            code = self._code(i) or _DOLLAR_PREFIXES.get(low)
            return ((code,), i + 2) if code else None
        if code := self._code(i):
            return (code,), i + 1
        for length in (4, 3, 2, 1):
            codes = _CURRENCY_PHRASES.get(tuple(self.low[i : i + length]))
            if codes is None:
                continue
            end = i + length
            weight = self.low[end] in {"of", "weight", "lb", "lbs"} or self.low[end : end + 2] == [
                "per",
                "square",
            ]
            return None if self.low[end - 1] in {"pound", "pounds"} and weight else (codes, end)
        return None

    # -- numbers -----------------------------------------------------------------------------------

    def _scan(self) -> list[_Item]:
        items: list[_Item] = []
        i = 0
        while i < self.size:
            item = None
            if self.kind[i] in (_FIGURE, _FRACTION):
                item = self._figure_item(i)
            elif self.kind[i] == _WORD:
                item = self._word_item(i)
            if item is None:
                i += 1
            else:
                items.append(item)
                i = item.end
        return items

    def _spaced_figure(self, i: int) -> tuple[list[Decimal], list[Decimal], int]:
        """Read the figure at ``i``, joining groups of three digits split by single spaces."""
        first, j = self.low[i], i + 1
        if _GROUP_START.fullmatch(first):
            while (
                self.kind[j] == _FIGURE
                and self.gap[j] == 1
                and len(self.low[j]) == 3
                and not self._slash_figures(j)
            ):
                j += 1
            if self.kind[j] == _FIGURE and self.gap[j] == 1 and _GROUP_END.fullmatch(self.low[j]):
                j += 1
        if j > i + 1:
            joined = "".join(self.low[i:j])
            likely, dotted = (
                ([], []) if len(joined) > _MAX_DIGITS else _parse_figure(joined.replace(",", "."))
            )
            return likely, [], j
        likely, dotted = _parse_figure(first)
        k = j + 1 if self.low[j] in {",", "."} else j
        after = self.low[k]
        if self.kind[k] == _FIGURE and (
            # "5, 000" and "1234 000" are damaged figures, and so is "$1, 250,000".
            (len(after) >= 3 and after.startswith("0") and after[1].isdigit())
            or (
                self.low[j] == ","
                and _GROUP_START.fullmatch(first)
                and _LOOSE_GROUPS.fullmatch(after)
                and self.currency_before(i)
            )
        ):
            likely, dotted = [], []
        return likely, dotted, j

    def _slash_figures(self, i: int) -> bool:
        return (
            self.kind[i] == _FIGURE
            and self.low[i + 1] == "/"
            and self.glued(i + 1)
            and self.kind[i + 2] == _FIGURE
            and self.glued(i + 2)
        )

    def _slash_fraction(self, i: int) -> tuple[Decimal | None, int] | None:
        """Read a proper fraction such as 3/4 at ``i``.

        Its value is ``None`` when it has no exact decimal.
        """
        if not self._slash_figures(i):
            return None
        top, bottom = self.low[i], self.low[i + 2]
        # "30/60 days" is a pair of periods, so only customary denominators make a fraction.
        if (
            not _SHORT.fullmatch(top)
            or bottom not in _SLASH_DENOMINATORS
            or int(top) >= int(bottom)
        ):
            return None
        end = i + 3
        if self.low[end] in {"/", "-"} and self.glued(end) and self.kind[end + 1] == _FIGURE:
            return None
        if self.low[end] in {"th", "ths", "rd", "rds", "nd", "nds"} and self.glued(end):
            end += 1
        return _ratio(int(top), int(bottom)), end

    def _word_fraction(self, i: int) -> tuple[Decimal | None, int, Decimal | None] | None:
        """Read a fraction in words, such as "one-half" or "three quarters".

        Gives the value, the end, and the count if it may count quarters.
        """
        if self.low[i] == self.low[i + 1] == "one":
            i += 1  # "one one-hundredth"
        low = self.low[i]
        if low == "half":
            return Decimal("0.5"), i + 1, None
        numerator = 1 if low in {"a", "an"} else _SMALL.get(low, 0)
        n = self.next_word(i + 1)
        if not numerator or n < 0:
            return None
        name = self.low[n]
        bottom = (_DENOMINATORS if numerator == 1 else _PLURAL_DENOMINATORS).get(name)
        if bottom is None or (low in {"a", "an"} and name not in {"half", "quarter"}):
            return None
        spaced_quarters = name.startswith("quarter") and n == i + 1
        return _ratio(numerator, bottom), n + 1, Decimal(numerator) if spaced_quarters else None

    def _and_fraction(self, i: int) -> tuple[Decimal | None, int] | None:
        """Read "and a half", "and 50/100" or "and no/100" at ``i``."""
        if self.low[i] != "and":
            return None
        if (
            self.low[i + 1] in {"no", "xx", "zero"}
            and self.low[i + 2] == "/"
            and self.low[i + 3] == "100"
        ):
            return Decimal(0), i + 4
        if exact := self._slash_fraction(i + 1):
            return exact
        fraction = self._word_fraction(i + 1)
        return fraction[:2] if fraction else None

    def _figure_item(self, i: int) -> _Item:
        item = _Item(i, i + 1, [])
        likely: list[Decimal]
        dotted: list[Decimal] = []
        whole = self.kind[i] == _FIGURE and self.low[i].isdigit()
        part: tuple[Decimal | None, int] | None = None
        if self.kind[i] == _FRACTION:
            value = _ratio(*_VULGAR[self.low[i]])
            likely, item.fraction = [] if value is None else [value], True
        elif lone := self._slash_fraction(i):
            likely, item.end, item.fraction = [] if lone[0] is None else [lone[0]], lone[1], True
        else:
            likely, dotted, item.end = self._spaced_figure(i)
            e = item.end
            if whole and self.kind[e] == _FRACTION and self.gap[e] <= 1:
                part = _ratio(*_VULGAR[self.low[e]]), e + 1
            elif whole and self.low[e] == "-" and self.glued(e) and self.glued(e + 1):
                part = self._slash_fraction(e + 1)
                if self.kind[e + 1] == _FRACTION:
                    part = _ratio(*_VULGAR[self.low[e + 1]]), e + 2
            elif whole and self.gap[e]:
                part = self._slash_fraction(e) or self._and_fraction(e)
        if part:
            likely = [] if part[0] is None else [_plus(value, part[0]) for value in likely]
            item.end = part[1]
        if (
            self.kind[i - 1] == _SYMBOL
            and self.low[i - 1] == "."
            and self.glued(i)
            and self._leading_dot(i)
        ):
            likely = (
                [Decimal("0." + self.low[i])] if whole and len(self.low[i]) <= _MAX_DIGITS else []
            )
            dotted, item.start = [], i - 1
        item.values, item.dotted = likely, dotted
        if not self._chain(item):
            return item
        self._scale_figure(item)
        self._finish(item)
        return item

    def _leading_dot(self, i: int) -> bool:
        """Whether the dot before ``i`` starts a decimal such as ".5"."""
        before = self.low[i - 2]
        return (
            (self.gap[i - 1] > 0 and self.kind[i - 2] != _FIGURE)
            or before in _SYMBOLS
            or before in {"(", "-"}
        )

    def _chain(self, item: _Item) -> bool:
        """Handle figures joined by symbols. False means ``item`` cannot be read safely."""
        e = end = item.end
        while (
            self.kind[end] == _SYMBOL
            and self.glued(end)
            and self.low[end] not in _SEPARATORS
            and self.kind[end + 1] == _FIGURE
            and self.glued(end + 1)
        ):
            end += 2
        if end == e:
            return True
        if end == e + 2 and self.low[e] == "-" and item.values:
            following = self._spaced_figure(e + 1)[0]
            leading_zero = self.low[e + 1].startswith("0") and self.low[e + 1].isdigit()
            if following and item.values[0] < following[0] and not leading_zero:
                self._range_right = e + 1
                return True
        item.values, item.dotted, item.end = [], [], end
        return False

    def _in_money(self, item: _Item, end: int) -> bool:
        """Whether a letter such as "m" after ``item`` can be a scale."""
        start = item.start
        if self.currency_before(start) or self.currency_after(end):
            return True
        if self.lower_at(start - 1) not in {"-", "\u2014", "to"} or self.kind[start - 2] != _FIGURE:
            return False
        return self.currency_before(start - 2) is not None

    def _scale_figure(self, item: _Item) -> None:
        scale = _ONE
        for count in range(3):
            n = self.next_word(item.end)
            low = self.low[n] if n >= 0 else ""
            factor = _FIGURE_SCALES.get(low)
            if factor is None and low in _MONEY_SCALES:
                glued = self.glued(n) and self.has_currency
                factor = _MONEY_SCALES[low] if glued or self._in_money(item, n + 1) else None
            if factor is None:
                break
            if count == 2:
                item.values = []
                break
            scale = _times(scale, Decimal(factor))
            item.end = n + 1
        if scale == _ONE:
            return
        item.scaled(scale)
        # "5 million five hundred thousand", "1 million 500 thousand": not worth guessing.
        n = self.next_word(item.end)
        if n >= 0 and self.low[n] in _CARDINALS:
            item.values, item.end = [], self._skip_words(n)
        elif self.kind[item.end] == _FIGURE and self.low[item.end + 1] in _SCALES:
            item.values, item.end = [], item.end + 2

    def _word_item(self, i: int) -> _Item | None:
        low = self.low[i]
        if low not in _CARDINALS and low not in {"a", "an", "half"}:
            return None
        item = _Item(i, i + 1, [], words=True, article=low in {"a", "an"})
        if fraction := self._word_fraction(i):
            value, item.end, item.quarters = fraction
            item.values, item.fraction = [] if value is None else [value], True
            self._scale_words(item)
        else:
            number = self._cardinal(i, joined=True)
            if number is None:
                if item.article:
                    return None
                item.end = self._skip_words(i)
                return item
            if self.lower_at(i - 1) == "between" and self.low[number.end] != "and":
                number = self._cardinal(i, joined=False) or number
            item.values, item.end = number.values, number.end
            item.mantissa, item.scale = number.mantissa, number.scale
            spoken = self._spoken_decimal(item) if self.low[item.end] == "point" else None
            part = spoken or self._and_fraction(item.end)
            if part:
                item.values = (
                    [] if part[0] is None else [_plus(value, part[0]) for value in item.values]
                )
                item.end = part[1]
                self._scale_words(item)
        n = self.next_word(item.end)
        if n >= 0 and self.low[n] in _NUMBER_WORDS and not self._starts_new_number(item, n):
            item.values, item.quarters, item.end = [], None, self._skip_words(n)
            return item
        self._finish(item)
        return item

    def _scale_words(self, item: _Item) -> None:
        n = self.next_word(item.end)
        if n >= 0 and self.low[n] == "of" and self.low[n + 1] in {"a", "an"}:
            n += 1
        if n >= 0 and self.low[n] in {"a", "an"}:
            n = self.next_word(n + 1)
        if n >= 0 and (factor := _FIGURE_SCALES.get(self.low[n])):
            item.scaled(Decimal(factor))
            item.end = n + 1

    def _spoken_decimal(self, item: _Item) -> tuple[Decimal | None, int]:
        """Read "point two five" or "point twenty-five" after a number."""
        e = item.end + 1
        digits = ""
        while self.kind[e] == _WORD and _SMALL.get(self.low[e], 10) < 10:
            digits += str(_SMALL[self.low[e]]) if len(digits) < _MAX_DIGITS else ""
            e += 1
        if not digits:
            tail = self._below_hundred(e)
            if tail is None:
                return None, e
            digits, e = str(tail[0]), tail[1]
        return Decimal("0." + digits) if len(digits) < _MAX_DIGITS else None, e

    def _starts_new_number(self, item: _Item, n: int) -> bool:
        """Whether the number word at ``n`` is separate from ``item``: "two five-year terms"."""
        low = self.low[n]
        if self.low[n - 1] == "-":
            return low == "second" and self.lower_at(item.end - 1) in _SMALL
        if low in _CARDINALS:
            tail = self._below_hundred(n)
            return tail is not None and self.low[tail[1]] == "-" and self.low[tail[1] + 1] in _UNITS
        # An ordinal after a round number belongs to it ("one hundred first"), and so does "fifth"
        # in "twenty fifth". After a small number it starts something new ("two first refusals").
        return self.low[item.end - 1] in _SMALL and low in _ORDINALS

    def _skip_words(self, i: int) -> int:
        """Return the end of the run of number words at ``i``."""
        while (n := self.next_word(i)) >= 0 and self.low[n] in _NUMBER_WORDS:
            i = n + 1
            # "hundred and five": the tail belongs to the unreadable number.
            if self.low[n] in _HUNDRED or self.low[n] in _SCALES:
                i += self.low[i] == "and" and self.low[i + 1] in _CARDINALS
        return max(i, 1)

    def _below_hundred(self, i: int) -> tuple[int, int] | None:
        low = self.low[i]
        if low in _SMALL:
            return _SMALL[low], i + 1
        if low not in _TENS:
            return None
        # "twenty - five" cannot be a range, so any dash makes one number.
        n = i + 2 if self.low[i + 1] in _DASHES else self.next_word(i + 1)
        unit = _SMALL.get(self.low[n], 0) if n >= 0 else 0
        return (_TENS[low] + unit, n + 1) if 0 < unit < 10 else (_TENS[low], i + 1)

    def _below_thousand(self, i: int, *, joined: bool) -> tuple[int, int] | None:
        head = (1, i + 1) if self.low[i] in {"a", "an"} else self._below_hundred(i)
        if head is None:
            return None
        value, end = head
        n = self.next_word(end)
        if n < 0 or self.low[n] not in _HUNDRED or value == 0:
            return (
                None
                if self.low[i] in {"a", "an"} and (n < 0 or self.low[n] not in _FIGURE_SCALES)
                else head
            )
        value, end = value * 100, n + 1
        n = self.next_word(end)
        if n >= 0 and self.low[n] == "and":
            n = self.next_word(n + 1) if joined else -1
            if n >= 0 and self._word_fraction(n):  # "one hundred and one-half"
                n = -1
        tail = self._below_hundred(n) if n >= 0 else None
        if tail and tail[0]:
            after = self.next_word(tail[1])
            if after < 0 or self.low[after] not in _HUNDRED:
                return value + tail[0], tail[1]
        return value, end

    def _cardinal(self, i: int, *, joined: bool) -> _Item | None:
        """Read the cardinal number in words at ``i``. "and" stays outside it unless ``joined``."""
        part = self._below_thousand(i, joined=joined)
        if part is None:
            return None
        total, last, groups = 0, 10**15, 0
        mantissa, end = part
        while part:
            value, after = part
            n = self.next_word(after)
            scale = _SCALES.get(self.low[n], 1) if n >= 0 else 1
            if scale >= last:
                break  # "one thousand and two thousand" is two numbers
            if scale == 1000 and not groups:  # "one thousand million"
                m = self.next_word(n + 1)
                if m >= 0 and self.low[m] in {"million", "millions"}:
                    scale, n = 10**9, m
            total, last, end, groups = (
                total + value * scale,
                scale,
                after if scale == 1 else n + 1,
                groups + 1,
            )
            if scale == 1:
                break
            n = self.next_word(end)
            if n < 0 and self.low[end] == "," and self.glued(end) and self.kind[end + 1] == _WORD:
                n = end + 1
            if n >= 0 and self.low[n] == "and":
                n = self.next_word(n + 1) if joined else -1
            part = (
                self._below_thousand(n, joined=joined)
                if n >= 0 and not self._word_fraction(n)
                else None
            )
            if part and self.low[n] in {"a", "an"}:
                part = None
        n = self.next_word(end)
        if n >= 0 and self.low[n] == "dozen":
            total, last, end, groups = total * 12, 1, n + 1, 2
        found = _Item(i, end, [Decimal(total)], words=True)
        if groups == 1 and last > 1:
            found.mantissa, found.scale = Decimal(mantissa), Decimal(last)
        return found

    # -- what surrounds a number -------------------------------------------------------------------

    def _finish(self, item: _Item) -> None:
        """Drop readings of a number glued to something larger, then work out its sign."""
        if not (self._clean_left(item) and self._clean_right(item.end)):
            item.values, item.dotted, item.quarters = [], [], None
            return
        start = item.start
        minus = self.low[start - 1] == "-" and self.glued(start)
        if minus and self.low[start - 2] not in _SYMBOLS:
            negative = self._is_sign(start - 1)
            before = start - 1
        else:
            currency = self.currency_before(start - 1 if minus else start)
            before = currency[1] if currency else start
            sign = (
                self.lower_at(before - 1) == "-"
                and self.glued(before)
                and self._is_sign(before - 1)
            )
            negative = sign or (minus and currency is not None)
        word = self.lower_at(before - 1)
        if negative or word == "negative":
            item.signs = (-1,)
        elif word == "minus":
            item.signs = (1, -1)
        elif word == "(" and not item.words:
            item.signs = self._bracket_signs(before - 1, item)

    def _is_sign(self, i: int) -> bool:
        """Whether the dash at ``i`` is a minus sign and not a hyphen or a range."""
        before = self.lower_at(i - 1)
        if self.glued(i):
            return before in {"(", "["} or before in _SYMBOLS
        return self.kind[i - 1] != _FIGURE and before not in _UNITS and before != "%"

    def _bracket_signs(self, bracket: int, item: _Item) -> tuple[int, ...]:
        currency = self.currency_after(item.end)
        ends = {item.end, currency[1] if currency else item.end}
        if self.low[item.end] == "%":
            ends.add(item.end + 1)
        close = next((end for end in ends if self.low[end] == ")"), -1)
        if close < 0:
            return (1,)
        before = self.lower_at(bracket - 1)
        if (
            before in _NUMBER_WORDS
            or before in _UNITS
            or before in _CURRENCY_NOUNS
            or before in _CENTS
        ):
            return (1,)
        if (
            before in {"percent", "cent", "half", "halves", "point", "points", "%"}
            or self.kind[bracket - 1] == _FIGURE
        ):
            return (1,)
        accounting = self.low[close + 1] == "%" or self.currency_before(bracket) is not None
        return (-1,) if accounting else (1, -1)

    def _clean_left(self, item: _Item) -> bool:
        i = item.start
        p, before = i - 1, self.lower_at(i - 1)
        if before == "point" and (self.kind[p - 1] == _FIGURE or self.low[p - 1] in _NUMBER_WORDS):
            return False
        if self._loose_joint(p):
            return False
        if not self.glued(i):
            return True
        if self.kind[p] in (_FIGURE, _FRACTION):
            return False
        if self.kind[p] == _WORD:
            return self.currency_before(i) is not None
        if before == ".":
            return self.low[p - 1] == "rs"
        if before == "," and self.kind[p - 1] == _FIGURE:
            return False
        if self._joins(p):
            return False
        if not self.glued(p) or before in _SEPARATORS:
            return True
        if before == "-" and self.kind[p - 1] == _FIGURE:
            return self._range_right == i
        if before == "-" and self.kind[p - 1] == _WORD:
            # "$5m-7m" is a range, "COVID-19" and "mid-2024" are names.
            return self.glued(p - 1) and self.kind[p - 2] == _FIGURE
        return self.kind[p - 1] not in (_FIGURE, _WORD, _FRACTION) or before in {
            ",",
            "+",
            "=",
            ":",
            "#",
        }

    def _clean_right(self, end: int) -> bool:
        kind, low = self.kind[end], self.low[end]
        if low in {",", "."} and self.kind[end + 1] == _FIGURE and self.glued(end + 1):
            return False
        if self._loose_joint(end):
            return False
        if not self.glued(end) or kind == _END:
            return True
        if kind == _WORD:
            known = low in _UNITS or low in {"percent", "per", "pct", "bps", "bp", "h", "cents"}
            return known or self.currency_after(end) is not None
        if kind != _SYMBOL or self._joins(end):
            return False
        after = end + 1
        if low in _SEPARATORS or not self.glued(after):
            return True
        if self.kind[after] == _FIGURE:
            return low == "-" and self._range_right == after
        if self.kind[after] == _WORD:
            if low == "-":
                return len(self.raw[after]) > 2 or self.low[after] in _MONEY_SCALES
            return low in {",", "/", ":"}
        return True

    def _loose_joint(self, i: int) -> bool:
        """Whether a loose "/" or "." at ``i`` splits a damaged figure, as in "1 / 2"."""
        if (
            self.low[i] not in {"/", ".", ","}
            or self.kind[i - 1] != _FIGURE
            or self.kind[i + 1] != _FIGURE
        ):
            return False
        return self.gap[i] > 0 or self.low[i] == "/"

    def _joins(self, i: int) -> bool:
        """Whether the symbol at ``i`` always makes one token of what it touches."""
        symbol = self.low[i]
        return (
            symbol in {"_", "^"}
            or symbol.isalnum()
            or unicodedata.category(symbol[:1] or " ")[0] == "M"
        )

    # -- numbers that belong together --------------------------------------------------------------

    def restated(self, end: int, *, words: bool, index: int) -> tuple[_Item, int] | None:
        """Return the item in "(30)" or "($30)" at ``end`` if it can restate the number before it.

        One of the two must be in words and the other in figures.
        """
        if self.low[end] not in {"(", "["} or index >= len(self.items):
            return None
        item = self.items[index]
        if item.words == words or not item.values:
            return None
        currency = self.currency_before(item.start) if item.start > end + 1 else None
        if item.start != end + 1 and (currency is None or currency[1] != end + 1):
            return None
        close = item.end
        if self.low[close] == "%":
            close += 1
        elif after := self.currency_after(close):
            close = after[1]
        return (item, close + 1) if self.low[close] in {")", "]"} else None

    def _group(self) -> list[_Group]:
        groups: list[_Group] = []
        index = 0
        while index < len(self.items):
            item = self.items[index]
            index += 1
            currency = self.currency_before(item.start)
            group = _Group([item], currency[1] if currency else item.start, item.end)
            groups.append(group)
            if not item.values:
                continue
            if pair := self.restated(item.end, words=item.words, index=index):
                second, group.end = pair
                group.items.append(second)
                index += 1
                n = self.next_word(group.end)
                scale = _FIGURE_SCALES.get(self.low[n]) if n >= 0 else None
                if scale and item.scale == second.scale == _ONE:
                    for member in group.items:
                        member.scaled(Decimal(scale))
                    group.end = n + 1
            elif self.low[item.end] == ")" and self.lower_at(group.start - 1) == "(":
                group.end += 1
        for left, right in zip(reversed(groups[:-1]), reversed(groups[1:]), strict=True):
            self._share_scale(left, right)
        return groups

    def _share_scale(self, left: _Group, right: _Group) -> None:
        """Read "5 to 7 million" as five million to seven million."""
        mantissa, scale = right.items[0].mantissa, right.items[0].scale
        if mantissa is None or scale == _ONE or not self.linked(left, right):
            return
        if scale == 10**9 and self.low[right.items[0].end - 1] in {"million", "millions"}:
            # "one thousand to two thousand million"
            for item in left.items:
                if item.scale == 1000:
                    item.scaled(Decimal(10**6))
        if all(
            item.scale == _ONE and item.values and item.values[0] < mantissa for item in left.items
        ):
            for item in left.items:
                item.scaled(scale)

    def _lists(self) -> set[int]:
        """Find the groups that share the unit of the next one in a list: "5, 7 and 10 days"."""
        listed: set[int] = set()
        first = 0
        while first < len(self.groups) - 1:
            last = first
            while self._listed_pair(last) == [","]:
                last += 1
            joiner = self._listed_pair(last)
            # Two numbers with ", and" between them are more likely to be separate statements.
            if joiner and joiner[-1] != "," and (len(joiner) == 1 or last > first):
                start = self.groups[first].start
                of_number = first > 0 and self.groups[first - 1].end == start - 1
                if start == 0 or (self.low[start - 1] in _LIST_CUES and not of_number):
                    listed.update(range(first, last + 1))
            first = last + 1
        return listed

    def _listed_pair(self, index: int) -> list[str]:
        """Return what joins group ``index`` to the next if both can be members of one list."""
        if index + 1 >= len(self.groups):
            return []
        left, right = self.groups[index], self.groups[index + 1]
        joiner = self.low[left.end : min(right.start, left.end + 3)]
        if joiner not in ([","], ["and"], ["or"], [",", "and"], [",", "or"]):
            return []
        if len(left.items) != len(right.items):
            return []
        for group in (left, right):
            if group.start != group.items[0].start or any(
                not item.values or item.fraction or item.signs != (1,) for item in group.items
            ):
                return []
        for one, two in zip(left.items, right.items, strict=True):
            # In "five and seven hundred" the five may be hundreds too.
            scales = [self.low[item.end - 1] in _FIGURE_SCALES for item in (one, two)]
            if one.words != two.words or one.scale != two.scale or scales[0] != scales[1]:
                return []
            if one.values[0] >= two.values[0]:
                return []
        return joiner

    def linked(self, left: _Group, right: _Group) -> bool:
        """Whether only a range or an alternative separates two numbers, which then share a unit."""
        between = self.low[left.end : min(right.start, left.end + 5)]
        if right.start - left.end > 4:
            return False
        if between == ["and"]:
            return self.lower_at(left.start - 1) == "between"
        return between in (
            ["-"],
            ["\u2014"],
            ["to"],
            ["or"],
            ["through"],
            ["nor", "more", "than"],
            ["or", "more", "than"],
            ["and", "not", "more", "than"],
            ["but", "not", "more", "than"],
        )

    def is_rate(self, i: int) -> bool:
        """Whether "a year" at ``i`` ends a rate such as "$5 a year" or "twice a year"."""
        before = self.lower_at(i - 1)
        return (
            self.kind[i - 1] in (_FIGURE, _FRACTION)
            or before in _NUMBER_WORDS
            or before in _UNITS
            or before in _SYMBOLS
            or before in _CURRENCY_NOUNS
            or before in _FIGURE_SCALES
            or before
            in {
                "%",
                ")",
                "percent",
                "cent",
                "cents",
                "points",
                "bps",
                "once",
                "twice",
                "times",
                "time",
            }
            or self._code(i - 1) is not None
        )


# --------------------------------------------------------------------------------------------------
# Readings
# --------------------------------------------------------------------------------------------------


def readings_number(text: str) -> frozenset[Decimal]:
    """Every number stated in ``text``."""
    found: set[Decimal] = set()
    for item in _Text(text).items:
        found.update(item.signed())
        if item.quarters is not None and not item.article:
            found.add(item.quarters)
    return frozenset(found)


def _with_units[T](
    doc: _Text, unit_at: Callable[[_Group], tuple[T, int] | None]
) -> list[tuple[list[_Item], T, int] | None]:
    """Return the items, unit and end of each group with a unit, its own or a shared one."""
    out: list[tuple[list[_Item], T, int] | None] = [None] * len(doc.groups)
    for index in range(len(doc.groups) - 1, -1, -1):
        group = doc.groups[index]
        own = unit_at(group)
        if own is not None:
            unit, end = own
            items = list(group.items)
            follower = doc.groups[index + 1] if index + 1 < len(doc.groups) else None
            # "thirty days (30)"
            if (
                follower
                and len(items) == 1
                and doc.low[end] in {"(", "["}
                and follower.start == end + 1
            ):
                second = follower.items[0]
                bare = second.start == follower.start and doc.low[second.end] in {")", "]"}
                if bare and second.words != items[0].words:
                    items.append(second)
                    end = second.end + 1
            out[index] = items, unit, end
        elif (
            index + 1 < len(doc.groups)
            and (following := out[index + 1]) is not None
            and (index in doc.listed or doc.linked(group, doc.groups[index + 1]))
        ):
            out[index] = group.items, following[1], group.end
    return out


def readings_percent(text: str) -> frozenset[PercentValue]:
    """Every percentage stated in ``text``. Basis points count as hundredths of a percent."""
    doc = _Text(text)

    def unit_at(group: _Group) -> tuple[Decimal, int] | None:
        for end in dict.fromkeys((group.end, group.items[0].end, group.items[-1].end)):
            e = end
            if group.items[0].fraction:
                e += doc.low[e] == "of" and doc.low[e + 1] in {"a", "an"}
                e += doc.low[e] in {"a", "an"}
            if doc.low[e] == "-" and doc.glued(e):
                e += 1
            low, after = doc.low[e], doc.low[e + 1]
            if low in {"%", "percent", "pct"}:
                return _ONE, e + 1
            if (low == "per" and after in {"cent", "centum"}) or (
                low == "percentage" and after in {"point", "points"}
            ):
                return _ONE, e + 2
            if low == "\u2030":
                return Decimal("0.1"), e + 1
            if low in {"bps", "bp"}:
                return _HUNDREDTH, e + 1
            if low == "basis" and after in {"point", "points"}:
                return _HUNDREDTH, e + 2
        return None

    found: set[PercentValue] = set()
    for index, entry in enumerate(_with_units(doc, unit_at)):
        if entry is None:
            continue
        items, unit, _ = entry
        values = [_times(value, unit) for item in items for value in item.signed(dotted=False)]
        group = doc.groups[index]
        previous = doc.groups[index - 1] if index else None
        # "one-half of one percent" is 0.5%, and does not state 1%.
        if previous and previous.end == group.start - 1 and doc.low[previous.end] == "of":
            parts = [value for item in previous.items for value in item.values]
            if not parts or previous.items[0].fraction or max(parts) < 1:
                values = [_times(value, part) for value in values for part in parts]
        found.update(map(PercentValue, values))
    return frozenset(found)


def _money_unit(doc: _Text, index: int, taken: set[int]) -> tuple[_Codes, int] | None:
    """Return the currency of group ``index`` and where the amount ends."""
    group = doc.groups[index]
    before = doc.currency_before(group.items[0].start)
    if before is None and doc.low[group.items[0].start - 1] in {"(", "-"}:
        before = doc.currency_before(group.items[0].start - 1)
    if before and not before[0]:
        return None
    if before and before[1] in taken:
        before = None
    end = group.end
    skip = doc._and_fraction(end)
    after = doc.currency_after(end)
    if after is None and skip and skip[0] == 0:
        after = doc.currency_after(skip[1])
    if after is None and len(group.items) == 2:
        after = doc.currency_after(group.items[0].end)
    if after and not before and doc.kind[after[1]] == _FIGURE and doc.gap[end]:
        # "5 USD 7": the code belongs to the 7, unless the 7 has one of its own after it.
        following = doc.groups[index + 1] if index + 1 < len(doc.groups) else None
        if following and not doc.currency_after(following.end):
            after = None
    if before is None:
        if after:
            taken.add(after[1] - 1)
        return after
    codes, stop = before[0], end
    if len(codes) > 1:
        adjective = _DOLLAR_ADJECTIVES.get(doc.low[end]) if doc.low[before[1]] == "$" else None
        if adjective and doc.kind[end + 1] != _FIGURE and doc.low[end + 1] != "$":
            codes, stop = (adjective,), end + 1
        elif after and doc.kind[after[1]] != _FIGURE:
            ours = {code for code in after[0] if code is not None}
            if ours & (
                _DOLLAR_CODES if doc.low[before[1]] == "$" else {code for code in codes if code}
            ):
                codes, stop = after
    elif after and set(after[0]) & set(codes):
        stop = after[1]
    return codes, stop


def readings_money(text: str) -> frozenset[MoneyValue]:
    """Every amount of money stated in ``text``."""
    doc = _Text(text)
    taken: set[int] = set()
    own = [_money_unit(doc, index, taken) for index in range(len(doc.groups))]
    lookup = {id(group): unit for group, unit in zip(doc.groups, own, strict=True)}
    # "$5-7": the currency carries forward unless the second number has some other unit.
    for index in range(1, len(doc.groups)):
        left, right = doc.groups[index - 1], doc.groups[index]
        carried = lookup[id(left)]
        if (
            lookup[id(right)] is None
            and carried
            and carried[1] == left.end
            and doc.linked(left, right)
        ):
            low = doc.low[right.end]
            named = (
                low in _UNITS
                or doc.low[right.end : right.end + 2] == ["per", "cent"]
                or low in {"%", "percent", "basis", "bps", "pct"}
                or low in _NEUTRAL
            )
            if doc.low[left.end] == "to":  # "rises by $500 to 7 people"
                named = named or (
                    doc.kind[right.end] == _WORD and low not in {"per", "each", "and", "in", "for"}
                )
            if not named and low not in _BUSINESS and "or" not in doc.low[left.end : right.start]:
                lookup[id(right)] = carried[0], right.end
    entries = _with_units(doc, lambda group: lookup[id(group)])
    found: set[MoneyValue] = set()
    used_cents: set[int] = set()
    for index, entry in enumerate(entries):
        cents = _cents_at(doc, index)
        if cents and index not in used_cents:
            for item in doc.groups[index].items:
                values = [_times(value, _HUNDREDTH) for value in item.signed()]
                found.update(MoneyValue(value, code) for value in values for code in cents)
        if entry is None:
            continue
        items, codes, end = entry
        extra = [Decimal(0)]
        part = doc._and_fraction(end)
        joiner = end + (doc.low[end] in {"and", ","})
        following = doc.groups[index + 1] if index + 1 < len(doc.groups) else None
        if part and doc.low[part[1]] not in {"of", "%", "percent", "per"}:
            extra = [] if part[0] is None else [part[0]]
        elif following and following.start == joiner and _cents_at(doc, index + 1):
            used_cents.add(index + 1)
            extra = [_times(value, _HUNDREDTH) for item in following.items for value in item.values]
        for item in items:
            for value in item.signed():
                for more in extra:
                    total = _plus(value, more if value >= 0 else more.copy_negate())
                    found.update(MoneyValue(total, code) for code in codes)
    return frozenset(found)


def _cents_at(doc: _Text, index: int) -> _Codes | None:
    low = doc.low[doc.groups[index].end]
    if low not in _CENTS:
        return None
    return ("GBP",) if low in {"pence", "penny"} else (None, "USD")


def _unit_phrase(doc: _Text, i: int) -> tuple[tuple[str, bool], int] | None:
    """Read the unit of time at ``i``, after words such as "business" or "consecutive"."""
    business = False
    for _ in range(4):
        if doc.low[i] == "-" and doc.kind[i + 1] == _WORD:
            i += 1
        low = doc.low[i]
        if low in _UNITS:
            ending = doc.low[i + 1] == "-" and doc.low[i + 2] in {"end", "ends"}
            return None if ending else ((_UNITS[low], business), i + 1)
        if low in _BUSINESS:
            business = True
        elif low not in _NEUTRAL:
            return None
        i += 1
    return None


@dataclass(slots=True)
class _Span:
    start: int
    end: int
    counts: list[Decimal]
    unit: str
    business: bool
    listed: bool = False  # the unit comes from a later member of a list


def _duration_spans(doc: _Text) -> Iterable[_Span]:
    def unit_at(group: _Group) -> tuple[tuple[str, bool], int] | None:
        last = group.items[-1]
        for end in dict.fromkeys((group.end, last.end)):
            e = end
            if group.items[0].fraction:
                e += doc.low[e] == "of" and doc.low[e + 1] in {"a", "an", "the"}
                e += doc.low[e] in {"a", "an", "the"}
            if doc.low[e] == "h" and doc.glued(e) and not last.words:
                return ("hour", False), e + 1
            unit = _unit_phrase(doc, e)
            if unit is None:
                continue
            # "thirty second" is an ordinal.
            if doc.low[unit[1] - 1] == "second" and doc.low[last.end - 1] in _TENS:
                return None
            return unit
        return None

    covered: set[int] = set()
    for index, entry in enumerate(_with_units(doc, unit_at)):
        group = doc.groups[index]
        first = group.items[0]
        if first.quarters is not None and not (first.article and doc.is_rate(first.start)):
            follows = doc.low[first.end] in {"of", "a", "an"} or (
                entry and entry[1][0] != "quarter"
            )
            if not follows:
                yield _Span(group.start, first.end, [first.quarters], "quarter", False)
        if entry and first.start == group.start:
            items, (unit, business), end = entry
            counts = [
                value
                for item in items
                if item.signs != (-1,)
                for value in item.values + item.dotted
            ]
            listed = index in doc.listed and not doc.linked(group, doc.groups[index + 1])
            yield _Span(group.start, end, counts, unit, business, listed)
            # In "half a year" the article does not mean one.
            covered.update(range(first.end, end))
    for i in range(doc.size):
        if doc.low[i] not in {"a", "an"} or i in covered or doc.is_rate(i):
            continue
        phrase = _unit_phrase(doc, i + 1)
        # "a second" is nearly always an ordinal, and "a quarter" is among the numbers above.
        if phrase and doc.low[phrase[1] - 1] not in {"second", "quarter"}:
            yield _Span(i, phrase[1], [_ONE], *phrase[0])


def readings_duration(text: str) -> frozenset[DurationValue]:
    """Every duration stated in ``text``, in the unit it is stated in."""
    doc = _Text(text)
    spans = sorted(_duration_spans(doc), key=lambda span: (span.start, span.end))
    for span in spans:  # "a year and a half"
        part = doc._and_fraction(span.end)
        if (
            part
            and _unit_phrase(doc, part[1]) is None
            and doc.low[part[1]] not in {"of", "%", "percent"}
        ):
            span.counts = (
                [] if part[0] is None else [_plus(count, part[0]) for count in span.counts]
            )
    found: set[DurationValue] = set()
    waiting: list[DurationValue] = []
    compound = False
    for index, span in enumerate(spans):
        following = spans[index + 1] if index + 1 < len(spans) else None
        joins = (
            following is not None
            and doc.low[span.end : following.start][:3] in ([], ["and"], [","], [",", "and"])
            and following.start >= span.end
            and _UNIT_RANK[span.unit] > _UNIT_RANK[following.unit]
            and doc.lower_at(span.start - 1) != "between"
        )
        if joins or compound:
            # "1 and 2 years and 6 months" states neither one year nor two.
            waiting = []
        else:
            waiting += [DurationValue(count, span.unit, span.business) for count in span.counts]
            if not span.listed:
                found.update(waiting)
                waiting = []
        compound = joins
    return frozenset(found)


# --------------------------------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------------------------------

_DOTTED_DATE: Final = re.compile(
    r"([0-9]{1,2})\.([0-9]{1,2})\.([0-9]{4})|([0-9]{4})\.([0-9]{2})\.([0-9]{2})"
)


def _full_year(digits: str) -> int:
    year = int(digits)
    return year if len(digits) == 4 else year + (2000 if year <= 68 else 1900)


class _Dates:
    def __init__(self, text: str) -> None:
        self.doc = _Text(text)
        self.found: set[DateValue] = set()
        i = 0
        while i < self.doc.size:
            i = max(
                i + 1,
                self._figures(i)
                or self._day_first(i)
                or self._month_first(i)
                or self._year_only(i),
            )

    def _add(self, year: int | None, month: int | None, day: int | None) -> None:
        try:
            self.found.add(DateValue(year, month, day))
        except ValueError:
            return  # an impossible date is no reading

    def _figures(self, i: int) -> int:
        """All-figure dates: the end of the date at ``i``, or 0."""
        doc = self.doc
        if doc.kind[i] != _FIGURE:
            return 0
        if doc.glued(i) and doc.low[i - 1] not in {"(", "[", '"', "'", "\u201c", "\u2014", ":"}:
            return 0
        if match := _DOTTED_DATE.fullmatch(doc.low[i]):
            if doc.glued(i + 1) and doc.kind[i + 1] == _WORD:
                return i + 1
            parts, end = [part for part in match.groups() if part], i + 1
        else:
            separator, end = doc.low[i + 1], i + 1
            if separator not in {"-", "/"}:
                return 0
            parts = [doc.low[i]]
            while (
                doc.low[end] == separator
                and doc.glued(end)
                and doc.kind[end + 1] == _FIGURE
                and doc.glued(end + 1)
            ):
                parts.append(doc.low[end + 1]) if len(parts) < 4 else None
                end += 2
            if len(parts) == 1:
                return 0
        if (doc.glued(end) and doc.kind[end] == _WORD and doc.low[end] != "t") or not all(
            map(str.isdigit, parts)
        ):
            return end
        lengths = [len(part) for part in parts]
        if len(parts) == 2:
            if lengths[0] <= 2 and lengths[1] == 4 and separator == "/":
                self._add(int(parts[1]), int(parts[0]), None)
            elif lengths == [4, 2] and separator == "-":
                self._add(int(parts[0]), int(parts[1]), None)
            else:
                return 0
        elif len(parts) == 3 and max(lengths[:2]) <= 2 and lengths[2] in (2, 4):
            first, second, year = int(parts[0]), int(parts[1]), _full_year(parts[2])
            self._add(year, second, first)
            self._add(year, first, second)
        elif len(parts) == 3 and lengths[0] == 4 and max(lengths[1:]) <= 2:
            self._add(int(parts[0]), int(parts[1]), int(parts[2]))
        return end

    def _day(self, i: int) -> tuple[int, int] | None:
        """Read a day of the month at ``i``: 1, 1st, first, twenty-first."""
        doc = self.doc
        if doc.kind[i] == _FIGURE:
            if len(doc.low[i]) > 2 or not doc.low[i].isdigit() or not 1 <= int(doc.low[i]) <= 31:
                return None
            suffixed = doc.glued(i + 1) and doc.low[i + 1] in {"st", "nd", "rd", "th"}
            return int(doc.low[i]), i + 2 if suffixed else i + 1
        if doc.low[i] in _ORDINALS:
            return _ORDINALS[doc.low[i]], i + 1
        if doc.low[i] in {"twenty", "thirty"} and (n := doc.next_word(i + 1)) >= 0:
            day = _TENS[doc.low[i]] + _ORDINALS.get(doc.low[n], 99)
            return (day, n + 1) if day <= 31 else None
        return None

    def _month(self, i: int) -> tuple[int, int] | None:
        doc = self.doc
        month = _MONTHS.get(doc.low[i])
        # "may" and "march" are also verbs, and "mar" is one too.
        if month is None or (doc.low[i] in {"may", "march", "mar"} and doc.raw[i].islower()):
            return None
        short = doc.low[i + 1] == "." and doc.glued(i + 1) and len(doc.low[i]) <= 4
        return month, i + 2 if short else i + 1

    def _year(self, i: int) -> tuple[int, int] | None:
        """Read the year at ``i``, after "," or "of" or "in the year"."""
        doc = self.doc
        i += doc.low[i] == ","
        i += doc.low[i] in {"of", "in"}
        if doc.low[i : i + 2] == ["the", "year"]:
            i += 2
        if doc.kind[i] == _FIGURE:
            year = doc.low[i]
            if len(year) != 4 or not year.isdigit() or not 1800 <= int(year) <= 2199:
                return None
            joined = doc.glued(i + 1) and (
                doc.kind[i + 1] != _SYMBOL or doc.low[i + 1] in {"/", "_"}
            )
            return None if joined else (int(year), i + 1)
        if (
            doc.low[i] == "'"
            and doc.kind[i + 1] == _FIGURE
            and re.fullmatch(r"[0-9]{2}", doc.low[i + 1])
        ):
            return _full_year(doc.low[i + 1]), i + 2
        if doc.low[i] in {"nineteen", "twenty"} and (n := doc.next_word(i + 1)) >= 0:
            tail = doc._below_hundred(n)
            if tail and tail[0] >= 10:
                return _SMALL.get(doc.low[i], 20) * 100 + tail[0], tail[1]
        number = doc._cardinal(i, joined=True) if doc.kind[i] == _WORD else None
        if number and 1800 <= number.values[0] <= 2199:
            return int(number.values[0]), number.end
        return None

    def _has_unit(self, i: int) -> bool:
        """Whether a number ending at ``i`` counts something, so that it is no day or short year."""
        low = self.doc.low[i]
        return (
            low in {"%", "percent", "per", "basis", "bps"}
            or low in _FIGURE_SCALES
            or low in _BUSINESS
            or low in _NEUTRAL
            or (low in _UNITS and low != "day")
            or self.doc.currency_after(i) is not None
        )

    def _free(self, i: int) -> bool:
        """Whether the day at ``i`` is not the tail of something longer."""
        doc = self.doc
        if doc.kind[i] == _WORD:
            return doc.lower_at(i - 1) not in _CARDINALS and not (
                doc.lower_at(i - 1) == "-" and doc.lower_at(i - 2) in _CARDINALS
            )
        if not doc.glued(i):
            return doc.low[i - 1] not in _SYMBOLS
        return doc.low[i - 1] in {"(", "[", '"', "'", "\u201c", "\u2014", "-", ":"}

    def _day_list(self, i: int, head: tuple[int, int]) -> tuple[list[int], int] | None:
        """Read the days of a list such as "1, 2 and 3 March" from ``head`` at ``i``."""
        doc = self.doc
        if i and (doc.low[i - 1] not in _DAY_LIST_CUES or doc.lower_at(i - 2) == "than"):
            return None
        days, end = [head[0]], head[1]
        while True:
            comma = doc.low[end] == ","
            final = doc.low[end + comma] in {"and", "or"}
            if not (comma or final) or (comma and final and len(days) < 2):
                return None
            start = end + comma + final
            start += doc.low[start] == "the"
            day = self._day(start)
            if day is None or day[0] <= days[-1] or doc.kind[start] != doc.kind[i]:
                return None
            days.append(day[0])
            end = day[1]
            if final:
                return days, end

    def _day_first(self, i: int) -> int:
        """Read "1 March 2024", "the 1st day of March, 2024", "1-5 March 2024" or "1 or 2 March"."""
        doc = self.doc
        head = self._day(i)
        if head is None or not self._free(i):
            return 0
        days, end = [head[0]], head[1]
        if doc.low[end] == "(" and (again := self._day(end + 1)) and doc.low[again[1]] == ")":
            days.append(again[0])
            end = again[1] + 1
        elif listed := self._day_list(i, head):
            days, end = listed
        elif doc.low[end] in {"-", "\u2014", "to"} or (
            doc.low[end] == "and"
            and doc.lower_at(i - 1) in {"between", "the"}
            and doc.lower_at(i - 2) != "than"
        ):
            start = end + 1 + (doc.low[end + 1] == "the")
            if (last := self._day(start)) and last[0] > head[0]:
                days.append(last[0])
                end = last[1]
        end += doc.low[end] == "day"
        end += doc.low[end] == "of"
        separator = doc.low[end] if doc.low[end] in {"-", "/"} and doc.glued(end) else ""
        month = self._month(end + bool(separator))
        if month is None:
            return 0
        end = month[1]
        if not separator and self._month_day(end):
            return 0  # "Section 5 March 10, 2024"
        year = None
        if separator and doc.low[end] == separator and doc.kind[end + 1] == _FIGURE:
            if not re.fullmatch(r"[0-9]{2}|[0-9]{4}", doc.low[end + 1]):
                return end + 2
            year, end = _full_year(doc.low[end + 1]), end + 2
        elif found := self._year(end):
            year, end = found
        elif (
            doc.kind[end] == _FIGURE
            and re.fullmatch(r"[0-9]{2}", doc.low[end])
            and not self._has_unit(end + 1)
        ):
            # "1 March 24" may or may not end in a year.
            for day in days:
                self._add(_full_year(doc.low[end]), month[0], day)
            end += 1
        for day in days:
            self._add(year, month[0], day)
        return end

    def _month_day(self, i: int) -> bool:
        """Whether a day and then a year follow a month that ends at ``i``."""
        day = self._day(i)
        return day is not None and self.doc.kind[i] == _FIGURE and self._year(day[1]) is not None

    def _month_first(self, i: int) -> int:
        """Read "March 1st, 2024", "March 2024" or "March"."""
        doc = self.doc
        found = self._month(i)
        if found is None:
            return 0
        month, end = found
        before = doc.lower_at(i - 1)
        # A day comes first but could not be read: "32 March 2024", "the last day of March 2024".
        if (
            (doc.kind[i - 1] == _FIGURE and not self._month_day(end))
            or before in _ORDINALS
            or (before == "of" and doc.lower_at(i - 2) in {"day", "days"})
        ):
            return end
        if tight := re.fullmatch(r"([0-9]{1,2}),([0-9]{4})", doc.low[end]):  # "March 1,2024"
            self._add(int(tight[2]), month, int(tight[1]))
            return end + 1
        if year := self._year(end):
            self._add(year[0], month, None)
            return year[1]
        start = end + (doc.low[end] == "the")
        hyphen = doc.low[start] == "-" and doc.glued(start) and doc.glued(start + 1)
        start += hyphen
        head = self._day(start)
        if (
            hyphen
            and doc.kind[start] == _FIGURE
            and re.fullmatch(r"[0-9]{2}|[0-9]{4}", doc.low[start])
        ):
            self._add(_full_year(doc.low[start]), month, None)  # "Mar-24", which may be a day too
            if head is None:
                return start + 1
        if head is None or self._has_unit(head[1]) or not self._day_ends(head[1]):
            if doc.low[i] != "may" and (head is None or self._has_unit(head[1])):
                self._add(None, month, None)
            return end
        days, end = [head[0]], head[1]
        last = self._day(end + 1) if doc.low[end] in {"-", "\u2014", "to"} else None
        if (
            last
            and last[0] > head[0]
            and self._day_ends(last[1])
            and not self._has_unit(last[1])
            and self._month(last[1]) is None
        ):
            days.append(last[0])
            end = last[1]
        year = self._year(end)
        for day in days:
            self._add(year[0] if year else None, month, day)
        return year[1] if year else end

    def _day_ends(self, i: int) -> bool:
        doc = self.doc
        if not doc.glued(i) or doc.kind[i] == _END:
            return True
        if doc.kind[i] != _SYMBOL:
            return False
        return (
            doc.low[i] in {"-", "\u2014", ")", '"', ";"}
            or doc.kind[i + 1] != _FIGURE
            or doc.low[i] == ","
        )

    def _year_only(self, i: int) -> int:
        """Read a bare year, only after a word such as "in" or when it is the whole text."""
        doc = self.doc
        cued = doc.lower_at(i - 1) in _YEAR_CUES or doc.size == 1
        if doc.kind[i] != _FIGURE or not cued or doc.glued(i):
            return 0
        year = self._year(i)
        if year is None or self._has_unit(year[1]):
            return 0
        self._add(year[0], None, None)
        return year[1]


def readings_date(text: str) -> frozenset[DateValue]:
    """Every date stated in ``text``, each as complete as the text makes it."""
    return frozenset(_Dates(text).found)


# --------------------------------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------------------------------


def stated(value: Value, text: str) -> bool:
    """Whether ``value`` is one of the readings of ``text``.

    Raises :class:`TypeError` for an unsupported value and :class:`ValueError` for a non-finite
    Decimal. It never raises because of ``text``.
    """
    match value:
        case MoneyValue():
            return value in readings_money(text)
        case PercentValue():
            return value in readings_percent(text)
        case DateValue():
            return value in readings_date(text)
        case DurationValue():
            return value in readings_duration(text)
        case NumberValue():
            return value.amount in readings_number(text)
        case _:
            _check_decimal(value, "value")
            return value in readings_number(text)
