"""Money, percentages, ratios and measures in every language, read with the shared number reader.

:func:`read_quantities` returns everything it finds in one pass, in order, without overlaps. Each result says what was
written, its exact value and unit and, for money, how the currency was decided.

A value written twice, "One Million Dollars ($1,000,000)", is one result that covers both. If the two disagree, both are
returned, because which one prevails is a legal question.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from functools import lru_cache

import regex as re

from lexnlp.extract.common.numbers import currencies, units
from lexnlp.extract.common.numbers.reader import Number, NumberReader, find_decimal_separator

MONEY, PERCENT, RATIO = "money", "percent", "ratio"
MEASURES = units.KINDS

#: How the currency of an amount was decided, from certain to assumed
STATED = "stated"  # "USD 5", "€5", "5 Canadian dollars"
DEFINED = "defined"  # "$5", where the document says what "$" means
REGION = "region"  # "$5" in a Mexican document
ASSUMED = "assumed"  # "$5" without any of that


@dataclass(frozen=True, slots=True)
class Quantity:
    kind: str
    start: int
    end: int
    value: Decimal
    #: ISO 4217 code, "percent" or a unit such as "square_foot"
    unit: str | None
    #: The right side of a ratio
    right: Decimal | None = None
    #: How the currency was decided: STATED, DEFINED, REGION or ASSUMED
    basis: str = STATED
    #: The unit as written: "%", "basis points"
    sign: str = ""
    #: The number itself
    number: Number | None = None

    @property
    def coords(self) -> tuple[int, int]:
        return self.start, self.end


@dataclass(frozen=True)
class _Phrases:
    """Words around numbers, per language. Patterns are matched right behind a number, unless they end with "$"."""

    percent: dict[str, Decimal]
    #: "5 to 10 percent"
    range_words: str
    #: "between 5 and 10 percent"
    between: str
    between_and: str
    #: "3.50 to 1.00"
    ratio_words: str
    ratio_context: str
    #: "1.5 times the"
    times: str
    #: "one-half of" one percent
    of: str
    #: "five million" of "dollars"
    before_currency: str
    #: "Section" 5
    references: str
    #: Prefixes that only this language uses: "Fr. 500"
    prefixes: dict[str, str]
    default_currency: str
    #: "five dollars" and "fifty cents"
    minor_joiner: str
    #: A number behind these is money without a currency
    price: str


_PERCENT, _PER_MILLE, _BASIS_POINT = Decimal(1), Decimal("0.1"), Decimal("0.01")
_SIGNS = {"%": _PERCENT, "％": _PERCENT, "‰": _PER_MILLE, "bps": _BASIS_POINT, "bp": _BASIS_POINT}

_PHRASES = {
    "en": _Phrases(
        percent={
            **_SIGNS,
            **dict.fromkeys(["percent", "percents", "per cent", "per centum", "per cents", "pct", "pct."], _PERCENT),
            **dict.fromkeys(["percentage point", "percentage points", "percent points"], _PERCENT),
            **dict.fromkeys(["per mille", "per mil"], _PER_MILLE),
            **dict.fromkeys(["basis point", "basis points"], _BASIS_POINT),
        },
        range_words=r"to|through",
        between=r"(?:between|both|either)",
        between_and=r"and|or",
        ratio_words=r"to",
        ratio_context=r"ratio|leverage|coverage|proportion|exchange|split|basis",
        times=(
            r"times\s+(?=(?:the|its|his|her|their|such|that|annual|base|monthly|consolidated|ebitda|earnings|gross|net|"
            r"average|total|current|then|revenues?|trailing|\w+['’]s)\b)|times(?=\s*[\"”;.)])"
        ),
        of=r"of",
        before_currency=r"(?:of\s+)?(?:lawful\s+)?",
        references=r"sections?|articles?|clauses?|paragraphs?|exhibits?|schedules?|annex|appendix|items?|no\.|nos\.|§+",
        prefixes={"euro": "EUR", "euros": "EUR", "eur.": "EUR", "sdr": "XDR", "cdn.$": "CAD", "aus$": "AUD"},
        default_currency="USD",
        minor_joiner=r"(?:\s*,)?(?:\s+and)?\s+",
        price=r"prices?|costs?",
    ),
    "de": _Phrases(
        percent={
            **_SIGNS,
            **dict.fromkeys(["prozent", "prozents", "prozente", "prozenten", "v. h.", "v.h.", "vh"], _PERCENT),
            **dict.fromkeys(["vom hundert", "prozentpunkt", "prozentpunkte", "prozentpunkten"], _PERCENT),
            **dict.fromkeys(["promille", "v. t.", "v.t.", "vom tausend"], _PER_MILLE),
            **dict.fromkeys(["basispunkt", "basispunkte", "basispunkten"], _BASIS_POINT),
        },
        range_words=r"bis",
        between=r"(?:zwischen|mindestens|wenigstens)",
        between_and=r"und(?:\s+(?:höchstens|maximal))?",
        ratio_words=r"zu",
        ratio_context=r"verhältnis|quote|umtausch",
        times=r"(?!)",
        of=r"von|eines|vom",
        before_currency="",
        references=r"§+|art\.|artikeln?|abs\.|absatz|nr\.|ziff\.|ziffer|rn\.?|rz\.?|satz",
        prefixes={
            **{"fr.": "CHF", "fr": "CHF", "sfr.": "CHF", "euro": "EUR", "dm": "DEM", "franken": "CHF"},
            **{"s": "ATS", "ös": "ATS", "szr": "XDR"},
        },
        default_currency="EUR",
        minor_joiner=r"(?:\s+und)?\s+",
        price=r"\w*preis|kosten",
    ),
    "es": _Phrases(
        percent={
            **_SIGNS,
            **dict.fromkeys(["por ciento", "por cien", "por 100", "por cento", "p. 100", "p.100"], _PERCENT),
            **dict.fromkeys(["punto porcentual", "puntos porcentuales"], _PERCENT),
            **dict.fromkeys(["al millar", "por mil", "por 1000", "por 1.000"], _PER_MILLE),
            **dict.fromkeys(["punto básico", "puntos básicos", "puntos basicos"], _BASIS_POINT),
        },
        range_words=r"al?|hasta",
        between=r"entre",
        between_and=r"y|e",
        ratio_words=r"al?",
        ratio_context=r"relación|proporción|ratio|razón|coeficiente",
        times=r"veces(?=\s+(?:el|la|los|las|su|sus|dich[oa]s?|lo|al|del|es[ae]|est[ae])\b|\s*[;.])",
        of=r"del?",
        before_currency=r"(?:de\s+)?",
        references=r"art\.|artículos?|cláusulas?|apartados?|anexos?|n\.º|núm\.|número|párrafos?|fracción|§+",
        prefixes={
            **{"euro": "EUR", "euros": "EUR", "deg": "XDR", "pesos": "$", "dólares": "$", "m.n.": "MXN"},
            **{"m.n.$": "MXN", "ar$": "ARS", "col$": "COP"},
        },
        default_currency="USD",
        minor_joiner=r"(?:\s*,)?(?:\s+(?:y|con))?\s+",
        price=r"precio|costo?",
    ),
    "pt": _Phrases(
        percent={
            **_SIGNS,
            **dict.fromkeys(["por cento", "p.c.", "por 100"], _PERCENT),
            **dict.fromkeys(["ponto percentual", "pontos percentuais"], _PERCENT),
            **dict.fromkeys(["por mil", "por milhar"], _PER_MILLE),
            **dict.fromkeys(["ponto base", "pontos base", "pontos-base", "ponto-base"], _BASIS_POINT),
        },
        range_words=r"a|à|até|ao",
        between=r"entre",
        between_and=r"e",
        ratio_words=r"para|por",
        ratio_context=r"proporção|razão|relação|rácio|índice",
        times=r"vezes(?=\s+(?:o|a|os|as|esse|essa|este|esta|seu|sua|ao|do|da)\b|\s*[;.])",
        of=r"d[eoa]",
        before_currency=r"(?:de\s+)?",
        references=r"art\.|artigos?|cláusulas?|anexos?|n\.º|nº|parágrafos?|inciso|item|lei|§+",
        prefixes={"dse": "XDR", "euro": "EUR", "euros": "EUR", "cr$": "BRE", "ncz$": "BRN", "contos": "PTE"},
        default_currency="BRL",
        minor_joiner=r"(?:\s*,)?(?:\s+e)?\s+",
        price=r"preço|custo",
    ),
}

#: Percentage signs per language and what one of them is in percent
PERCENT_UNITS = {language: phrases.percent for language, phrases in _PHRASES.items()}

#: Currency codes that are written in lower case often enough
_LOWER_CASE_CODES = frozenset(["usd", "eur", "gbp", "chf", "cny", "jpy", "inr", "krw", "cad", "aud", "brl"])
#: Withdrawn currencies outside ISO 4217 lists that old contracts use
_SYMBOLS = currencies.SYMBOLS
_SYMBOL_CLASS = "".join(re.escape(symbol) for symbol in _SYMBOLS)

_GAP = r"[^\S\n]{0,3}\n?[^\S\n]{0,12}"
_OPENING_RE = re.compile(r"\s*[(\[]\s*")
_CLOSING_RE = re.compile(r"\s?[%％¢c]?\s*[)\]]")
_ARTICLE_RE = re.compile(r"\s+an?\s+")
_PERCENT_GAP_RE = re.compile(r"[\s\-‑)]{0,6}")
_PERCENT_ENDING_RE = re.compile(r"ige[nmrs]?(?!\w)")
_LETTERS_RE = re.compile(r"[^\W\d_]+")
_GAP_RE = re.compile(_GAP)
_CURRENCY_GAP_RE = re.compile(rf"{_GAP}[-‑)\]]?\s{{0,2}}")
_NUMBER_BEHIND_RE = re.compile(r"\s{0,2}[(\[]?\.?\d")
_COUNTRY_SYMBOL_RE = re.compile(r"(?:US|R|MX|HK|NZ|AU?|CA?|S)\$(?!\s?\d)|zł|Kč|лв|DM\b|Kčs\b")
_UNIDAD_DE_FOMENTO_RE = re.compile(r"UF(?!\w)")
_THREE_LETTERS_RE = re.compile(r"[^\W\d_]{3}(?![\w$])")
_AMOUNT_BEHIND_RE = re.compile(r"\s{0,2}[$€£¥]?\s?\d")
_MINOR_GAP_RE = re.compile(r"[\s\-‑]{0,3}")
_UNIT_SYMBOL_RE = re.compile(r"[^\W\d_]+(?:[²³23](?!\d))?|[㎡㎥]")
_THOUSANDTHS_RE = re.compile(r"\s+(cent|mil)[ée]simos?\b", re.IGNORECASE)
_CLOSING_BRACKET_RE = re.compile(r"\s*[)\]]")
_UNIT_GAP_RE = re.compile(rf"(?:[-‑]|{_GAP})")
# "US$", "U.S. $", "Cdn. $", "USD $", "R$", "HK $", "AUS $"
_PREFIX_RE = re.compile(
    rf"(?<![^\W_])(?P<word>[^\W\d_](?:[^\W\d_]|\.(?=[^\W\d_]|\s?[{_SYMBOL_CLASS}])){{0,5}}\.?)?(?P<space>\s{{0,2}})"
    rf"(?P<symbol>[{_SYMBOL_CLASS}])[\s\[]{{0,12}}$"
)
_SLASHED_PREFIX_RE = re.compile(r"(?<!\w)(?P<word>S/\.?|N?Cz\$|£stg|\$U|U\$[SD])\s{0,2}$")
_PREFIX_WORD_RE = re.compile(r"(?<![\w$])(?P<word>[^\W\d_](?:[^\W\d_]|\.(?=[^\W\d_])){1,8}\.?)[\s:]{0,3}$")
_WORD_END_RE = re.compile(r"[^\W\d_]+(?:\.(?=[^\W\d_])[^\W\d_]+)*\.?|[%％‰¢]|\d+(?:\.\d+)?|[^\w\s]")
_MINUS_RE = re.compile(r"(?<![\w.,)\]%$€£¥–-])(?<![\d%]\s)[-−–]$")
_QUOTED_DOLLAR = r"(?:\$|dollars?|currency|amounts?|prices?|payments?|fees)"
_DEFINITION_RE = re.compile(
    rf"{_QUOTED_DOLLAR}[\"”'’)]*[^.;$]{{0,60}}?\b(?:means?|refers?|refer(?:ence|ring)s?|(?:is|are|shall\s+be)\s+"
    rf"(?:to|in|expressed|stated|denominated|quoted|payable|made|paid))\b[^.;]{{0,40}}?"
    r"(?P<name>[^\W\d_]+(?:\s+[^\W\d_]+)?\s+dollars|\b[A-Z]{3}\b|"
    r"(?:lawful\s+(?:currency|money)|dollars)\s+of\s+(?:the\s+)?(?P<country>\w+(?:\s+\w+)?))",
    re.IGNORECASE,
)
_COUNTRY_DOLLARS = {
    **{"canada": "CAD", "australia": "AUD", "new zealand": "NZD", "singapore": "SGD", "hong kong": "HKD"},
    **{"united states": "USD", "jamaica": "JMD", "bermuda": "BMD", "barbados": "BBD", "bahamas": "BSD"},
}
_PESO_RE = re.compile(
    r"\b(?:(?P<MXN>moneda\s+nacional|M\.\s?N(?=\.)|mexican[oa]s?|M[ée]xico)|(?P<ARS>argentin[oa]s?|Argentina)|"
    r"(?P<COP>colombian[oa]s?|Colombia)|(?P<CLP>chilen[oa]s?|Chile)|(?P<UYU>uruguay[oa]s?|Uruguay)|"
    r"(?P<DOP>dominican[oa]s?)|(?P<PHP>filipin[oa]s?|Philippines?|Philippine))\b",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(r"(?:[01]?\d|2[0-4]):[0-5]\d$")
_CLOCK_CONTEXT_RE = re.compile(
    r"(?:\b(?:at|by|until|till|from|before|after|between|um|ab|bis|às|a\s+las|até)\s+)$", re.I
)
_CLOCK_BEHIND_RE = re.compile(
    r"\s*(?:[ap]\.?\s?m\b|noon|midnight|hours|hrs|h\b|horas|uhr|o['’]clock|GMT|UTC|[ECMP][SD]?T\b|:\d|"
    r"(?:local|central|eastern|pacific|mountain|greenwich|new\s+york|london)\b[\w\s]{0,20}\btime)",
    re.IGNORECASE,
)
_PAREN_NUMBER_RE = re.compile(r"\s{0,3}[(\[]\s{0,3}$")
#: Units that mean something else too often to be believed behind a bare number
_UNRELIABLE_UNITS = {
    "en": frozenset(["in", "m", "a", "l", "L", "t", "J", "W", "PS", "CV", "CY", "NM", "ar", "are", "mi.", "ac."]),
    "de": frozenset(["in", "a", "J", "W", "CV", "CY", "NM", "ar", "morgen", "fass", "fässer", "in."]),
    "es": frozenset(["in", "a", "J", "W", "NM", "área", "áreas", "area", "areas", "julio", "has.", "e", "in."]),
    "pt": frozenset(["a", "J", "W", "NM", "e", "área", "áreas", "pe", "pes", "in", "in."]),
}
#: Currencies that are more often another word: "Section 3.18 Real Property", "5 won"
_WORDS_AND_MONEY = {
    "en": frozenset(["real", "won", "crown", "crowns", "lei", "sterling"]),
    "de": frozenset(["real", "won", "lei", "kronen", "krone"]),
    "es": frozenset(),
    "pt": frozenset(),
}
_MASS_AND_MONEY = frozenset(["pound", "pounds", "pfund", "pfunde", "libra", "libras"])
_MASS_BEHIND_RE = re.compile(
    r"\s+(?:of(?!\s+sterling)|per\s+square|por\s+pulgadas?|each|or\s+(?:more|less)\s+of|von|de(?!\s+esterlin)|capacity|gross|net|psi)\b",
    re.I,
)
_AREA_BEHIND_RE = re.compile(r"\s+(?P<power>cuadrad[oa]s?|quadrad[oa]s?|c[úu]bic[oa]s?)\b", re.IGNORECASE)


@lru_cache(maxsize=8)
def _names(language: str) -> tuple[dict[str, str | frozenset[str]], int]:
    """All currency names of a language, and the number of words in the longest one."""
    names: dict[str, str | frozenset[str]] = dict(currencies.SHARED_NAMES[language])
    for name, code in currencies.NAMES[language].items():
        names.setdefault(name, code)
    return names, max(len(name.split()) for name in names)


def _spaced(pattern: str) -> re.Pattern:
    return re.compile(rf"(?:{pattern})(?!\w)", re.IGNORECASE)


@dataclass(frozen=True)
class _Compiled:
    range_: re.Pattern
    between: re.Pattern
    between_and: re.Pattern
    ratio: re.Pattern
    ratio_context: re.Pattern
    times: re.Pattern
    of: re.Pattern
    reference: re.Pattern
    before_currency: re.Pattern
    minor_joiner: re.Pattern
    price: re.Pattern


@lru_cache(maxsize=8)
def _compiled(language: str) -> _Compiled:
    phrases = _PHRASES[language]
    return _Compiled(
        range_=re.compile(rf"(?:[-‑–—]|\s+[–—]\s+|(?P<spaced>\s+-\s+)|\s+(?:{phrases.range_words})\s+)", re.IGNORECASE),
        between=re.compile(rf"\b{phrases.between}\s+(?:[^\s\d]+\s+){{0,2}}[^\w\s]?$", re.IGNORECASE),
        between_and=re.compile(rf"\s+(?:{phrases.between_and})\s+", re.IGNORECASE),
        ratio=re.compile(rf"\s?:\s?|[\s-]+(?:{phrases.ratio_words})[\s-]+", re.IGNORECASE),
        ratio_context=re.compile(rf"{phrases.ratio_context}", re.IGNORECASE),
        times=re.compile(rf"\s*\)?\s*(?:{phrases.times})", re.IGNORECASE),
        of=re.compile(rf"\s*(?:\([^()]{{1,20}}\)\s*)?(?:{phrases.of})\s+", re.IGNORECASE),
        reference=re.compile(rf"(?<!\w)(?:{phrases.references})\s*$", re.IGNORECASE),
        before_currency=re.compile(phrases.before_currency, re.IGNORECASE),
        minor_joiner=re.compile(phrases.minor_joiner, re.IGNORECASE),
        price=re.compile(
            rf"\b(?:{phrases.price})(?:(?P<near>(?:\s*:|(?:\s+(?:is|of|at|like|about|approximately|around|ist|von|es|de|é)){{1,2}})?[^\S\n]*\n?[^\S\n]*)|\s(?:[^\d.;,]|\.(?!\s))*?[\s:])$",
            re.IGNORECASE,
        ),
    )


@dataclass(slots=True)
class _Currency:
    code: str | None
    basis: str
    #: Where the whole expression starts or ends
    edge: int


class QuantityReader:
    """Finds the quantities of one text."""

    def __init__(self, text: str, language: str, region: str | None = None):
        self.text = text
        self.language = language
        self.region = region.upper() if region else None
        self.phrases = _PHRASES[language]
        self.patterns = _compiled(language)
        self.reader = NumberReader(text, language, self._decimal_separator())
        self.numbers = self.reader.numbers
        self._starts = [number.start for number in self.numbers]
        self._dollar: tuple[str | None, str] | None = None

    def _decimal_separator(self) -> str | None:
        # Spanish is written both ways: 1.500,50 in Spain, 1,500.50 in Mexico
        if self.language != "es":
            return None
        if self.region in POINT_DECIMAL_REGIONS:
            return "."
        if self.region:
            return ","
        return find_decimal_separator(self.text)

    # Everything together

    def read(self) -> list[Quantity]:
        found: list[Quantity] = []
        index, position = 0, 0
        with localcontext() as context:
            context.prec = 60
            while index < len(self.numbers):
                results = self._read_at(index, position)
                if not results:
                    index += 1
                    continue
                found.extend(results)
                position = results[-1].end
                index = max(index + 1, bisect_right(self._starts, position - 1))
            return self._merge_restatements(found)

    def _read_at(self, index: int, position: int) -> list[Quantity]:
        """What starts with this number. A range gives two results."""
        ratio = self._read_ratio(index)
        if ratio:
            return [ratio]
        first = self._read_single(index, position)
        pair = self._read_range(index, first, position)
        if pair:
            return pair
        return [first] if first else []

    def _read_single(self, index: int, position: int) -> Quantity | None:
        return (
            self._read_percent(index)
            or self._read_money(index, position)
            or self._read_measure(index)
            or self._read_price(index)
        )

    # Numbers written twice before one unit: "five (5) percent", "fifty (50%) percent"

    def _restated_number(self, index: int) -> tuple[Number, int]:
        """The number, or the figure in brackets behind it, and where the unit is expected."""
        number = self.numbers[index]
        if index + 1 >= len(self.numbers):
            return number, number.end
        other = self.numbers[index + 1]
        between = self.text[number.end : other.start]
        if len(between) > 8 or not _OPENING_RE.fullmatch(between):
            return number, number.end
        closing = _CLOSING_RE.match(self.text, other.end)
        if not closing or not _same(number.value, other.value):
            return number, number.end
        return (other if other.in_digits else number), closing.end()

    # Percentages

    def _read_percent(self, index: int, _depth: int = 0) -> Quantity | None:
        number = self.numbers[index]
        value, start = number.value, self._minus(number.start)
        restated, behind_brackets = self._restated_number(index)
        for candidate, stated_value in ((behind_brackets, restated.value), (number.end, value)):
            unit = self._percent_unit(candidate)
            if unit:
                factor, end, sign = unit
                value = stated_value
                return Quantity(
                    PERCENT,
                    start,
                    end,
                    self._signed(value, number, start) * factor,
                    "percent",
                    sign=sign,
                    number=number,
                )
        # "one-half of one percent", "1/2 of 1%"
        if number.value < 1 and index + 1 < len(self.numbers) and not _depth:
            of = self.patterns.of.match(self.text, number.end)
            following = self.numbers[index + 1]
            if of and of.end() < following.start and following.is_fraction:
                return None
            target = index + 1
            # "one-half (1/2) of one percent"
            while target < len(self.numbers) and of and self.numbers[target].start < of.end():
                target += 1
            if of and target < len(self.numbers) and self.numbers[target].start == of.end():
                whole = self._read_percent(target, 1)
                if whole and whole.value <= 1:
                    return replace(whole, start=start, value=whole.value * number.value, number=number)
        # "half a percent"
        if number.is_fraction and self.language == "en":
            article = _ARTICLE_RE.match(self.text, number.end)
            unit = self._percent_unit(article.end()) if article else None
            if unit:
                return Quantity(PERCENT, start, unit[1], value * unit[0], "percent", sign=unit[2], number=number)
        return None

    def _percent_unit(self, position: int) -> tuple[Decimal, int, str] | None:
        text = self.text
        gap = _PERCENT_GAP_RE.match(text, position).end()
        if gap >= len(text):
            return None
        char = text[gap]
        if char in "%％‰":
            ending = _PERCENT_ENDING_RE.match(text, gap + 1) if self.language == "de" else None
            return self.phrases.percent[char], ending.end() if ending else gap + 1, char
        if not char.isalpha() or (gap == position and self.language != "de" and char not in "bBp"):
            return None
        for name, end in self._word_runs(gap, 4):
            if name in self.phrases.percent:
                return self.phrases.percent[name], end, name
        if self.language == "de":
            word = _LETTERS_RE.match(text, gap)
            if word and re.match(r"prozentig(?:e[nmrs]?)?$", word.group(), re.IGNORECASE):
                return _PERCENT, word.end(), "prozent"
            if word and word.group().lower().endswith("prozent"):
                return _PERCENT, word.end(), word.group().lower()
        return None

    def _word_runs(self, position: int, limit: int) -> Iterator[tuple[str, int]]:
        """The next words, joined by single spaces: longest first."""
        words: list[tuple[str, int]] = []
        name = ""
        while len(words) < limit:
            match = _WORD_END_RE.match(self.text, position)
            if not match or (not match.group()[0].isalnum() and words):
                break
            token = match.group().lower()
            name = f"{name}{token}" if not name or not self._space_before else f"{name} {token}"
            if not self.text[match.end() : match.end() + 1].isalnum():
                words.append((name, match.end()))
                if name.endswith("."):
                    words.append((name[:-1], match.end() - 1))
            space = _GAP_RE.match(self.text, match.end())
            self._space_before = space.end() > space.start()
            hyphen = self.text[match.end() : match.end() + 1] in ("-", "‑")
            if hyphen:
                name += "-"
                self._space_before = False
                position = match.end() + 1
                continue
            if not self._space_before:
                break
            position = space.end()
        yield from reversed(words)

    _space_before = False

    # Money

    def _read_money(self, index: int, position: int) -> Quantity | None:
        return self._read_thousands(index) or self._read_plain_money(index, position)

    def _read_thousands(self, index: int) -> Quantity | None:
        """ "TEUR 25", "25 T€": German accounts are in thousands"""
        number = self.numbers[index]
        if self.language != "de" or not number.in_digits:
            return None
        start, end = number.start, number.end
        found = _THOUSANDS_BEFORE_RE.search(self.text, max(0, start - 8), start)
        if found:
            start = found.start()
        else:
            found = _THOUSANDS_BEHIND_RE.match(self.text, end)
            if not found:
                return None
            start, end = self._minus(start), found.end()
        code = {"€": "EUR"}.get(found.group("code"), found.group("code"))
        return Quantity(MONEY, start, end, self._signed(number.value * 1000, number, start), code, number=number)

    def _read_plain_money(self, index: int, position: int) -> Quantity | None:
        number = self.numbers[index]
        if self.text[number.end : number.end + 1] in ("º", "ª", "°"):
            return None  # "$ 2º do art. 30", a misread "§"
        prefix = self._currency_before(number, position)
        restated, unit_position = self._restated_number(index)
        if prefix:
            suffix = self._currency_after(number.end, number, behind_amount=True)
            if suffix is None and unit_position != number.end:
                suffix = self._currency_after(unit_position, number, behind_amount=True)
            code, basis, end = prefix.code, prefix.basis, number.end
            if suffix and (suffix.code == code or basis in (ASSUMED, REGION, DEFINED)):
                code, end = suffix.code, suffix.edge
                basis = suffix.basis if suffix.basis == STATED else basis
            start = self._minus(prefix.edge)
            value = self._value_for(number, code)
            minor = self._minor_part(end, code) if suffix else None
            if minor:
                value, end = value + minor[0], minor[1]
                if minor[2] and basis != STATED:
                    code, basis = minor[2], STATED
            closing = self._accounting_bracket(number, end)
            if closing:
                # "$(2.2) million"
                scaled = self.reader.scale_at(closing)
                if scaled:
                    value, closing = value * scaled[0], scaled[1]
                return Quantity(MONEY, start, closing, -value, code, basis=basis, number=number)
            return Quantity(MONEY, start, end, self._signed(value, number, start), code, basis=basis, number=number)
        if self.text[number.start - 1 : number.start].isalpha() and number.in_digits:
            return None
        suffix = self._currency_after(number.end, number)
        if suffix is None and unit_position != number.end:
            suffix, number = self._currency_after(unit_position, number), restated
        start = self._minus(self.numbers[index].start)
        if suffix:
            value, end = self._value_for(number, suffix.code), suffix.edge
            code, basis = suffix.code, suffix.basis
            minor = self._minor_part(end, suffix.code)
            if minor:
                value, end = value + minor[0], minor[1]
                if minor[2] and basis != STATED:
                    code, basis = minor[2], STATED
            return Quantity(MONEY, start, end, self._signed(value, number, start), code, basis=basis, number=number)
        return self._read_minor_money(index, start)

    def _value_for(self, number: Number, code: str | None) -> Decimal:
        # "3.000 €" in an English text: nobody prices in thousandths of a euro
        if (
            number.other_value is not None
            and self.reader.decimal == "."
            and number.other_value > number.value
            and code in _DOT_GROUP_CURRENCIES
        ):
            return number.other_value
        return number.value

    def _accounting_bracket(self, number: Number, end: int) -> int | None:
        """ "$(1,234)" """
        if self.text[number.start - 1 : number.start] == "(" and self.text[end : end + 1] == ")":
            before = self.text[max(0, number.start - 4) : number.start - 1].rstrip()
            if before and before[-1] in _SYMBOLS:
                return end + 1
        return None

    def _currency_before(self, number: Number, position: int) -> _Currency | None:
        start = max(position, number.start - 40)
        # "$(1,234)" and "$[125.00"
        stop = number.start
        if self.text[stop - 1 : stop] == "(" and self.text[number.end : number.end + 1] == ")":
            stop -= 1
        elif self.text[stop - 1 : stop] in ("-", "−") and self.text[stop - 2 : stop - 1] in _SYMBOLS:
            stop -= 1  # "$-500"
        window = self.text[start:stop]
        if "\n\n" in window and not (_CELL_RE.search(window) and _is_sum(self.text[number.start : number.end])):
            window = window.rpartition("\n\n")[2]
        start = stop - len(window)
        if not window or not (
            window[-1] in _SYMBOLS or window[-1].isspace() or window[-1].isalpha() or window[-1] in ".:[/"
        ):
            return None
        # "$" at the end of a line, then "1.1. The bidder". "$\n6.15. The buyer" can be a price in English
        if self._is_heading(number) and (self.language != "en" or number.value.as_tuple().exponent > -2):
            return None
        match = _SLASHED_PREFIX_RE.search(window)
        if match:
            code = {"cz$": "BRC", "ncz$": "BRN"}.get(match.group("word").lower())
            return _Currency(code or currencies.PREFIXES[match.group("word").lower()], STATED, start + match.start())
        match = _PREFIX_RE.search(window)
        if match:
            return self._symbol_before(match, start)
        match = _PREFIX_WORD_RE.search(window)
        if not match:
            return None
        word, edge = match.group("word"), start + match.start()
        if ":" in match.group()[len(word) :] and len(word) != 3:
            return None
        lower = word.lower()
        for form in (lower, lower.rstrip(".")):
            code = self.phrases.prefixes.get(form)
            if form == "euro" and number.value < 10 and not number.is_formatted:
                continue  # the emission class "Euro 5"
            if code == "$":
                code, basis = self._shared_currency("pesos" if form == "pesos" else "$")
                return _Currency(code, basis, edge)
            if code and (len(form) > 2 or word[0].isupper()) and not (form == "s" and not number.is_formatted):
                return _Currency(code, STATED, edge)
        code = self._code(word, number)
        if code:
            return _Currency(code, STATED, edge)
        if "$" in lower or lower not in currencies.PREFIXES:
            return None
        required = currencies.CASED_PREFIXES.get(lower)
        if (required and required != word) or (word.isupper() and len(word) == 2 and not number.is_formatted):
            return None
        return _Currency(currencies.PREFIXES[lower], STATED, edge)

    def _is_heading(self, number: Number) -> bool:
        """The number of a section on a new line: "6.15. Copies of the invoices" """
        lead = self.text[max(0, number.start - 3) : number.start].rstrip(" \t")
        return lead.endswith("\n") and bool(_HEADING_RE.match(self.text, number.start))

    def _symbol_before(self, match: re.Match, offset: int) -> _Currency:
        symbol, word, space = match.group("symbol"), match.group("word"), match.group("space")
        plain = offset + match.start("symbol")
        if word:
            joined = f"{word}{symbol}".lower()
            for key in (joined, joined.replace(".", ""), f"{word.replace('.', '')}{symbol}".lower()):
                code = self.phrases.prefixes.get(key) or currencies.PREFIXES.get(key)
                if code is None or code == "$":
                    continue
                required = currencies.CASED_PREFIXES.get(key)
                if required and f"{word}{symbol}" != required:
                    continue
                if key in currencies.UNSPACED_PREFIXES and space:
                    continue
                return _Currency(code, STATED, offset + match.start("word"))
            if word.upper() in currencies.CURRENCY_CODES and word.isupper():
                return _Currency(word, STATED, offset + match.start("word"))
        if symbol == "$" or symbol == "＄":
            code, basis = self._shared_currency("$")
            return _Currency(code, basis, plain)
        return _Currency(_SYMBOLS[symbol], STATED, plain)

    def _code(self, word: str, number: Number) -> str | None:
        if len(word) != 3:
            return None
        code = word.upper()
        if code not in currencies.CURRENCY_CODES or not (word.isupper() or word in _LOWER_CASE_CODES or word == "Eur"):
            return None
        if code in currencies.AMBIGUOUS_CODES and not number.is_formatted:
            return None
        if self.text[number.start - 1 : number.start].isalpha() and number.value < 100 and not number.is_formatted:
            return code if word.lower() in _LOWER_CASE_CODES else None  # a name, such as "BBD2"
        return code

    def _currency_after(self, position: int, number: Number, behind_amount: bool = False) -> _Currency | None:
        text = self.text
        gap = _CURRENCY_GAP_RE.match(text, position).end()
        if gap >= len(text):
            return None
        char = text[gap]
        if ")" in text[position:gap] and "(" not in text[max(0, number.start - 2) : number.start]:
            return None  # "(Note 7) $"
        if char in _SYMBOLS:
            if behind_amount:
                return None
            # The symbol in "5 $500" belongs to the second number
            behind = _NUMBER_BEHIND_RE.match(text, gap + 1)
            if behind and (self.language == "en" or not behind.group()[0].isspace()):
                return None
            if char == "$":
                code, basis = self._shared_currency("$")
                return _Currency(code, basis, gap + 1)
            return _Currency(_SYMBOLS[char], STATED, gap + 1)
        filler = self.patterns.before_currency.match(text, gap)
        for start in {filler.end() if filler else gap: None, gap: None}:
            found = self._currency_name(start, number)
            if found:
                return found
        return None

    def _currency_name(self, position: int, number: Number) -> _Currency | None:
        if not self.text[position : position + 1].isalpha():
            return None
        symbol = _COUNTRY_SYMBOL_RE.match(self.text, position)
        if symbol:
            code = "DEM" if symbol.group() == "DM" else currencies.PREFIXES.get(symbol.group().lower())
            return _Currency(code, STATED, symbol.end()) if code else None
        if self.language == "es" and _UNIDAD_DE_FOMENTO_RE.match(self.text, position):
            return _Currency("CLF", STATED, position + 2)  # the Chilean unidad de fomento
        names, longest = _names(self.language)
        for name, end in self._word_runs(position, min(longest, 7)):
            code = names.get(name)
            if code is None:
                continue
            bare = self.text[position:end]
            if name in currencies.AMBIGUOUS_NAMES[self.language] and not self._is_money_name(name, bare, end, number):
                continue
            if name in _DOLLAR_NAMES[self.language]:
                shared, basis = self._shared_currency("$")
                return _Currency(shared, basis, end)
            if isinstance(code, frozenset):
                shared, basis = self._shared_currency(name)
                return _Currency(shared, basis, end)
            return _Currency(code, STATED, end)
        word = _THREE_LETTERS_RE.match(self.text, position)
        if word and word.group() == "RMB":
            return _Currency("CNY", STATED, word.end())
        if word:
            following = _AMOUNT_BEHIND_RE.match(self.text, word.end())
            code = self._code(word.group(), number)
            # In "500 CAD 600" the code belongs to the second number, unless the text puts codes behind
            if code and not (following and self.language == "en"):
                return _Currency(code, STATED, word.end())
        return None

    def _is_money_name(self, name: str, written: str, end: int, number: Number) -> bool:
        """ "5,000 pounds of steel" is no money, "5,000 pounds" is."""
        if name in _MASS_AND_MONEY:
            return not _MASS_BEHIND_RE.match(self.text, end)
        if name in _WORDS_AND_MONEY[self.language]:
            return number.scale > 1 or number.value >= 1000
        return True

    def _shared_currency(self, name: str) -> tuple[str | None, str]:
        """What "$" or a name such as "pesos" means in this text."""
        if name == "$":
            if self._dollar is None:
                self._dollar = self._find_dollar()
            return self._dollar
        shared = currencies.SHARED_NAMES[self.language].get(name, frozenset())
        code = currencies.TERRITORY_CURRENCY.get(self.region) if self.region else None
        if code in shared:
            return code, REGION
        usual = currencies.NAMES[self.language].get(name)
        if usual:
            return usual, STATED
        if name.startswith("peso"):
            country = self._peso_country()
            return country, REGION if country else ASSUMED
        return None, ASSUMED

    def _find_dollar(self) -> tuple[str | None, str]:
        defined = self._defined_dollar()
        if defined:
            return defined, DEFINED
        if self.region in currencies.REGION_CURRENCY:
            return currencies.REGION_CURRENCY[self.region], REGION
        if self.language == "es" and re.search(r"\bpesos?\b|\bM\.\s?N\.", self.text, re.IGNORECASE):
            country = self._peso_country()
            if country:
                return country, REGION
        if self.language == "es" and not re.search(r"\bUS\s?\$|\bUSD\b|\bd[óo]lar(?:es)?\b", self.text, re.IGNORECASE):
            return None, ASSUMED  # some ten Spanish-speaking countries write "$"
        return "USD", ASSUMED

    def _peso_country(self) -> str | None:
        votes: dict[str, int] = {}
        for match in _PESO_RE.finditer(self.text):
            votes[match.lastgroup] = votes.get(match.lastgroup, 0) + 1
        return max(votes, key=votes.get) if votes else None

    def _defined_dollar(self) -> str | None:
        """ "All dollar amounts are in Canadian dollars", '"$" means the lawful currency of Canada'"""
        if self.language != "en":
            return None
        for match in _DEFINITION_RE.finditer(self.text):
            country = match.group("country")
            if country:
                words = country.lower().split()
                code = _COUNTRY_DOLLARS.get(" ".join(words)) or _COUNTRY_DOLLARS.get(words[0])
            else:
                name = " ".join(match.group("name").lower().split())
                code = currencies.NAMES["en"].get(name)
                if code is None and match.group("name").isupper():
                    code = name.upper()
            if code in currencies.REGION_CURRENCY.values():
                return code
        return None

    def _minor_part(self, position: int, code: str | None) -> tuple[Decimal, int, str | None] | None:
        """ "and fifty cents" behind "five dollars", "17/100 M.N." behind "mil pesos" """
        joiner = self.patterns.minor_joiner.match(self.text, position)
        if not joiner:
            return None
        index = bisect_right(self._starts, joiner.end() - 1)
        if index >= len(self.numbers) or self.numbers[index].start != joiner.end():
            return None
        number = self.numbers[index]
        if self.text[number.start : number.end].endswith("/100") and number.value < 1:
            local = re.compile(r"\s*(?:M\.\s?N\.|moneda\s+nacional|dollars|d[óo]lares)", re.I).match(
                self.text, number.end
            )
            is_mexican = local is not None and local.group().strip()[0] in "Mm"
            if re.match(r"0\d\d/", self.text[number.start : number.end]):
                number = replace(number, value=number.value / 10)  # "024/100" for .024
            return number.value, local.end() if local else number.end, "MXN" if is_mexican else None
        thousandths = _THOUSANDTHS_RE.match(self.text, number.end)
        if thousandths and number.value < 1000:
            return number.value / (100 if thousandths.group(1).lower() == "cent" else 1000), thousandths.end(), None
        if number.value >= 100:
            return None
        minor = self._minor_name(number.end)
        if minor and (minor[0] is None or minor[0] == code):
            return number.value * minor[1], minor[2], None
        return None

    def _minor_name(self, position: int) -> tuple[str | None, Decimal, int] | None:
        gap = _MINOR_GAP_RE.match(self.text, position).end()
        symbol = currencies.MINOR_SYMBOLS.get(self.text[gap : gap + 1])
        if symbol:
            return symbol[0], symbol[1], gap + 1
        if not self.text[gap : gap + 1].isalpha():
            return None
        for name, end in self._word_runs(gap, 4):
            if name in currencies.MINOR_NAMES[self.language]:
                code, fraction = currencies.MINOR_NAMES[self.language][name]
                return code, fraction, end
        return None

    def _read_minor_money(self, index: int, start: int) -> Quantity | None:
        """ "25 cents" """
        number = self.numbers[index]
        minor = self._minor_name(number.end) or self._minor_name(self._restated_number(index)[1])
        if not minor:
            return None
        code, fraction, end = minor
        # "fifteen cents (15c)"
        behind = _PAREN_BETWEEN_RE.match(self.text, end)
        if behind and index + 1 < len(self.numbers) and self.numbers[index + 1].start == behind.end():
            closing = re.compile(r"\s?[c¢]\s?[)\]]").match(self.text, self.numbers[index + 1].end)
            if closing and _same(number.value, self.numbers[index + 1].value):
                end = closing.end()
        basis = STATED
        if code is None:
            code = currencies.TERRITORY_CURRENCY.get(self.region) if self.region else None
            basis = REGION if code else ASSUMED
            if code is None:
                code = self._shared_currency("$")[0] if self.language == "en" else self.phrases.default_currency
        return Quantity(MONEY, start, end, number.value * fraction, code, basis=basis, number=number)

    def _read_price(self, index: int) -> Quantity | None:
        """ "Exercise Price per Share: 23.62": a number without a currency that is called a price"""
        number = self.numbers[index]
        if not number.in_digits or number.is_fraction or self._is_reference(number.start):
            return None
        begin = max(self.numbers[index - 1].end if index else 0, number.start - 60)
        trigger = self.patterns.price.search(self.text, begin, number.start)
        if not trigger or self._is_heading(number):
            return None
        written = self.text[number.start : number.end]
        if not (trigger.group("near") is not None or re.search(r"\d[.,]\d\d$", written)):
            return None
        if (
            _NO_PRICE_RE.match(self.text, number.end)
            or _TIME_UNIT_RE.match(self.text, number.end)
            or self._percent_unit(number.end)
        ):
            return None
        if re.fullmatch(r"(?:19|20)\d\d", written) and ":" not in trigger.group():
            return None  # "Die Kosten 2023 sind bekannt"
        if self.language == "de" and re.compile(r"\s+[A-ZÄÖÜ][a-zäöüß]").match(self.text, number.end):
            return None  # "Preis: 1.200 Stück"
        code, basis = self.phrases.default_currency, ASSUMED
        if self.language in ("de", "pt") and self.region in currencies.TERRITORY_CURRENCY:
            code, basis = currencies.TERRITORY_CURRENCY[self.region], REGION
        if self.language in ("en", "es"):
            code, basis = self._shared_currency("$")
        return Quantity(MONEY, number.start, number.end, number.value, code, basis=basis, number=number)

    # Ranges

    def _read_range(self, index: int, first: Quantity | None, position: int) -> list[Quantity] | None:
        """ "5 to 10 percent", "$5 to $10 million": the first number shares the unit or the scale of the second."""
        if index + 1 >= len(self.numbers):
            return None
        number, following = self.numbers[index], self.numbers[index + 1]
        start = first.end if first else number.end
        if following.start - start > 24:
            return None
        joined = self.patterns.range_.match(self.text, start)
        is_between = False
        if first is None:
            dimensions = self._read_dimensions(index)
            if dimensions:
                return dimensions
        if not joined:
            joined = self.patterns.between_and.match(self.text, start)
            is_between = bool(joined)
        if not joined:
            return None
        before = self.text[max(0, number.start - 40) : first.start if first else number.start]
        if is_between and not self.patterns.between.search(before):
            return None
        if not is_between and joined.groupdict().get("spaced") and re.search(r"[^\W\d_]\s*$", before):
            return None  # "Tier 1 - 5%"
        if self.patterns.reference.search(before[-20:]):
            return None
        second = self._read_single(index + 1, joined.end() if first is None else start)
        if second is None and first is not None and first.kind == MONEY and following.start == joined.end():
            second = self._share_currency(first, index)
        if second is None or second.start != joined.end():
            return None
        if first is None:
            if not self._can_share(number, following) or self.text[number.start - 1 : number.start].isalpha():
                return None
            factor = second.value / following.value if following.value and second.kind == PERCENT else Decimal(1)
            value = number.value
            shares_scale = (number.in_digits and following.in_digits) or following.scale >= 10**6
            if number.scale == 1 and following.scale > 1 and shares_scale and number.mantissa <= following.mantissa:
                value *= following.scale
            edge = self._minus(number.start)
            value = self._signed(value * abs(factor), number, edge)
            return [
                Quantity(
                    second.kind,
                    edge,
                    number.end,
                    value,
                    second.unit,
                    basis=second.basis,
                    sign=second.sign,
                    number=number,
                ),
                second,
            ]
        if first.kind == second.kind == MONEY and number.scale == 1 and following.scale > 1:
            # "$5 to $10 million", but "$500 to $1 million"
            if number.mantissa < following.mantissa and first.unit == second.unit and number.value < 1000:
                return [replace(first, value=first.value * following.scale), second]
        return None

    def _read_dimensions(self, index: int) -> list[Quantity] | None:
        """ "8 1/2 x 11 inches", "10 x 20 x 30 cm": all sides have the unit of the last one"""
        sides = [self.numbers[index]]
        while len(sides) < 3 and index + len(sides) < len(self.numbers):
            following = self.numbers[index + len(sides)]
            if not _TIMES_RE.fullmatch(self.text, sides[-1].end, following.start):
                break
            sides.append(following)
        if len(sides) == 1 or not all(side.in_digits for side in sides):
            return None
        last = self._read_measure(index + len(sides) - 1)
        if last is None or last.kind != "length":
            return None
        return [Quantity("length", side.start, side.end, side.value, last.unit, number=side) for side in sides[:-1]] + [
            last
        ]

    def _share_currency(self, first: Quantity, index: int) -> Quantity | None:
        """ "$5-10 million": the currency of the first number holds for the second"""
        number, following = self.numbers[index], self.numbers[index + 1]
        if not following.in_digits or first.end != number.end or self._has_unit(index + 1, following):
            return None
        if following.scale == 1 and not (following.is_formatted and number.is_formatted):
            return None
        if following.value * number.scale <= number.value:
            return None
        return Quantity(
            MONEY, following.start, following.end, following.value, first.unit, basis=first.basis, number=following
        )

    def _can_share(self, number: Number, following: Number) -> bool:
        if number.value >= following.value and number.mantissa > following.mantissa:
            return False
        if number.in_digits and following.in_digits and 0 < number.value < 10 and following.value > 1000 * number.value:
            return False  # "2-7000 gal tanks"
        # a year in front: "in 2019 to 5%"
        written = self.text[number.start : number.end]
        return not re.fullmatch(r"(?:19|20)\d\d", written) or following.value > 1000

    # Ratios

    def _read_ratio(self, index: int) -> Quantity | None:
        number = self.numbers[index]
        text = self.text
        if self._is_reference(number.start) or text[number.start - 1 : number.start] == "/":
            return None
        multiple = self._read_multiple(index)
        if multiple:
            return multiple
        if number.is_fraction and "/" in text[number.start : number.end]:
            return self._read_slash_ratio(number)
        # "one (1) to one (1)"
        number, left_end = self._restated_number(index)
        first, start = self.numbers[index], self.numbers[index].start
        step = index + 1 if left_end == first.end else index + 2
        if step >= len(self.numbers) or number.scale > 1:
            return None
        other = self.numbers[step]
        if other.start - left_end > 12:
            return None
        joined = self.patterns.ratio.match(text, left_end) or (
            re.compile(r"[\s-]+for[\s-]+", re.I).match(text, left_end) if self.language == "en" else None
        )
        if (
            not joined
            or "\n\n" in joined.group()
            or joined.end() != other.start
            or not number.value
            or not other.value
            or other.scale > 1
        ):
            return None
        other, end = self._restated_number(step)
        separator = joined.group().strip(" -\n\t").lower()
        before = text[max(0, start - 80) : start]
        in_context = bool(self.patterns.ratio_context.search(before.rsplit(". ", 1)[-1]))
        if self._has_unit(index, other):
            return None
        if separator == ":":
            if re.compile(r"\s?:\s?\d|-\w|/\d|\.\.\d").match(text, end) or re.search(r"\d\s?:\s?$|[\w]$", before):
                return None
            is_time = _CLOCK_RE.fullmatch(text[start:end])
            if is_time and (not in_context or _CLOCK_CONTEXT_RE.search(before)):
                # "10:30". "2:1" does not look like a time
                return None
            if (_CLOCK_CONTEXT_RE.search(before) and _CLOCK_BEHIND_RE.match(text, end)) or _CLOCK_BEHIND_RE.match(
                text, end
            ):
                return None
            written = text[start:end]
            if re.search(r"(?<![\d.,])0\d", written) or re.compile(r"(?:no|cap|nr|n[º°])\.?\s*$", re.I).search(before):
                return None  # "Cap. 65:05", "No.1:07-cv-00169"
            if other.value != 1 and not in_context and not _MAP_SCALE_RE.fullmatch(written) and number.value > 20:
                return None
            if re.search(r":\s", written) and not in_context:
                return None  # "Article 4: 1. The Company"
        elif separator == "for":
            behind = text[end : end + 60]
            if not re.search(r"split|consolidat|combination|exchange|basis", before[-60:] + behind, re.IGNORECASE):
                return None
        elif (other.value != 1 and not in_context) or (
            other.value == 1 and not number.in_digits and not in_context and self.language != "en"
        ):
            return None
        return Quantity(RATIO, start, end, number.value, None, right=other.value, number=number)

    def _read_multiple(self, index: int) -> Quantity | None:
        """ "3.5x", "1.5 times the base salary" """
        number, end = self._restated_number(index)
        first = self.numbers[index]
        if number.scale > 1:
            return None
        if first.in_digits:
            # "3.5x", but not the multiplication "7.5 x revenue"
            sign = re.compile(r"[x×X](?!\w)(?!\s*[\d($\"“])").match(self.text, first.end)
            if first.is_fraction or first.value > 1000:
                sign = None
            elif sign and sign.group() == "X" and first.value == first.value.to_integral_value():
                sign = None  # "Chapter 1X", a misread "IX"
            if sign:
                return Quantity(RATIO, first.start, sign.end(), first.value, None, right=Decimal(1), number=first)
        match = self.patterns.times.match(self.text, end)
        if match:
            stop = match.end() - (len(match.group()) - len(match.group().rstrip()))
            return Quantity(RATIO, first.start, stop, number.value, None, right=Decimal(1), number=number)
        return None

    def _read_slash_ratio(self, number: Number) -> Quantity | None:
        """ "3/1" is a ratio, "1/3" is a fraction unless the text calls it a ratio."""
        left, right = re.split("/", self.text[number.start : number.end])[:2]
        if not right.isdecimal() or not left.isdecimal() or not int(right) or not int(left):
            return None
        before = self.text[max(0, number.start - 60) : number.start]
        named = re.search(
            r"\b(?:ratio|verhältnis|relación|proporción|razão|proporção|margem|índice)\b[^\d.;]*$",
            before,
            re.IGNORECASE,
        )
        if (
            ((right != "1" or self.language != "en") and not named)
            or self._percent_unit(number.end)
            or (number.start and before[-1:] in "$€£")
        ):
            return None
        return Quantity(RATIO, number.start, number.end, Decimal(left), None, right=Decimal(right), number=number)

    def _has_unit(self, index: int, other: Number) -> bool:
        """ "5 to 1 percent", "10 to 15 days" and "$3 to 1" are no ratios."""
        if self._percent_unit(other.end) or self._currency_after(other.end, other) or self._unit(other.end, other):
            return True
        if self.text[self.numbers[index].start - 1 : self.numbers[index].start] in _SYMBOLS:
            return True
        return bool(_TIME_UNIT_RE.match(self.text, other.end))

    def _is_reference(self, position: int) -> bool:
        return bool(self.patterns.reference.search(self.text[max(0, position - 20) : position]))

    # Measures

    def _read_measure(self, index: int) -> Quantity | None:
        first = self.numbers[index]
        if self._is_reference(first.start):
            return None
        number, position = self._restated_number(index)
        unit = self._unit(first.end, first)
        if unit is None and position != first.end:
            unit = self._unit(position, number)
        else:
            number = first
        if unit is None:
            return None
        kind, name, end = unit
        written = self.text[first.start : first.end]
        if not first.in_digits and _BARE_MILLION_RE.fullmatch(written):
            if re.search(r"\b(?:per|por|pro)\s+$", self.text[max(0, first.start - 6) : first.start], re.IGNORECASE):
                return None  # "Dollars per million BTU" names a unit of price
        if (
            kind == "mass"
            and end - first.end == 1
            and _LETTERED_BEFORE_RE.search(self.text, max(0, first.start - 12), first.start)
        ):
            return None  # "Artikel 33a, 37g"
        misread = _SQUARE_KILOMETER_RE.match(self.text, end) if name == "kilometer" else None
        if misread:
            kind, name, end = "area", "square_kilometer", misread.end()
        if _SPEED_RE.match(self.text, end) and kind == "length":
            return None
        value = self._measured_value(first, number, name)
        start = first.start
        spaced = self._spaced_groups(index, name) if number is first else None
        if spaced:
            start, value = spaced
        half = re.compile(r"\s+(?:y\s+medi[oa]|e\s+mei[oa])\b").match(self.text, end)
        if half and self.language in ("es", "pt"):
            # "un metro y medio cuadrado"
            kind, name, end = self._extended(kind, name, half.end())
            value += Decimal("0.5")
        return Quantity(kind, start, end, value, name, number=number)

    def _measured_value(self, first: Number, number: Number, name: str) -> Decimal:
        """Spanish without a country: "50,000 litros" is fifty thousand in Mexico and Peru, and hardly ever fifty."""
        written = self.text[number.start : number.end]
        is_open = self.language == "es" and not self.region and number.other_value is not None and "," in written
        # surveys measure distances to the millimetre: "66,366 metros"
        if is_open and (name != "meter" or written.endswith("000")):
            return max(number.value, number.other_value)
        return number.value

    def _spaced_groups(self, index: int, name: str) -> tuple[int, Decimal] | None:
        """ "388 291 ha" in an English text. Units of small things are left out: "item 2 100 ml"."""
        number = self.numbers[index]
        if not index or self.language != "en" or name not in _BIG_UNITS:
            return None
        head = self.numbers[index - 1]
        between = self.text[head.start : number.end]
        if not re.fullmatch(r"\d{2,3} \d{3}(?:\.\d+)?", between) or self._is_reference(head.start):
            return None
        if re.search(r"[\d.,]\s?$", self.text[max(0, head.start - 2) : head.start]):
            return None
        return head.start, Decimal(between.replace(" ", ""))

    def _unit(self, position: int, number: Number) -> tuple[str, str, int] | None:
        text = self.text
        gap = _UNIT_GAP_RE.match(text, position).end()
        if gap >= len(text):
            return None
        char = text[gap]
        if char in '"″”“' and gap == position:
            return self._inches(position, number)
        if not (char.isalpha() or char in "㎡㎥"):
            return None
        filler = re.compile(r"de\s+", re.IGNORECASE).match(text, gap) if self.language in ("es", "pt") else None
        for start in {filler.end() if filler else gap: None, gap: None}:
            symbol = _UNIT_SYMBOL_RE.match(text, start)
            if (
                symbol
                and not text[symbol.end() : symbol.end() + 1].isalnum()
                and not self._is_part_of_reference(number, position, start, symbol)
            ):
                form = symbol.group()
                found = units.SYMBOLS.get(form)
                if (
                    found
                    and "\n" in text[position:gap]
                    and form in units.AMBIGUOUS_UNITS
                    and len(form) == 2
                    and form.isupper()
                ):
                    found = None
                if found is None or form in _UNRELIABLE_UNITS[self.language]:
                    found = self._symbol_in_context(form, symbol.end(), number)
                if found:
                    return self._extended(*found, symbol.end())
            for name, end in self._word_runs(start, 4):
                found = units.UNITS[self.language].get(name)
                if found is None or name in _UNRELIABLE_UNITS[self.language]:
                    continue
                if name in _MASS_AND_MONEY and not _MASS_BEHIND_RE.match(text, end):
                    continue
                return self._extended(*found, end)
        return None

    def _is_part_of_reference(self, number: Number, position: int, start: int, symbol: re.Match) -> bool:
        """
        One letter behind a number is a unit less often than something else: "Rdnr. 20 m. w. N.", "052-2008L-EM",
        "Block 15/16g", "L.1L.C.", "2 L 823/91", "art. 167-G".
        """
        text, form, end = self.text, symbol.group(), symbol.end()
        if form.isupper() and re.compile(r"-[A-Z]").match(text, end):
            return True
        if len(form) > 1:
            return False
        gap = text[position:start]
        before = text[max(0, number.start - 1) : number.start]
        return (
            bool(re.compile(r"-\w|\.\s?\w\.|\s\d+/\d").match(text, end))
            or (gap == "-" and form.isupper())
            or (gap.strip() not in ("", "-"))  # "37 de l'esmentada"
            or ("\n" in gap and text[number.start : number.end].isdecimal())
            or (number.is_fraction and "/" in text[number.start : number.end])
            or (before.isalpha() and before.isupper())
            or text[number.end - 1 : number.end] in ("-", "–", "—")
        )

    def _symbol_in_context(self, form: str, end: int, number: Number) -> tuple[str, str] | None:
        """Symbols that need more evidence: "81 m", "450,000 t" and the capitals of "SORO FISIOLÓGICO 500 ML"."""
        text = self.text
        if self.language in ("es", "pt") and form.upper() in units.CAPITAL_SYMBOLS:
            if form == "HA" or (form.istitle() and len(form) == 2 and form != "Mm"):
                return units.CAPITAL_SYMBOLS[form.upper()]
            before = [c for c in text[max(0, number.start - 40) : number.start] if c.isalpha()][-8:]
            if form.isupper() and len(before) > 4 and all(c.isupper() for c in before):
                return units.CAPITAL_SYMBOLS[form]
            if form in ("ML", "CM", "MG", "MCG") or (
                form in ("MM", "M") and _SIDE_BEFORE_RE.search(text, max(0, number.start - 20), number.start)
            ):
                return units.CAPITAL_SYMBOLS[form]
        if self.language == "es" and form == "Has" and number.is_formatted:
            return "area", "hectare"
        if self.language == "es" and form in ("bl", "bls") and number.is_formatted:
            return "volume", "barrel"
        if self.language == "de" and form == "Ar":
            return "area", "are"
        if self.language != "en":
            return None
        if form == "t" and (number.is_formatted or re.compile(r"/\s?(?:year|yr|a|day|d|h|ha)\b").match(text, end)):
            return "mass", "metric_ton"
        if form == "m":
            before, behind = text[max(0, number.start - 45) : number.start], text[end : end + 25]
            if _METERS_BEFORE_RE.search(before) or _METERS_BEHIND_RE.match(behind):
                return "length", "meter"
        return None

    def _extended(self, kind: str, unit: str, end: int) -> tuple[str, str, int]:
        """ "metros" and "cuadrados" with something in between; "m" and a raised 2 cut off by a line break"""
        if kind == "length":
            power = _AREA_BEHIND_RE.match(self.text, end)
            if power:
                word = (
                    "cubic"
                    if power.group("power").lower().startswith("c") and "bic" in power.group("power").lower()
                    else "square"
                )
                name = f"{word}_{unit}"
                if name in units.UNIT_KINDS:
                    return units.UNIT_KINDS[name], name, power.end()
        return kind, unit, end

    def _inches(self, position: int, number: Number) -> tuple[str, str, int] | None:
        """
        5" is five inches only next to a thing that is measured. Most often the mark closes a quotation, belongs to an
        angle (9°33'49.77") or is a misread "th".
        """
        if self.language != "en" or number.value > 400:
            return None
        before = self.text[max(0, number.start - 40) : number.start]
        if "°" in before[-10:] or before[-1:] in ("'", "’", '"', ".", "#"):
            return None
        if _INCHES_BEHIND_RE.match(self.text, position + 1) or _INCHES_BEFORE_RE.search(before):
            return "length", "inch", position + 1
        return None

    # Signs

    def _minus(self, start: int) -> int:
        """Where the expression starts, including a minus sign."""
        return start - 1 if _MINUS_RE.search(self.text, max(0, start - 3), start) else start

    def _signed(self, value: Decimal, number: Number, start: int) -> Decimal:
        negative = self.text[start : start + 1] in ("-", "−", "–")
        # "$-500"
        inner = (
            self.text[number.start - 1 : number.start] in ("-", "−")
            and self.text[number.start - 2 : number.start - 1] in _SYMBOLS
        )
        return -value if negative or inner else value

    # "One Million Dollars ($1,000,000)"

    def _merge_restatements(self, found: list[Quantity]) -> list[Quantity]:
        merged: list[Quantity] = []
        for item in found:
            item = self._include_legal_tender(item)
            previous = merged[-1] if merged else None
            joined = previous and (self._join(previous, item) or self._join_misspelt(previous, item))
            if joined:
                merged[-1] = joined
                continue
            item = self._include_words_behind(item)
            widened = self._include_bare_number(item)
            merged.append(item if previous and widened.start < previous.end else widened)
        return merged

    def _include_legal_tender(self, item: Quantity) -> Quantity:
        """ "$1.500.000 M/CTE": moneda corriente, the Colombian peso"""
        if self.language != "es" or item.kind != MONEY or self.region not in (None, "CO"):
            return item
        if item.basis == STATED and item.unit != "COP":
            return item
        behind = _COLOMBIAN_TENDER_RE.match(self.text, item.end)
        return replace(item, end=behind.end(), unit="COP", basis=STATED) if behind else item

    def _join(self, first: Quantity, second: Quantity) -> Quantity | None:
        if first.kind != second.kind or not _PAREN_BETWEEN_RE.fullmatch(self.text, first.end, second.start):
            return None
        if not _same(first.value, second.value):
            return None
        closing = re.compile(r"[^()\[\]]{0,24}[)\]]").match(self.text, second.end)
        if not closing and re.search(r"\d", self.text[second.start : second.end]):
            return None  # words that repeat the figures are enough, even when the bracket is never closed
        end = closing.end() if closing and not closing.group().strip(" )]\n") else second.end
        if first.kind == RATIO and first.right != second.right:
            return None
        unit, basis = first.unit, first.basis
        if first.unit != second.unit:
            if first.kind != MONEY or (STATED in (first.basis,) and second.basis == STATED):
                return None
            stated = second if second.basis == STATED else first
            unit, basis = stated.unit, stated.basis
        # "one third percent (0.33%)": the words are more exact here
        exact = first if first.value.as_tuple().exponent < second.value.as_tuple().exponent else second
        return replace(first, end=end, value=exact.value, unit=unit, basis=basis)

    def _join_misspelt(self, first: Quantity, second: Quantity) -> Quantity | None:
        """ "R$ 601.618,50 (seissentos e um mil e dezoito reais e cinquenta centavos)": only the last words are readable"""
        if first.kind != MONEY or second.kind != MONEY or first.unit != second.unit or second.value >= first.value:
            return None
        if re.search(r"\d", self.text[second.start : second.end]) or not _MISSPELT_SUM_RE.fullmatch(
            self.text, first.end, second.start
        ):
            return None
        closing = _CLOSING_BRACKET_RE.match(self.text, second.end)
        if not closing or all(first.value % part != second.value for part in (10, 100, 1000)):
            return None
        return replace(first, end=closing.end())

    def _include_words_behind(self, item: Quantity) -> Quantity:
        """ "$5,000.00 (five thousand)" """
        if item.kind not in (MONEY, *MEASURES):
            return item
        opening = _PAREN_BETWEEN_RE.match(self.text, item.end)
        if not opening:
            return item
        index = bisect_right(self._starts, opening.end() - 1)
        if index >= len(self.numbers) or self.numbers[index].start != opening.end():
            return item
        number = self.numbers[index]
        closing = _CLOSING_BRACKET_RE.match(self.text, number.end)
        if item.kind in MEASURES:
            # "five thousand hectares (5,000 has.)", "mil pies cúbicos (1.000 PC)": the short form need not be known
            closing = closing or re.compile(r"\s*[^\W\d_]{1,4}\.?\s*[)\]]").match(self.text, number.end)
            if closing and _same(number.value, item.value):
                return replace(item, end=closing.end())
            return item
        if number.in_digits or not closing or not _same(number.value, item.value):
            return item
        return replace(item, end=closing.end())

    def _include_bare_number(self, item: Quantity) -> Quantity:
        """ "5.000,00 (cinco mil reais)": the first number has no currency of its own."""
        if item.kind != MONEY:
            return item
        index = bisect_right(self._starts, item.start - 1) - 1
        if index < 0:
            return item
        number = self.numbers[index]
        between = self.text[number.end : item.start]
        if not (1 <= len(between) <= 6 and _PAREN_BETWEEN_RE.fullmatch(between)) or not _same(number.value, item.value):
            return item
        closing = _CLOSING_BRACKET_RE.match(self.text, item.end)
        if not closing or not number.is_formatted:
            return item
        return replace(item, start=number.start, end=closing.end())


POINT_DECIMAL_REGIONS = frozenset(["MX", "GT", "HN", "NI", "SV", "PA", "DO", "PR", "US", "CU"])
_DOT_GROUP_CURRENCIES = frozenset(
    [
        "EUR",
        "DEM",
        "ITL",
        "ESP",
        "ATS",
        "NLG",
        "BEF",
        "PTE",
        "FRF",
        "BRL",
        "DKK",
        "NOK",
        "SEK",
        "TRY",
        "PLN",
        "IDR",
        "VND",
        "CLP",
        "COP",
    ]
)
_DOLLAR_NAMES = {
    "en": frozenset(["dollar", "dollars"]),
    "de": frozenset(["dollar", "dollars"]),
    "es": frozenset(),
    "pt": frozenset(),
}
_THOUSANDS_BEFORE_RE = re.compile(r"(?<!\w)[TtKk](?P<code>EUR|CHF|USD|€)\s{0,2}$")
_THOUSANDS_BEHIND_RE = re.compile(r"\s{0,2}[TtKk](?P<code>EUR|CHF|USD|€)(?!\w)")
_COLOMBIAN_TENDER_RE = re.compile(
    r"\s*\(?(?:M\s?/\s?(?:CTE|L|C)(?!\w)\.?|moneda\s+(?:corriente|legal)(?:\s+colombiana)?(?!\w))", re.I
)
_NO_PRICE_RE = re.compile(r"\w|[.,:/]\d|\s*[/:]|\s*(?:times|percent|x)\b", re.IGNORECASE)
#: "60 miles per hour" and "744 km?", a misread "km²", are no lengths
_SPEED_RE = re.compile(
    r"\s*(?:/\s*(?:h|hr|s|sec|min)|per\s+(?:hour|second|minute)|an\s+hour|pro\s+stunde|por\s+hor?a|por\s+minuto)\b|"
    r"\s*\^|\s*\?\s*[(,;a-zà-ÿ]",
    re.IGNORECASE,
)
#: A scanner reads "km²" as "km?"
_SQUARE_KILOMETER_RE = re.compile(r"\?(?=\s*(?:[(,;a-zà-ÿ]|\n))")
_TIMES_RE = re.compile(r"\s?(?:x|X|×|by|por)\s?")
_BARE_MILLION_RE = re.compile(r"(?:million|mill[óo]n|millones|milh[ãa]o|milh[õo]es)", re.IGNORECASE)
_LETTERED_BEFORE_RE = re.compile(
    r"(?:\d[a-z]\s?(?:,|und|bis|[-–])|(?:artikeln?|art\.|§+)(?:\s?\d+\s?(?:bis|und|[-–]))?)\s?$", re.IGNORECASE
)
_SIDE_BEFORE_RE = re.compile(
    r"\b(?:largura|comprimento|altura|di[âa]metro|espessura|profundidade?|ancho|largo|longitud|espesor|medidas?)\s*:?\s*$",
    re.IGNORECASE,
)
_BIG_UNITS = frozenset(
    ["hectare", "acre", "cubic_meter", "square_meter", "metric_ton", "kilowatt_hour", "megawatt_hour", "gigawatt_hour"]
)
_METERS_BEFORE_RE = re.compile(
    r"\b(?:elevations?|altitude|heights?|depths?|lengths?|widths?|diameter|distance|radius|spacing|thickness|wide|high|deep|"
    r"long|tall|above|below|within|buffer|perimeter)\b[^.;\d]{0,30}$|\d\s?m\s?(?:x|×|by|to|and|[-–])\s?$",
    re.IGNORECASE,
)
_METERS_BEHIND_RE = re.compile(
    r"\s*(?:(?:x|×|by|to|and|[-–])\s?\d+(?:[.,]\d+)?\s?m\b|(?:in\s+)?(?:length|width|height|depth|diameter|wide|high|deep|"
    r"long|tall|thick|above|below|from\s+the)\b)",
    re.IGNORECASE,
)
_INCHES_BEHIND_RE = re.compile(
    r"\s*(?:x|×|by|or\s+\d+\s*[mc]m)\s*\b|"
    r"\s*(?:[\w-]+\s+){0,2}(?:pipes?|pipelines?|hole|casing|liners?|lines?|tubing|valves?|vents?|headers?|completion|"
    r"diameter|wide|high|thick|deep|long|tall|steel|bolts?|boards?|screens?|monitors?|margins?|discs?|labels?|cable|rail)\b",
    re.IGNORECASE,
)
_INCHES_BEFORE_RE = re.compile(
    r"(?:\d[\"”]\s*(?:x|×|by|to|or)\s*|\b(?:diameter|width|height|thickness|depth|size|margins?)\s+(?:is|of|:)?\s*)$",
    re.IGNORECASE,
)
_MAP_SCALE_RE = re.compile(r"1\s?:\s?[1-9]\d{0,2}(?:[,. ]?\d00|00)(?:[,. ]?000)?")
#: Tables that became text have the currency and the number in cells of their own
_CELL_RE = re.compile(rf"(?:^|\s)(?:[A-Z]{{1,2}})?[{_SYMBOL_CLASS}]\s*$")
_PAREN_BETWEEN_RE = re.compile(
    r"\s*[,-]?\s*[(\[]\s*(?:(?:in\s+(?:worten|words)|en\s+letras?|por\s+extenso|say)\s*:?\s*)?", re.IGNORECASE
)
_TIME_UNIT_RE = re.compile(
    r"[\s\)-]*(?:(?:calendar|business|working|trading|consecutive)\s+)?(?:seconds?|minutes?|hours?|days?|weeks?|months?|"
    r"quarters?|years?|tag(?:en?)?|wochen?|monat(?:en?)?|jahr(?:en?)?|stunden?|minuten?|días?|dias?|mes(?:es)?|años?|anos?|"
    r"semanas?|horas?|minutos?|people|persons|pages|copies|units|shares)(?!\w)",
    re.IGNORECASE,
)


_HEADING_RE = re.compile(r"\d{1,2}\.\d{1,2}\.\s+[^\W\d_]")
_MISSPELT_SUM_RE = re.compile(r"\s{0,2}[(\[][^()\[\]\d]{3,120}\s(?:and|e|y|und|mil|thousand)\s+")


def _is_sum(written: str) -> bool:
    """Written like money, "117,000,000" or "25.50", and not like the number of a section."""
    return bool(re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d\d)?|\d+[.,]\d\d", written))


def _same(first: Decimal, second: Decimal) -> bool:
    """Equal, or equal as far as both are written: "33 1/3 percent (33.33%)"."""
    if first == second:
        return True
    places = min(-first.as_tuple().exponent, -second.as_tuple().exponent)
    if places < 2:
        return False
    return abs(first - second) <= Decimal(1).scaleb(-places)


@lru_cache(maxsize=4)
def read_quantities(text: str, language: str = "en", region: str | None = None) -> tuple[Quantity, ...]:
    """
    Find sums of money, percentages, ratios and measures.
    :param text: text
    :param language: "en", "de", "es" or "pt"
    :param region: country of the text, such as "MX". It settles what "$" and "1.500" mean
    :return: everything in order. The last few texts are remembered, so that asking for money, then for percentages,
        reads a text once.
    """
    return tuple(QuantityReader(text, language, region).read())


__all__ = [
    "ASSUMED",
    "DEFINED",
    "MEASURES",
    "MONEY",
    "PERCENT",
    "PERCENT_UNITS",
    "RATIO",
    "REGION",
    "STATED",
    "Quantity",
    "QuantityReader",
    "read_quantities",
]
