"""Spanish numbers in digits and in words, for the dates and durations. Amounts and money: ``common/numbers``.

"treinta y uno", "un millón quinientos mil", "dos mil millones" (2 * 10^9: Spanish has the long scale, where "billón" is
10^12). A figure which is repeated in brackets is one number: "treinta (30)". The separators are those of the region:
"1.500,50" in Spain and most of South America, "1,500.50" in Mexico and its neighbours.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, localcontext

import regex as re

DEFAULT_REGION = "ES"

POINT_DECIMAL_REGIONS = frozenset(["MX", "GT", "HN", "NI", "SV", "PA", "DO", "PR", "US", "CU", "PE"])


def normalize_region(region: str | None) -> str:
    """Return the ISO code of the region in capitals; no region means Spain."""
    return (region or DEFAULT_REGION).upper()


# --- numbers in words ---------------------------------------------------------------------

_UNITS = {
    "un": 1,
    "uno": 1,
    "una": 1,
    "ún": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
}
_TEENS = {
    "diez": 10,
    "once": 11,
    "doce": 12,
    "trece": 13,
    "catorce": 14,
    "quince": 15,
    "dieciseis": 16,
    "diecisiete": 17,
    "dieciocho": 18,
    "diecinueve": 19,
    "veinte": 20,
    "veintiuno": 21,
    "veintiun": 21,
    "veintiuna": 21,
    "veintidos": 22,
    "veintitres": 23,
    "veinticuatro": 24,
    "veinticinco": 25,
    "veintiseis": 26,
    "veintisiete": 27,
    "veintiocho": 28,
    "veintinueve": 29,
}
_TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_HUNDREDS = {
    "cien": 100,
    "ciento": 100,
    "doscientos": 200,
    "trescientos": 300,
    "cuatrocientos": 400,
    "quinientos": 500,
    "seiscientos": 600,
    "setecientos": 700,
    "ochocientos": 800,
    "novecientos": 900,
}
_WORD_VALUES = {
    **_UNITS,
    **_TEENS,
    **_TENS,
    **_HUNDREDS,
    **{word[:-2] + "as": value for word, value in _HUNDREDS.items() if word.endswith("os")},
}
_MULTIPLIERS = {
    "mil": 10**3,
    "millon": 10**6,
    "millones": 10**6,
    "mill.": 10**6,
    "m": 10**6,
    "mm": 10**6,
    "k": 10**3,
    "billon": 10**12,
    "billones": 10**12,
}
_ACCENTS = str.maketrans("áéíóú", "aeiou")


def _fold(word: str) -> str:
    return word.lower().translate(_ACCENTS)


def _words_ptn(words: dict[str, int]) -> str:
    accented = {"e": "[eé]", "o": "[oó]", "u": "[uú]"}
    forms = []
    for word in sorted(words, key=len, reverse=True):
        # the accent falls on the last vowel: veintidós, dieciséis, veintiún
        if word.startswith(("dieci", "veinti")):
            last = max(word.rfind(vowel) for vowel in accented)
            word = word[:last] + accented[word[last]] + word[last + 1 :]
        elif word.endswith("cientos") or word == "quinientos":
            word = word[:-2] + "[oa]s"
        forms.append(word)
    return "|".join(dict.fromkeys(forms))


_UNIT_PTN = rf"(?:{_words_ptn(_UNITS)})"
_BELOW_100_PTN = (
    rf"(?:(?:{_words_ptn(_TENS)}|veinte|diez)\s++y\s++{_UNIT_PTN}(?!\w)"
    rf"|(?:{_words_ptn(_TEENS)}|{_words_ptn(_TENS)}|{_UNIT_PTN})(?!\w))"
)
_BELOW_1000_PTN = rf"(?:(?:{_words_ptn(_HUNDREDS)})(?!\w)(?:\s++{_BELOW_100_PTN})?|{_BELOW_100_PTN})"
_BELOW_MILLION_PTN = rf"(?:(?:{_BELOW_1000_PTN}\s++)?mil(?!\w)(?:\s++{_BELOW_1000_PTN})?|{_BELOW_1000_PTN})"
_MILLION_PTN = r"mill[oó]n(?:es)?(?!\w)"
_BILLION_PTN = r"bill[oó]n(?:es)?(?!\w)"
_BELOW_BILLION_PTN = (
    rf"(?:{_BELOW_MILLION_PTN}(?:\s++{_MILLION_PTN}(?:\s++(?:y\s++)?{_BELOW_MILLION_PTN}(?!\s++{_MILLION_PTN}))?)?)"
)
#: a whole number in words
WORD_NUMBER_PTN = rf"(?:{_BELOW_BILLION_PTN}(?:\s++{_BILLION_PTN}(?:\s++{_BELOW_BILLION_PTN})?)?)"

_WORD_RE = re.compile(r"\w+")


def parse_number_words(words: str) -> int:
    """Return the value of a whole number in words which matches :data:`WORD_NUMBER_PTN`; other words raise a ValueError."""
    total = group = 0
    for word in _WORD_RE.findall(_fold(words)):
        if word == "mil":
            group = max(group, 1) * 1000
        elif word in _MULTIPLIERS:
            multiplier = _MULTIPLIERS[word]
            if multiplier > 10**6:
                total = (total + group) * multiplier
            else:
                total += max(group, 1) * multiplier
            group = 0
        elif word != "y":
            if word not in _WORD_VALUES:
                raise ValueError(f"Not a number in words: {words!r}")
            group += _WORD_VALUES[word]
    return total + group


# --- numbers in digits --------------------------------------------------------------------

_SPACES = " \u00a0\u2009\u202f"
_SPACED_GROUPS_PTN = rf"\d{{1,3}}(?:[{_SPACES}]\d{{3}})+(?!\d)(?:[.,]\d+(?![.,]?\d))?"
_DIGITS_PTN = (
    rf"\d{{1,3}}(?:['’´]\d{{3}})+(?:[.,]\d{{3}})*(?:[.,]\d{{1,2}})?(?!\d)|{_SPACED_GROUPS_PTN}|\d+(?:[.,]\d+)*"
)
_GROUPS_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})+")


def _parse_digits(
    number: str, region: str | None = None, money: bool = False, foreign_decimals: bool = True
) -> Decimal | None:
    """
    Return the value of a number in digits, or None when the separators make no sense ("1.2.10").

    :param region: decides how to read a lone separator: "1.500" is 1500 in Spain and 1.5 in Mexico
    :param money: a lone separator with three digits behind it separates thousands
    :param foreign_decimals: accept "5.5" in Spain and "5,5" in Mexico, which might be section numbers
    """
    if re.search(r"['’´]", number):
        # "1'500.000,50" and "1'500,000.50": an apostrophe marks the millions, so three digits are a group
        # unless both other separators follow, as in "27'000,507.024"
        number = re.sub(r"['’´]", "", number)
        if len({char for char in number if char in ".,"}) == 2:
            whole, _, fraction = number.rpartition(max(".", ",", key=number.rfind))
            return Decimal(re.sub(r"[.,]", "", whole) + f".{fraction}")
        return Decimal(re.sub(r"[.,](?=\d{3}(?!\d))", "", number).replace(",", "."))
    number = re.sub(rf"[{_SPACES}]", "", number)
    decimal_separator = "." if normalize_region(region) in POINT_DECIMAL_REGIONS else ","
    whole, fraction = number, ""
    separators = [char for char in number if char in ".,"]
    if len(set(separators)) == 2:
        whole, _, fraction = number.rpartition(separators[-1])
        if separators[-1] in whole or not _GROUPS_RE.fullmatch(whole):
            return None
    elif len(separators) > 1:
        if not _GROUPS_RE.fullmatch(number):
            return None
    elif separators:
        separator = separators[0]
        grouped = bool(_GROUPS_RE.fullmatch(number)) and number[0] != "0"
        if not (grouped and (money or separator != decimal_separator)):
            if separator != decimal_separator and not foreign_decimals:
                return None
            whole, _, fraction = number.partition(separator)
    return Decimal(re.sub(r"[.,]", "", whole) + (f".{fraction}" if fraction else ""))


# --- quantities ---------------------------------------------------------------------------

# Currency marks which may touch the first digit: "USD500", "S/1,500.00"
_ISO_CODES = "EUR|USD|GBP|JPY|CHF|MXN|ARS|CLP|COP|PEN|UYU|DOP|CUP|GTQ|HNL|NIO|CRC|PAB|PYG|BOB|VES|VEF|BRL|CAD|AUD|CNY|SEK|NOK|DKK|CLF"
_GLUED_MARKS = rf"(?:{_ISO_CODES}|UF|U\.F\.|UTM|S/\.?|Bs\.?|Gs\.?|B/\.?|\$U|U\$[SD]|Q|L)"
_WORD_FRACTION_PTN = rf"\s++(?:(?:coma|punto)\s++(?:cero\s++)*{_BELOW_1000_PTN}|con\s++(?:cero\s++)*{_BELOW_1000_PTN}(?=\s++por\s++cien))"

_CORE_PTN = (
    rf"(?:(?P<half_million>medio\s++mill[oó]n)(?!\w)"
    rf"|(?P<words>{WORD_NUMBER_PTN}|cero(?!\w)|{_MILLION_PTN}(?=\s++y\s++medi))(?P<word_fraction>{_WORD_FRACTION_PTN})?"
    rf"|(?P<digits>{_DIGITS_PTN})"
    r"(?P<multipliers>(?:\s++(?:mil|mill[oó]n(?:es)?|bill[oó]n(?:es)?)(?!\w)){1,2}"
    r"|\s?(?:mill\.|(?-i:MM?|k)(?=\s?(?:€|\$|US\$|EUR|USD|de\s))))?)"
    r"(?P<half>\s++y\s++medi[oa](?!\w))?"
)
_QUANTITY_RE = re.compile(rf"(?:(?<![\w.,])|(?<=(?<!\w)(?-i:{_GLUED_MARKS}))(?=\d)){_CORE_PTN}", re.IGNORECASE)
_BRACKET_RE = re.compile(rf"\s*+[(\[]\s*+{_CORE_PTN}\s*+(?:(?:€|%|euros?|pesos?)\s*+)?[)\]]", re.IGNORECASE)


@dataclass(slots=True, frozen=True)
class Quantity:
    """A number in the text; `in_words` tells how it is written."""

    start: int
    end: int
    value: Decimal
    in_words: bool
    is_article: bool = False  # a lone "un" or "una"


def _get_value(match: re.Match, region: str, money: bool, foreign_decimals: bool) -> Decimal | None:
    if match.group("half_million"):
        return Decimal(500_000)
    last_multiplier = 1
    if words := match.group("words"):
        value = Decimal(0) if words.lower() == "cero" else Decimal(parse_number_words(words))
        if fraction := match.group("word_fraction"):
            _, *fraction_words = _WORD_RE.findall(fraction.lower())
            zeros = sum(word == "cero" for word in fraction_words)
            value += Decimal(f"0.{'0' * zeros}{parse_number_words(' '.join(fraction_words[zeros:]))}")
        last_multiplier = _MULTIPLIERS.get(_fold(words.split()[-1]), 1)
    else:
        multipliers = (match.group("multipliers") or "").split()
        digits = _parse_digits(match.group("digits"), region, money and not multipliers, foreign_decimals)
        if digits is None:
            return None
        value = digits
        with localcontext() as context:
            context.prec = len(match.group("digits")) + 28
            for multiplier in multipliers:
                last_multiplier = _MULTIPLIERS[_fold(multiplier)]
                value *= last_multiplier
    if match.group("half"):
        value += Decimal(last_multiplier) / 2
    return value


def iter_quantities(
    text: str, region: str | None = None, money: bool = False, foreign_decimals: bool = True
) -> Iterator[Quantity]:
    """Yield the numbers of a text in digits or words; "treinta (30)" is one number."""
    region = normalize_region(region)
    position = 0
    while match := _QUANTITY_RE.search(text, position):
        position = match.end()
        value = _get_value(match, region, money, foreign_decimals)
        if value is None:
            continue
        in_words = match.group("digits") is None
        end = match.end()
        bracket = _BRACKET_RE.match(text, end)
        if bracket and (bracket.group("digits") is None) != in_words:
            repeated = _get_value(bracket, region, money, True)
            if repeated is not None:
                # what stands between the brackets may have a unit of its own: "tres (3 %)" is for the callers
                position = end = bracket.end()
                value = value if in_words else repeated
        yield Quantity(
            match.start(),
            end,
            value,
            in_words,
            end == match.end() and match.group().lower() in ("un", "una", "uno", "ún"),
        )


def repeats_value(text: str, end: int, value: Decimal, region: str | None = None) -> int:
    """Return the end of a repetition of `value` in brackets after `end`, as in "treinta días (30)", or `end`."""
    bracket = _BRACKET_RE.match(text, end)
    if bracket and _get_value(bracket, normalize_region(region), True, True) == value:
        return bracket.end()
    return end


def round_value(value: Decimal, float_digits: int | None) -> Decimal:
    """Round to `float_digits` decimals without losing digits of long numbers; 0 or None means no rounding."""
    if not float_digits or -value.as_tuple().exponent <= float_digits:
        return value
    with localcontext() as context:
        context.prec = max(context.prec, len(value.as_tuple().digits) + float_digits)
        return round(value, float_digits)
