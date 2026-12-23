"""The number grammar of the Portuguese dates and durations. Amounts and money: ``common/numbers``.

Read are

- digits as written in Portuguese, ``1.234,56`` or ``1 234,56``, and the unmistakable English forms ``10.5`` and
  ``1,234.56`` which contracts in foreign currency use;
- cardinals in words with Brazilian and European spellings: ``cento e vinte e cinco``, ``dezesseis`` / ``dezasseis``,
  ``dois mil milhões``, ``um milhão e meio``, ``dois terços``, ``cinco vírgula cinco``;
- digits with a multiplier, ``2,5 milhões``, and numbers written twice, ``30 (trinta)``.

``bilhão`` is 10^9 (Brazil) and ``bilião`` 10^12 (Portugal, Angola, Mozambique): the spelling decides, so there is no
``region`` argument here.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from decimal import Decimal, InvalidOperation
from typing import Final

import regex as re

# --- vocabulary ---------------------------------------------------------------------------------------------------------

_UNITS: Final = {
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "três": 3,
    "tres": 3,  # OCR often drops the accents
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
}

_TEENS: Final = {
    "dez": 10,
    "onze": 11,
    "doze": 12,
    "treze": 13,
    "catorze": 14,
    "quatorze": 14,
    "quinze": 15,
    "dezesseis": 16,
    "dezasseis": 16,  # European spelling, like the two below
    "dezessete": 17,
    "dezassete": 17,
    "dezoito": 18,
    "dezenove": 19,
    "dezanove": 19,
}

_TENS: Final = {
    "vinte": 20,
    "trinta": 30,
    "quarenta": 40,
    # "cinqüenta" is the Brazilian spelling from before the 1990 orthographic agreement, "cincoenta" an older variant
    "cinquenta": 50,
    "cinqüenta": 50,
    "cincoenta": 50,
    "sessenta": 60,
    "setenta": 70,
    "oitenta": 80,
    "noventa": 90,
}

_HUNDREDS: Final = {
    "cem": 100,
    "cento": 100,
    "duzentos": 200,
    "duzentas": 200,
    "trezentos": 300,
    "trezentas": 300,
    "quatrocentos": 400,
    "quatrocentas": 400,
    "quinhentos": 500,
    "quinhentas": 500,
    "seiscentos": 600,
    "seiscentas": 600,
    "setecentos": 700,
    "setecentas": 700,
    "oitocentos": 800,
    "oitocentas": 800,
    "novecentos": 900,
    "novecentas": 900,
}

# The spelling tells the scale: Brazil counts bilhão = 10^9, trilhão = 10^12, Portugal and Portuguese-speaking Africa
# "mil milhões" = 10^9, bilião = 10^12, trilião = 10^18.
_SCALES: Final = {
    "milhão": 10**6,
    "milhao": 10**6,
    "milhões": 10**6,
    "milhoes": 10**6,
    "bilhão": 10**9,
    "bilhao": 10**9,
    "bilhões": 10**9,
    "bilhoes": 10**9,
    "trilhão": 10**12,
    "trilhao": 10**12,
    "trilhões": 10**12,
    "trilhoes": 10**12,
    "bilião": 10**12,
    "biliao": 10**12,
    "biliões": 10**12,
    "bilioes": 10**12,
    "trilião": 10**18,
    "triliao": 10**18,
    "triliões": 10**18,
    "trilioes": 10**18,
}

_PARTS: Final = {
    "terço": Decimal(1) / 3,
    "terco": Decimal(1) / 3,
    "terços": Decimal(1) / 3,
    "tercos": Decimal(1) / 3,
    "quarto": Decimal("0.25"),
    "quartos": Decimal("0.25"),
    "quinto": Decimal("0.2"),
    "quintos": Decimal("0.2"),
    "décimo": Decimal("0.1"),
    "décimos": Decimal("0.1"),
    "centésimo": Decimal("0.01"),
    "centésimos": Decimal("0.01"),
    "milésimo": Decimal("0.001"),
    "milésimos": Decimal("0.001"),
}
_DECIMAL_PARTS: Final = ("décimo", "centésimo", "milésimo")

# --- patterns -----------------------------------------------------------------------------------------------------------


def _any_of(*vocabularies: dict[str, int] | dict[str, Decimal]) -> str:
    words = sorted({word for vocabulary in vocabularies for word in vocabulary}, key=len, reverse=True)
    return f"(?:{'|'.join(words)})(?!\\w)"


_AND = r"[\s-]+(?:e[\s-]+)?"
_BELOW_100 = rf"(?:{_any_of(_TENS)}(?:{_AND}{_any_of(_UNITS)})?|{_any_of(_TEENS, _UNITS)})"
_BELOW_1000_DEFINITION = rf"(?:{_any_of(_HUNDREDS)}(?:{_AND}{_BELOW_100})?|{_BELOW_100})"
# The patterns are long and used many times over: define them once, and call them by name.
_BELOW_1000 = "(?&_below_1000)"
_BELOW_MILLION = "(?&_below_million)"
_CARDINAL = "(?&_cardinal)"
# "mil, dois mil" are two numbers: what follows the thousands has no scale of its own
_NO_SCALE = rf"(?!\s+(?:mil(?!\w)|{_any_of(_SCALES)}))"
_BELOW_MILLION_DEFINITION = (
    rf"(?:(?:{_BELOW_1000}\s+)?mil(?!\w)(?:\s*,?{_AND}(?>{_BELOW_1000}){_NO_SCALE})?|{_BELOW_1000})"
)
_SCALE = _any_of(_SCALES)
_HALF = r"\s+e\s+mei[oa](?!\w)"


def _words_for(scale: int) -> str:
    return _any_of({word: value for word, value in _SCALES.items() if value == scale})


def _cardinal() -> str:
    """Scales come in falling order: "um milhão, dois milhões" are two numbers."""
    scales = sorted(set(_SCALES.values()), reverse=True)
    then = rf"\s*,?{_AND}"
    count = rf"(?:{_BELOW_1000}{_HALF}|{_BELOW_MILLION}|mei[oa])\s+"  # "dois mil milhões", "um e meio milhão"
    scaled = []
    for i, scale in enumerate(scales):
        smaller = "".join(rf"(?:{then}{count}{_words_for(lower)})?+" for lower in scales[i + 1 :])
        scaled.append(rf"{_words_for(scale)}{smaller}(?:{_HALF}|{then}(?>{_BELOW_MILLION}){_NO_SCALE})?")
    return rf"(?:{count}(?:{'|'.join(scaled)})|{_BELOW_MILLION}|zero(?!\w))"


_CARDINAL_DEFINITION = _cardinal()
_FRACTION = (
    # "dois terços", "cinco inteiros e vinte e cinco centésimos", "dois vírgula cinco"
    rf"{_BELOW_1000}(?:\s+inteir[oa]s?\s+e\s+{_BELOW_1000})?\s+{_any_of(_PARTS)}"
    rf"|(?:{_BELOW_1000}|zero)\s+v[íi]rgula(?:\s+zero)*+(?:\s+{_BELOW_1000})?"
)
# Most words don't start a number: one look ahead spares trying all of the patterns above.
_STARTS_NUMBER = rf"(?=[ucdqstonvmz])(?={_any_of(_HUNDREDS, _TENS, _TEENS, _UNITS)}|mil(?!\w)|mei[oa](?!\w)|zero(?!\w))"
_WORD_NUMBER_DEFINITION = rf"(?:{_FRACTION}|{_CARDINAL})"

#: A number in words. It follows the way numbers are built, so "dez e quinze" are two of them. Patterns with it need
#: :func:`compile_with_numbers`.
WORD_NUMBER_PTN: Final = rf"(?<!\w){_STARTS_NUMBER}(?&_word_number)"

#: A number in digits: 1.234,56 or 1 234,56 or 1234,56, and the forms 10.5 and 1,234.56 taken over from English.
NUM_PTN: Final = (
    r"(?:\d{1,3}(?:\.\d{3})++(?:,\d++)?|\d{1,3}(?:[ \u00a0\u202f]\d{3})++(?!\d)(?:,\d++)?"
    r"|\d{1,3}(?:,\d{3})++\.\d{1,2}(?!\d)|\d++(?:,\d++|\.\d{1,2}(?![\d.]))?)"
)

_MULTIPLIER = rf"(?:mil\s+milh(?:ões|oes)(?!\w)|mil(?!\w)|{_SCALE})"
_DIGITS = rf"(?<![\w.,/])(?:{NUM_PTN})(?!\d|[/.]\d)(?:\s+{_MULTIPLIER}(?:{_HALF})?)?"
#: A quantity in front of a unit or a currency, in digits, in words or in both: "5 milhões", "trinta", "30 (trinta)".
#: Patterns with it need :func:`compile_with_numbers`.
QUANTITY_PTN: Final = rf"(?:{_DIGITS}(?:\s*\(\s*{WORD_NUMBER_PTN}\s*\))?|{WORD_NUMBER_PTN}(?:\s*\(\s*{NUM_PTN}\s*\))?)"

_DEFINITIONS = "".join(
    f"(?P<{name}>{pattern})"
    for name, pattern in (
        ("_below_1000", _BELOW_1000_DEFINITION),
        ("_below_million", _BELOW_MILLION_DEFINITION),
        ("_cardinal", _CARDINAL_DEFINITION),
        ("_word_number", _WORD_NUMBER_DEFINITION),
    )
)


def compile_with_numbers(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """Compile a pattern which contains :data:`WORD_NUMBER_PTN` or :data:`QUANTITY_PTN`. It ignores the case."""
    return re.compile(f"(?(DEFINE){_DEFINITIONS}){pattern}", re.IGNORECASE | re.UNICODE | flags)


_FLAGS = re.IGNORECASE | re.UNICODE
_QUANTITY_IN_DIGITS_RE = re.compile(
    rf"(?P<number>{NUM_PTN})(?:\s+(?P<multiplier>{_MULTIPLIER})(?P<half>{_HALF})?)?", _FLAGS
)
_AMOUNT_RE = compile_with_numbers(
    rf"(?P<written>{_DIGITS}|{WORD_NUMBER_PTN})(?P<again>\s*\(\s*(?:{WORD_NUMBER_PTN}|{NUM_PTN})\s*\))?"
)
_TOKEN_RE = re.compile(r"\w+")
# Alone these are an article ("um contrato"), or a part of "por cento".
_NOT_AMOUNTS_ALONE: Final = frozenset({"um", "uma", "cento"})


# --- numbers ------------------------------------------------------------------------------------------------------------


def _parse_digits(raw: str) -> Decimal:
    """Convert a number matched by :data:`NUM_PTN`."""
    digits = re.sub(r"\s", "", raw)
    if re.fullmatch(r"\d++\.\d{1,2}|\d{1,3}(?:,\d{3})++\.\d{1,2}", digits):
        return Decimal(digits.replace(",", ""))
    return Decimal(digits.replace(".", "").replace(",", "."))


def text_to_number(text: str | None) -> Decimal | None:
    """
    Convert a Portuguese number in words, from "zero" to "novecentos triliões".

    Returns None for anything which isn't exactly one number: "dez e quinze" are two.
    """
    tokens = [token for token in _TOKEN_RE.findall((text or "").lower()) if token != "e"]
    if not tokens:
        return None
    if tokens == ["zero"]:
        return Decimal(0)
    if "vírgula" in tokens or "virgula" in tokens:
        return _parse_spoken_decimal(tokens)
    if tokens[-1] in _PARTS:
        return _parse_parts(tokens)
    return _parse_cardinal(tokens)


def _parse_spoken_decimal(tokens: list[str]) -> Decimal | None:
    """ "cinco vírgula zero cinco": 5.05"""
    comma = next(i for i, token in enumerate(tokens) if token in {"vírgula", "virgula"})
    whole = Decimal(0) if tokens[:comma] == ["zero"] else _parse_cardinal(tokens[:comma])
    decimals = tokens[comma + 1 :]
    zeros = 0
    while zeros < len(decimals) and decimals[zeros] == "zero":
        zeros += 1
    rest = _parse_cardinal(decimals[zeros:]) if decimals[zeros:] else Decimal(0)
    if whole is None or rest is None or not decimals:
        return None
    return whole + Decimal(f"0.{'0' * zeros}{rest}")


def _parse_parts(tokens: list[str]) -> Decimal | None:
    """ "dois terços", "cinco inteiros e vinte e cinco centésimos"; "o quarto dia" isn't a number."""
    part = _PARTS[tokens[-1]]
    whole: Decimal | None = Decimal(0)
    numerator = tokens[:-1]
    for i, token in enumerate(numerator):
        if token.startswith("inteir"):
            whole, numerator = _parse_cardinal(numerator[:i]), numerator[i + 1 :]
            break
    count = _parse_cardinal(numerator)
    return None if whole is None or count is None else whole + count * part


def _parse_cardinal(tokens: list[str]) -> Decimal | None:
    total = Decimal(0)  # of the scales read so far
    thousands = Decimal(0)
    current = Decimal(0)  # below a thousand
    last_scale = Decimal(10) ** 27
    unit = Decimal(1)  # what "e meio" is half of
    for i, token in enumerate(tokens):
        if token in _SCALES:
            scale = Decimal(_SCALES[token])
            counted = thousands + current
            if scale >= last_scale or not (counted or i == 0):
                return None
            total += (counted or 1) * scale
            thousands = current = Decimal(0)
            last_scale = unit = scale
        elif token == "mil":
            if thousands:
                return None
            thousands = (current or 1) * Decimal(1000)
            current = Decimal(0)
            unit = Decimal(1000)
        elif token in {"meio", "meia"}:
            if i == len(tokens) - 1:
                return total + thousands + current + unit / 2 if i else unit / 2
            if tokens[i + 1] not in _SCALES:
                return None
            current += Decimal("0.5")
        elif token in _HUNDREDS:
            if current:
                return None
            current = Decimal(_HUNDREDS[token])
            unit = Decimal(1)
        elif token in _TENS or token in _TEENS:
            if current % 100:
                return None
            current += _TENS.get(token) or _TEENS[token]
            unit = Decimal(1)
        elif token in _UNITS:
            if current % 10 or current % 100 == 10:
                return None
            current += _UNITS[token]
            unit = Decimal(1)
        else:
            return None
    return total + thousands + current


def parse_quantity(raw: str) -> Decimal | None:
    """Convert text matched by :data:`QUANTITY_PTN` to a number. A repetition in brackets is left out."""
    written = raw.split("(")[0].strip()
    match = _QUANTITY_IN_DIGITS_RE.fullmatch(written)
    if match is None:
        return text_to_number(written)
    number = _parse_digits(match["number"])
    if not match["multiplier"]:
        return number  # as written: a multiplication would round a very long number
    multiplier = text_to_number(match["multiplier"])
    return (number + Decimal("0.5") if match["half"] else number) * multiplier


def round_amount(amount: Decimal, float_digits: int) -> Decimal:
    """Round ``amount``, leaving numbers too long for the decimal context as they are."""
    try:
        return round(amount, float_digits)
    except InvalidOperation:
        return amount
