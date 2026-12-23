"""Amount extraction for English.

This module implements basic amount extraction functionality in English.

This module supports converting:
- numbers with comma delimiter: "25,000.00", "123,456,000"
- written numbers: "Seven Hundred Eighty"
- mixed written numbers: "5 million" or "2.55 BILLION"
- written ordinal numbers: "twenty-fifth"
- fractions (non written): "1/33", "25/100"; where 1 < numerator < 99; 1 < denominator < 999
- fraction No/100 wil be treated as 00/100
- written numbers and fractions: "twenty one AND 5/100"
- written fractions: "one-third", "three tenths", "ten ninety-ninths", "twenty AND one-hundredths",
  "2 hundred and one-thousandth";
   where 1 < numerator < 99 and 2 < denominator < 99 and numerator < denominator;
   or 1 < numerator < 99 and denominator == 100, i.e. 1/99 - 99/100;
   or 1 < numerator < 99 and denominator == 1000, i.e. 1/1000 - 99/1000;
- floats starting with "." (dot): ".5 million"
- "dozen": "twenty-two DOZEN"
- "half": "Six and a HALF Billion", "two and a half"
- "quarter": "five and one-quarter", "5 and one-quarter", "three-quartes"
- multiple numbers: "$25,400, 1 million people and 3.5 tons"

Avoids:
- skip: "5.3.1.", "1/1/2010"
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# pylint: disable=bare-except

import string
from collections.abc import Generator
from decimal import Decimal, DecimalTuple, InvalidOperation

import nltk
import regex as re
from num2words import num2words

from lexnlp.extract.common.annotations.amount_annotation import AmountAnnotation
from lexnlp.extract.common.pattern_limits import MAX_NUMBER_WORDS
from lexnlp.utils.amount_delimiting import infer_delimiters
from lexnlp.utils.nltk_models import chunk_phrases, pos_tag

# Define small numbers


SMALL_NUMBERS: list[int] = [*range(0, 21, 1), *range(30, 100, 10)]
SMALL_NUMBERS_MAP = {num2words(n): n for n in SMALL_NUMBERS}
SMALL_NUMBERS_MAP.update({num2words(n, ordinal=True): n for n in SMALL_NUMBERS})
SMALL_NUMBERS_MAP.update({num2words(n, ordinal=True) + "s": n for n in SMALL_NUMBERS[3:20]})
SMALL_NUMBERS_MAP.update({num2words(n).replace("y", "ieths"): n for n in SMALL_NUMBERS[20:]})
MAGNITUDE_MAP: dict[str, int] = {
    "k": 1000,
    "thousand": 1000,
    "thousandth": 1000,
    "thousandths": 1000,
    "m": 1000000,
    "mm": 1000000,
    "million": 1000000,
    "b": 1000000000,
    "bn": 1000000000,
    "bil": 1000000000,
    "billion": 1000000000,
    "tn": 1000000000000,
    "trill": 1000000000000,
    "trillion": 1000000000000,
}

# Abbreviated magnitudes only make sense right after digits ("5 mm"); on their
# own they are ordinary words or units.
MAGNITUDE_ABBREVIATIONS: list[str] = ["k", "m", "mm", "b", "bn", "bil", "tn", "trill"]

small_numbers = list(SMALL_NUMBERS_MAP.keys())
small_numbers.sort(key=len, reverse=True)
big_numbers = list(MAGNITUDE_MAP.keys())
big_numbers.sort(key=len, reverse=True)


CURRENCY_SYMBOL_MAP = {
    "$": "USD",
    "€": "EUR",
    "¥": "JPY",
    "£": "GBP",
    "₠": "EUR",
    "₨": "INR",
    "₹": "INR",
    "₺": "TRY",
    "元": "CNY",
    "₽": "RUB",
    # "¢": None,
    "₩": "KRW",
}
CURRENCY_PREFIX_MAP = {
    "chf": "CHF",
    "rmb": "CNY",
    "us$": "USD",
    "u.s.$": "USD",
    "a$": "AUD",
    "au$": "AUD",
    "c$": "CAD",
    "ca$": "CAD",
    "hk$": "HKD",
    "nz$": "NZD",
    "s$": "SGD",
    "r$": "BRL",
    "rs": "INR",
    "rs.": "INR",
}
allowed_prev_units = list(CURRENCY_SYMBOL_MAP) + list(CURRENCY_PREFIX_MAP)

fraction_smb_to_value = {
    "½": 1.0 / 2,
    "⅓": 1.0 / 3,
    "⅔": 2.0 / 3,
    "¼": 1.0 / 4,
    "¾": 3.0 / 4,
    "⅕": 1.0 / 5,
    "⅖": 2.0 / 5,
    "⅗": 3.0 / 5,
    "⅘": 4.0 / 5,
    "⅙": 1.0 / 6,
    "⅚": 5.0 / 6,
    "⅐": 1.0 / 7,
    "⅛": 1.0 / 8,
    "⅜": 3.0 / 8,
    "⅝": 5.0 / 8,
    "⅞": 7.0 / 8,
    "⅑": 1.0 / 9,
    "⅒": 1.0 / 10,
}
fraction_smb_to_string = {k: str(fraction_smb_to_value[k])[1:] for k in fraction_smb_to_value}

fraction_symbols = "".join(fraction_smb_to_value)
FRACTION_TAIL = rf"\s{{0,2}}[{fraction_symbols}]"
# Matches whole numbers without a symbol too, so that a long number is read once and not from each of its digits.
FRACTION_SYMBOL_RE = re.compile(
    rf"(?P<whole>\d[\d,]*+)(?:\s{{0,2}}(?P<symbol>[{fraction_symbols}]))?+|\s{{0,2}}(?P<symbol>[{fraction_symbols}])"
)

_CARDINALS = "|".join(sorted((num2words(n) for n in SMALL_NUMBERS), key=len, reverse=True))
_FRACTION_DENOMINATORS = "|".join(
    sorted(
        [*(f"{num2words(n, ordinal=True)}s?" for n in SMALL_NUMBERS[3:]), "hundredths?", "thousandths?"],
        key=len,
        reverse=True,
    )
)
_FULL_MAGNITUDES = "|".join(m for m in big_numbers if m not in MAGNITUDE_ABBREVIATIONS)
_NUMBER_WORDS = rf"(?:{'|'.join(small_numbers)}|{_FULL_MAGNITUDES}|hundred(?:ths?)?|dozen|quarters?)"
_DIGIT_FRACTION = r"(?:no|\d{1,2})/\d{1,3}(?![\d/])"
_HALF = r"(?:a|one)[\s-]+half"
# What may follow "and" to complete a mixed number: "and 5/100", "and a half", "and one-third"
_FRACTION_START = (
    rf"(?:{_DIGIT_FRACTION}|{_HALF}\b|(?:one|two|three)[\s-]+quarters?\b|"
    rf"(?:(?:{_CARDINALS})[\s-]+){{1,2}}(?:{_FRACTION_DENOMINATORS})\b)"
)
# "and" joins two parts of one number only after a hundred/thousand/... or before a fraction.
# Otherwise it separates two numbers ("$1,000 and $2,000", "first and second").
_NUMBER_AND = (
    rf"(?:(?<=(?:hundred|dozen|{_FULL_MAGNITUDES})[\s-]*)and(?=[\s-]+{_NUMBER_WORDS})|"
    rf"(?:and|&)(?=[\s-]+{_FRACTION_START}))"
)
# The digits are atomic, so that "2.5xyz" is never cut down to "2" and dates such as "1/1/2010" stay whole.
_DIGITS = rf"(?>(?:\.?\d+(?:[.,'/]\d+)*(?:\s+\d{{1,2}}/\d{{1,3}}(?![\d/]))?(?:{FRACTION_TAIL})?|[{fraction_symbols}]))"
_DIGIT_MAGNITUDES = rf"(?:{'|'.join(big_numbers)})(?![^\W\d_])"
_WORD_TAIL = rf"(?:[\s-]*(?:{_NUMBER_AND}[\s-]+)?(?:{_HALF}|{_DIGIT_FRACTION}|{_NUMBER_WORDS})){{0,{MAX_NUMBER_WORDS}}}"

# A number without any boundary checks and without capturing groups. Extractors that look for
# "number + unit" embed this one, so that the unit can follow directly: "5km", "30-day".
NUM_CORE_PTN = (
    rf"(?:(?<!\w)(?<!\d[.,'/])(?<!\d\.\.){_DIGITS}(?:\s*{_DIGIT_MAGNITUDES})?{_WORD_TAIL}|"
    rf"(?<!\w)(?:{_HALF}|{_NUMBER_WORDS}){_WORD_TAIL})"
)
# The same number directly behind a currency, where no word boundary can be asked for: "USD5,000"
NUM_CORE_PREFIXED_PTN = rf"(?:{_DIGITS}(?:\s*{_DIGIT_MAGNITUDES})?{_WORD_TAIL}|{NUM_CORE_PTN})"
# A standalone number.
NUM_PTN = rf"{NUM_CORE_PTN}(?!\w)"

NUM_PTN_RE = re.compile(NUM_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

NON_WRIT_RE = re.compile(r"[\d\.]+")
ONLY_DIGITS_AND_DELIMITERS_RE = re.compile(r"[\d.,']+")
BIG_NUMBERS_RE = re.compile(rf"\b({'|'.join(big_numbers)})\b")
MIXED_WRIT_RE = re.compile(r"(^[\d\.,]*)(.+)", re.DOTALL)
ONLY_BIG_WRIT_RE = re.compile(r"^\s*(?:{}|hundred|dozen)".format("|".join(MAGNITUDE_MAP)))
NUM_FRACTION_RE = re.compile(r"(?:\band\s+)?(?<![\d/.,])(\bno|\d{1,2})/(\d{1,3})(?![\d/])")
HALF_RE = re.compile(r"(?:\band\s+)?\b(?:a|one)\s+half\b")
QUARTER_RE = re.compile(r"(?:\band\s+)?\b(one|two|three)\s+quarters?\b")
MAGNITUDE_START_RE = re.compile(rf"\s*({'|'.join(big_numbers)}|hundred|dozen)\b(.*)", re.DOTALL)
AND_RE = re.compile(r"\W*and\W*", re.IGNORECASE | re.MULTILINE | re.DOTALL)

FRACTION_PTN = (
    r"(?:(?:\W|^)"
    r"(?:one[\s-]+(?:{writ_ord_2_90}|hundredth|thousandth|(?:{writ_20_90})[\s-]+"
    r"(?:{writ_ord_1_9})))|"
    r"(?:(?:{writ_1_90}|[\s-]+){{1,{limit}}}[\s-]+(?:{writ_ord_3_90_pl}|hundredths|thousandths"
    r"(?:{writ_20_90})[\s-]+(?:{writ_ord_1_9_pl}))))"
    r"(?:\W|$)".format(
        limit=2 * MAX_NUMBER_WORDS,  # each word is followed by a space
        writ_ord_2_90="|".join([num2words(n, ordinal=True) for n in SMALL_NUMBERS[2:]]),
        writ_20_90="|".join([num2words(n) for n in SMALL_NUMBERS[20:]]),
        writ_ord_1_9="|".join([num2words(n, ordinal=True) for n in SMALL_NUMBERS[1:10]]),
        writ_1_90="|".join([num2words(n) for n in SMALL_NUMBERS[1:]]),
        writ_ord_3_90_pl="|".join([num2words(n, ordinal=True) + "s" for n in SMALL_NUMBERS[3:]]),
        writ_ord_1_9_pl="|".join([num2words(n, ordinal=True) + "s" for n in SMALL_NUMBERS[1:10]]),
    )
)
FRACTION_PTN_RE = re.compile(FRACTION_PTN)

FRACTION_EXTRACT_PTN = (
    r"((?:(?:{writ})|(?:(?:{writ_20_90})[\s-]+(?:{writ_1_9}))))[\s-]+"
    r"((?:{writ_ord_mix}|(?:(?:{writ_20_90})[\s-]+"
    r"(?:{writ_ord_1_9_mix}))|hundredths?|thousandths?))".format(
        writ="|".join([num2words(n) for n in SMALL_NUMBERS[1:]]),
        writ_20_90="|".join([num2words(n) for n in SMALL_NUMBERS[20:]]),
        writ_1_9="|".join([num2words(n) for n in SMALL_NUMBERS[1:10]]),
        writ_ord_mix="|".join([num2words(n, ordinal=True) + "s?" for n in SMALL_NUMBERS[2:]]),
        writ_ord_1_9_mix="|".join([num2words(n, ordinal=True) + "s?" for n in SMALL_NUMBERS[1:10]]),
    )
)
FRACTION_EXTRACT_PTN_RE = re.compile(FRACTION_EXTRACT_PTN, re.S | re.M)

# Taken from Su Nam Kim Paper...
grammar = r"""
    NBAR:
        {<NN.*|JJ>*<NN.*>}  # Nouns and Adjectives, terminated with Nouns

    NP:
        {<NBAR>}
        {<NBAR><IN><NBAR>}  # Above, connected with in/of/etc...
"""
chunker = nltk.RegexpParser(grammar)


def cleanup(text) -> str:
    punctuation_and_whitespace: str = string.punctuation + string.whitespace

    text = (
        text.lower().replace("-", " ").replace("&", " and ").strip(string.whitespace).rstrip(punctuation_and_whitespace)
    )

    text = re.sub(r"\s+and\s*$|^\s*and\s+", "", text)

    if not (text.startswith(".") and text[1:2].isdigit()):
        text = text.lstrip(punctuation_and_whitespace)

    # TODO: do not hardcode 'en_US'! This should come from a locale string
    digits = ONLY_DIGITS_AND_DELIMITERS_RE.match(text)
    delimiters: dict | None = infer_delimiters(digits.group(), "en_US") if digits else None

    if delimiters is None:
        return text

    number, rest = digits.group(), text[digits.end() :]
    group_delimiter = delimiters.get("group_delimiter", False)
    decimal_delimiter = delimiters.get("decimal_delimiter", False)
    if group_delimiter:
        number = number.replace(group_delimiter, "")
    if decimal_delimiter:
        number = number.replace(decimal_delimiter, ".")
    return number + rest


def _number_or_zero(text: str) -> Decimal:
    text = text.strip()
    if not text or text in ("a", "and"):
        return Decimal(0)
    return text2num(text, search_fraction=False) or Decimal(0)


def _find_fraction(s: str, search_written: bool) -> tuple[Decimal | None, str, str]:
    """
    Locate a fraction inside a cleaned-up number.
    :param s: cleaned-up number, e.g. "twenty one and 5/100"
    :param search_written: look for "one-third" as well
    :return: value of the fraction or None, text before the fraction, text after it
    """
    match = QUARTER_RE.search(s)
    if match:
        return SMALL_NUMBERS_MAP[match.group(1)] / Decimal(4), s[: match.start()], s[match.end() :]

    match = HALF_RE.search(s)
    if match:
        return Decimal("0.5"), s[: match.start()], s[match.end() :]

    match = NUM_FRACTION_RE.search(s)
    if match:
        numerator, denominator = match.groups()
        if numerator != "no" and not int(denominator):
            raise ValueError(f"Zero denominator: {s}")
        value = Decimal(0) if numerator == "no" else Decimal(numerator) / Decimal(denominator)
        return value, s[: match.start()], s[match.end() :]

    match = FRACTION_PTN_RE.search(s) if search_written else None
    if match:
        value = Decimal(0)
        try:
            numerator, denominator = FRACTION_EXTRACT_PTN_RE.search(match.group()).groups()
            value = text2num(numerator, search_fraction=False) / text2num(denominator, search_fraction=False)
        except (AttributeError, ValueError, TypeError, ZeroDivisionError):
            pass
        return value, s[: match.start()], s[match.end() :]

    return None, s, ""


def _parse_digits(text: str) -> Decimal:
    """Convert digits to Decimal; "1.2.3" is a ValueError, as for ``int`` and ``float``."""
    try:
        return Decimal(text)
    except InvalidOperation:
        raise ValueError(f"Not a number: {text}") from None


def text2num(
    s: str,
    search_fraction: bool = True,
) -> Decimal | None:
    """
    Convert written amount into Decimal.
    :param s: written number
    :param search_fraction: extract fraction
    :return: Decimal, or None if the text holds nothing to convert
    :raises ValueError: for malformed digits, such as "1.2.3" or "1/0"
    :raises RuntimeError: for a word which is not a number
    """
    n: Decimal = Decimal(0)

    # integer/float prefix for a written number
    prefix: Decimal = Decimal(0)

    # pre-process input string
    s: str = " ".join(cleanup(s).split())
    if s in ("", "k", "m", "b"):
        return None

    # if only integer or decimal in string
    if NON_WRIT_RE.fullmatch(s):
        return _parse_digits(s)

    # A fraction may stand anywhere: "3/4", "twenty one and 5/100", "5 and one-quarter million"
    fraction, left, right = _find_fraction(s, search_fraction)
    if fraction is not None:
        base: Decimal = _number_or_zero(left)
        magnitude = MAGNITUDE_START_RE.fullmatch(right)
        # "one and one-half million": the magnitude applies to the fraction as well
        if magnitude:
            word, right = magnitude.groups()
            multiplier = {"hundred": 100, "dozen": 12}.get(word) or MAGNITUDE_MAP[word]
            return (base + fraction) * multiplier + _number_or_zero(right)
        # "a million and a half": half of the magnitude which has just been named
        if fraction == Decimal("0.5") and HALF_RE.search(s) and left.split()[-1:]:
            fraction *= MAGNITUDE_MAP.get(left.split()[-1], 1)
        return base + fraction + _number_or_zero(right)

    # if written number has integer/float prefix: "25 million", "2.035 thousand tons"
    p, s = MIXED_WRIT_RE.search(s).groups()
    if p:
        prefix = _parse_digits(p)

    # if written big number has no prefix: "lovely million", "a dozen"
    if ONLY_BIG_WRIT_RE.search(s) and not prefix:
        s: str = f"one {s}"

    # process
    s_split: list[str] = s.split()

    x1: int = 0
    for token in s_split:
        if token in ("a", "and"):
            continue
        x: int = SMALL_NUMBERS_MAP.get(token)
        if x is not None:
            prefix += x
        elif "hundred" in token and prefix != 0:
            prefix *= 100
        elif token == "dozen" and prefix != 0:
            prefix *= 12
        elif token == "half":
            if x1:
                prefix += x1 * Decimal(0.5)
            else:
                prefix += Decimal(0.5)
        else:
            x = x1 = MAGNITUDE_MAP.get(token)
            if x is not None:
                n += prefix * x
                prefix = Decimal(0)
            else:
                raise RuntimeError(f"Unknown number: {token}")
    return Decimal(n + prefix)


def _expand_fraction_symbol(match: re.Match) -> str:
    """Convert "4½" to "4.5" and a standalone "½" to "0.5"."""
    if not match.group("symbol"):
        return match.group()
    whole = match.group("whole")
    return f"{whole or '0'}{fraction_smb_to_string[match.group('symbol')]} "


def get_np(text) -> Generator[str]:
    tokens: list[str] = nltk.word_tokenize(text)
    pos_tokens: nltk.tree.Tree = pos_tag(tokens)
    chunks: nltk.tree.Tree = chunk_phrases(chunker, pos_tokens)
    for subtree in chunks.subtrees(filter=lambda t: t.label() == "NP"):
        yield " ".join(i[0] for i in subtree.leaves())


#: Enough words to hold nearly every unit, and the words after it which decide how it is tagged.
_UNIT_WORDS = 12


def find_unit(text: str) -> str:
    """Return the noun phrase which ``text`` starts with: "shares of stock" gives "shares"."""
    if not text or text[0].isspace():  # the unit has to touch the number
        return ""
    tokens = nltk.word_tokenize(text)
    for words in (tokens[:_UNIT_WORDS], tokens):
        chunks = chunk_phrases(chunker, pos_tag(words))
        if not chunks or not isinstance(chunks[0], nltk.tree.Tree):
            return ""
        phrase = [leaf[0] for leaf in chunks[0].leaves()]
        # A word is tagged by looking at the two words after it, so a phrase which ends before them is final.
        if len(phrase) <= len(words) - 3 or len(words) == len(tokens):
            break
    unit = " ".join(phrase)
    return unit if text.startswith(unit) else ""


def last_token(text: str) -> str:
    """Return the token which ends ``text``."""
    words = text.split()
    return nltk.word_tokenize(words[-1])[-1] if words else ""


# A longer fractional part comes from a division
MAX_WRITTEN_DECIMALS = 10


#: How much text around an amount is parsed to find its unit. The unit has to
#: touch the amount, so the rest of the document is irrelevant, and tagging all
#: of it again for every amount made long documents quadratic.
_UNIT_CONTEXT_LENGTH = 400


def following_text(text: str, start: int) -> str:
    """Return the text after ``start`` that can hold an amount's unit."""
    end = start + _UNIT_CONTEXT_LENGTH
    if end >= len(text):
        return text[start:]
    # Do not cut a word in half.
    space = text.rfind(" ", start, end)
    return text[start : space if space > start else end]


def preceding_text(text: str, end: int) -> str:
    """Return the text before ``end`` that can hold an amount's unit."""
    return text[max(0, end - _UNIT_CONTEXT_LENGTH) : end]


def quantize_by_float_digit(amount: Decimal, float_digits: int) -> Decimal:
    """
    Round the result of a division, such as 1/3, to ``float_digits`` decimals. A number below one which was
    written out is left as it is: a par value of $0.00001 must not become zero.
    """
    amount_as_tuple: DecimalTuple = amount.as_tuple()
    exponent: int = amount_as_tuple.exponent
    abs_exponent: int = abs(exponent)
    try:
        if abs_exponent == 0:
            return amount.quantize(Decimal("0.0"))
        if abs(amount) < 1 and float_digits < abs_exponent <= MAX_WRITTEN_DECIMALS:
            return amount
        if abs_exponent > float_digits:
            if any(amount_as_tuple.digits[exponent:]):
                return amount.quantize(Decimal(f"0.{'0' * float_digits}"))
            return amount.quantize(Decimal("0.0"))
        return amount
    except InvalidOperation:
        # TODO: fix this problem in a better way later
        # raise InvalidOperation(
        #     f'{amount=}, {float_digits=}, {getcontext().prec=}'
        # ) from invalid_operation
        return amount


def get_amounts(
    text: str,
    return_sources: bool = False,
    extended_sources: bool = True,
    float_digits: int = 4,
) -> Generator[Decimal | tuple[Decimal, str]]:
    """
    Find possible amount references in the text.
    :param text: text
    :param return_sources: return amount AND source text
    :param extended_sources: return data around amount itself
    :param float_digits: round float to N digits, don't round if None
    :return: list of amounts
    """
    ant: AmountAnnotation
    for ant in get_amount_annotations(text, extended_sources, float_digits):
        if return_sources:
            yield ant.value, ant.text
        else:
            yield ant.value


def get_amount_list(
    text: str,
    return_sources: bool = False,
    extended_sources: bool = True,
    float_digits: int = 4,
) -> list[Decimal | tuple[Decimal, str]]:
    """
    Find possible amount references in the text.
    :param text: text
    :param return_sources: return amount AND source text
    :param extended_sources: return data around amount itself
    :param float_digits: round float to N digits, don't round if None
    :return: list of amounts
    """
    return list(
        get_amounts(
            text=text,
            return_sources=return_sources,
            extended_sources=extended_sources,
            float_digits=float_digits,
        )
    )


def get_amount_annotations(
    text: str,
    extended_sources: bool = True,
    float_digits: int = 4,
) -> Generator[AmountAnnotation]:
    """
    Find possible amount references in the text.
    :param text: text
    :param extended_sources: return data around amount itself
    :param float_digits: round float to N digits, don't round if None
    :return: list of amounts
    """
    for match in NUM_PTN_RE.finditer(text):  # type: re.Match
        found_item = FRACTION_SYMBOL_RE.sub(_expand_fraction_symbol, match.group())

        try:
            amount: Decimal | None = text2num(found_item)
        except (ArithmeticError, RuntimeError, ValueError):
            continue
        if amount is None:
            continue

        if float_digits:
            amount: Decimal = quantize_by_float_digit(amount=amount, float_digits=float_digits)

        if extended_sources:
            unit = find_unit(following_text(text, match.end() + 1))  # skip the character which delimits the number
            if unit:
                found_item = f"{found_item.strip()} {unit}"
            else:
                prefix = last_token(preceding_text(text, match.start()))
                if prefix.lower() in allowed_prev_units:
                    sep = " " if text[match.start() - 1] == " " else ""
                    found_item = sep.join([prefix, found_item.rstrip()])

            yield AmountAnnotation(coords=match.span(), value=amount, text=found_item.strip())
        else:
            yield AmountAnnotation(coords=match.span(), value=amount, text=match.group().strip())


def get_amount_annotation_list(
    text: str,
    extended_sources: bool = True,
    float_digits: int = 4,
) -> list[AmountAnnotation]:
    """
    Find possible amount references in the text.
    :param text: text
    :param extended_sources: return data around amount itself
    :param float_digits: round float to N digits, don't round if None
    :return: list of amounts
    """
    return list(
        get_amount_annotations(
            text=text,
            extended_sources=extended_sources,
            float_digits=float_digits,
        )
    )
