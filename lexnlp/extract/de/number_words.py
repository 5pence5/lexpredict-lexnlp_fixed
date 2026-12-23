"""German numbers in digits and in words, for the dates and durations. Amounts and money: ``common/numbers``.

"1.000,50", "2,5 Mio.", "fünfundzwanzig", "drei Viertel", "zwei Millionen". A full stop before exactly three digits
groups them ("1.500" is 1500), any other single full stop is a decimal separator ("4500.00"). With region "CH" a single
full stop is always a decimal separator, because thousands are grouped with an apostrophe or a blank there.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# pylint: disable=broad-except

import logging
import string
from decimal import Decimal

import regex as re
from num2words import CONVERTER_CLASSES, num2words

from lexnlp.extract.common.numbers.fraction_symbols import fraction_smb_to_string, fraction_symbols
from lexnlp.extract.common.numbers.rounding import quantize_by_float_digit

LOGGER = logging.getLogger(__name__)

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
}
allowed_prev_units = list(CURRENCY_SYMBOL_MAP) + list(CURRENCY_PREFIX_MAP)

# Nouns are capitalized, so the unit of an amount can be told without a tagger: "10 Liter", "500 US-Dollar"
UNIT_RE = re.compile(r"\s{0,3}([A-ZÄÖÜ][\w-]{0,40}(?:\s(?:US-)?[A-ZÄÖÜ][\w-]{0,40})?|[€$£¥%‰])")
PREVIOUS_UNIT_RE = re.compile(
    rf"(?<![\w])({'|'.join(re.escape(u) for u in allowed_prev_units)})([ \u00a0]?)$", re.IGNORECASE
)

APOSTROPHES = "'’‘ʼ´"
ARTICLES = frozenset(["ein", "eine", "einen"])

_BLANKS_RE = re.compile(r"\s")
_GROUPED_RE = re.compile(rf"\d{{1,3}}(?:([.,{APOSTROPHES}])\d{{3}})(?:\1\d{{3}})*")
_LEADING_ZERO_RE = re.compile(r"0\d*[.]")


def _parse_digits(text: str, region: str | None = None) -> Decimal:
    """
    Convert a number in digits: "1.000,50", "1'000.50", "4500.00", "1 000".

    :param text: digits and separators
    :param region: "CH" reads a single full stop as a decimal separator
    :raises decimal.InvalidOperation: if the separators don't make a number, as in "1.2.2020"
    """
    number = _BLANKS_RE.sub("", text)
    separators = [c for c in number if not c.isdigit()]
    if not separators:
        return Decimal(number)
    last = separators[-1]
    whole, _, fraction = number.rpartition(last)
    if len(set(separators)) == 1:
        single_point = len(separators) == 1 and last == "."
        grouped = _GROUPED_RE.fullmatch(number) and not _LEADING_ZERO_RE.match(number)
        if last == "," and len(separators) == 1:
            grouped = None  # "1,500" is one and a half
        if single_point and region and region.upper() == "CH":
            grouped = None
        if grouped:
            return Decimal(number.replace(last, ""))
        if len(separators) == 1 and last in ".,":
            return Decimal(f"{whole or 0}.{fraction}")
    elif last in ".," and separators.count(last) == 1 and _GROUPED_RE.fullmatch(whole):
        return Decimal(f"{whole.replace(separators[0], '')}.{fraction}")
    return Decimal(number)  # fails


class NumberReader:
    def __init__(self):

        self.language = "de"

        N2W_CONFIG = CONVERTER_CLASSES[self.language]

        self.BIG_NUMBERS_EXPONENT = [3, 6, 9, 12]
        self.ONE = N2W_CONFIG.low_numwords[-2]
        self.HUNDRED = dict(N2W_CONFIG.mid_numwords)[100]

        UNIQUE_NUMBERS: list[int] = [*range(0, 21, 1), *range(30, 100, 10)]
        BIG_UNIQUE_NUMBERS: list[int] = [100, 1000, 1000000, 1000000000, 1000000000000]

        UNIQUE_NUMBERS_MAP: dict = {}
        # ordinal
        UNIQUE_NUMBERS_MAP.update({num2words(n, ordinal=True, lang=self.language): n for n in UNIQUE_NUMBERS})
        UNIQUE_NUMBERS_MAP.update(
            {
                num2words(n, ordinal=True, lang=self.language).replace("eine ", "").replace("ein", "").lower(): n
                for n in BIG_UNIQUE_NUMBERS
            }
        )
        # non-ordinal
        UNIQUE_NUMBERS_MAP.update({num2words(n, lang=self.language): n for n in UNIQUE_NUMBERS})
        UNIQUE_NUMBERS_MAP.update(
            {
                num2words(n, lang=self.language).replace("eine ", "").replace("ein", "").lower(): n
                for n in BIG_UNIQUE_NUMBERS
            }
        )
        # addon
        UNIQUE_NUMBERS_MAP.update(
            {
                "zwo": 2,
                "ein": 1,
                "einer": 1,
                "eines": 1,
                "einem": 1,
                "eine": 1,
                "einen": 1,
                "einhalb": Decimal("0.5"),
                "eineinhalb": Decimal("1.5"),
                "anderthalb": Decimal("1.5"),
                "billionen": 1000000000000,
                "millionen": 1000000,
                "millionenste": 1000000,
                "milliarden": 1000000000,
                "milliardenste": 1000000000,
            }
        )

        # "dreissig" (Switzerland), "fuenf"
        for word, value in list(UNIQUE_NUMBERS_MAP.items()):
            UNIQUE_NUMBERS_MAP.setdefault(word.replace("ß", "ss"), value)
            UNIQUE_NUMBERS_MAP.setdefault(word.replace("ü", "ue").replace("ö", "oe").replace("ß", "ss"), value)

        self.UNIQUE_NUMBERS_MAP: dict[str, int | Decimal] = UNIQUE_NUMBERS_MAP

        self.MAGNITUDE_MAP = {
            num2words(10**n, lang=self.language).replace("eine ", "").replace("ein", "").lower(): 10**n
            for n in self.BIG_NUMBERS_EXPONENT
        }
        self.MAGNITUDE_MAP.update(
            {
                "millionen": 1000000,
                "millionenste": 1000000,
                "milliarden": 1000000000,
                "milliardenste": 1000000000,
                "billionen": 1000000000000,
                "tsd": 1000,
                "mio": 1000000,
                "mrd": 1000000000,
                "bio": 1000000000000,
                "halbe": Decimal("0.5"),
                "k": 1000,
                "m": 1000000,
                "b": 1000000000,
            }
        )

        unique_number_list: list[str] = list(self.UNIQUE_NUMBERS_MAP.keys())
        unique_number_list.sort(key=len, reverse=True)
        abbreviations = ["tsd", "mio", "mrd", "bio"]
        self.UNIQUE_NUMBER_SPLIT_RE = re.compile(r"({}|\s+)".format("|".join([*unique_number_list, *abbreviations])))

        # two thirds: "zwei Drittel", "zweidrittel"
        self.DENOMINATORS = {
            "drittel": 3,
            "viertel": 4,
            "fünftel": 5,
            "sechstel": 6,
            "siebtel": 7,
            "achtel": 8,
            "neuntel": 9,
            "zehntel": 10,
            "hundertstel": 100,
        }
        denominators = "|".join(self.DENOMINATORS)
        numerators = "eine|ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun"
        words = "|".join(sorted([*unique_number_list, *self.DENOMINATORS, "inviertel", "halbe"], key=len, reverse=True))
        magnitudes = r"(?:hundert|tausend|million(?:en)?|milliarden?|billion(?:en)?)"
        # "und" is a part of a number inside of a compound word, after a magnitude or before a fraction.
        # Otherwise it separates two numbers: "€ 1.000 und € 2.000".
        separator = (
            rf"(?:und(?=\w)|(?<={magnitudes})\s+und\s+|"
            rf"\s+und\s+(?=(?:{numerators})\s?(?:{denominators}|halb))|\s+)?"
        )
        self.SYMBOL_RE = re.compile(rf"\s?([{fraction_symbols}])")
        digits = (
            rf"(?>(?:\d{{1,3}}(?:[\ \u00a0\u202f]\d{{3}})+(?!\d)(?:,\d+)?|\.?\d+(?:[.,{APOSTROPHES}]\d+)*)"
            rf"(?:\s?[{fraction_symbols}]|[.,][-–—]+)?|[{fraction_symbols}])"  # "1.000,- EUR"
        )
        # A number in digits with its multiplier, for places where no boundary is needed before it: "EUR500"
        self.DIGITS_PTN = rf"{digits}(?:\s*(?:tsd|mio|mrd|bio)(?!\w)\.?|\s+(?:{magnitudes})(?!\w))?"
        self.NUM_PTN = rf"""
        (?<!\w)(?<!\d[.,{APOSTROPHES}])
        (?:
            {digits}(?:\s*(?:tsd|mio|mrd|bio)(?!\w)\.?|\s+(?:{words})(?:{separator}(?:{words}))*(?!\w))?
        |
            (?:{words})(?:{separator}(?:{words}))*(?!\w)
        )
        """
        # "33 1/3", "3/4": only for places where a unit follows, as "1/2" may be anything else
        self.FRACTION_PTN = r"(?<![\w.,/-])(?:\d{1,4}\s)?\d{1,2}/\d{1,2}(?![\w/]|[.,]\d)"
        self.NUM_PTN_RE = re.compile(self.NUM_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

        self.NON_WRIT_RE = re.compile(r"[\d\.,\s]+")

        self.MIXED_WRIT_RE = re.compile(rf"^([\d.,{APOSTROPHES}\s]*)(.*)$", re.DOTALL)

        self.FRACTION_RE = re.compile(rf"(?:\s*und\s+)?({numerators})\s*({denominators})")

    @staticmethod
    def cleanup(text) -> str:
        return text.lower().strip(string.punctuation + string.whitespace)

    def split(self, text):
        return [i for i in self.UNIQUE_NUMBER_SPLIT_RE.split(text) if i not in ["", " "]]

    def text2num(self, s: str, region: str | None = None) -> Decimal:
        """
        Convert an amount, which is written in digits, words or both, to a number.
        :param s: written number
        :param region: country of the text, see the module documentation
        """
        n: Decimal = Decimal(0)
        g: Decimal = Decimal(0)
        d: Decimal = Decimal(0)
        s = re.sub(r"(?<=\d)[.,][-–—]+", "", s.lower()).strip()

        # "4½", "½"
        symbol = self.SYMBOL_RE.search(s)
        if symbol:
            d = Decimal(fraction_smb_to_string[symbol.group(1)])
            s = f"{s[: symbol.start()]} {s[symbol.end() :]}".strip()
            if not s:
                return d

        # if written number has integer/float prefix: "25 millionen", "2,035 tausend"
        p, s = self.MIXED_WRIT_RE.search(s).groups()
        if p.strip():
            g = _parse_digits(p.strip().rstrip(".,"), region)
            g, d = g + d, Decimal(0)
        s = self.cleanup(s)
        if not s:
            return g + d

        # convert quarters and other fractions
        fraction = self.FRACTION_RE.search(s)
        if fraction:
            numerator, denominator = fraction.groups()
            d += Decimal(self.UNIQUE_NUMBERS_MAP[numerator]) / self.DENOMINATORS[denominator]
            s = self.FRACTION_RE.sub("", s)

        # process
        a: list = self.split(s)

        for w in a:
            if w == "und":
                continue

            x = self.UNIQUE_NUMBERS_MAP.get(w, None)
            if self.HUNDRED in w and g != 0:
                g *= Decimal(100)

            elif w in self.MAGNITUDE_MAP:
                x = self.MAGNITUDE_MAP.get(w, None)
                if w == "halbe":
                    g = Decimal("0.5")
                    continue
                n += Decimal(g or 1) * x
                g = Decimal(0)

            elif x is None:
                raise RuntimeError("Unknown number: " + w)

            else:
                g += x

        return n + g + d

    def convert(self, found_item: str, float_digits: int | None = 4, region: str | None = None) -> Decimal | None:
        """
        Convert a match of ``NUM_PTN``, including "ein" and "einen", to a number.
        :return: the number or None if the text isn't one
        """
        try:
            fraction = re.fullmatch(r"(?:(\d+)\s)?(\d+)/(\d+)", found_item)
            if fraction:
                whole, numerator, denominator = (int(i or 0) for i in fraction.groups())
                amount = whole + Decimal(numerator) / Decimal(denominator)
            else:
                amount = self.text2num(found_item, region)
        except Exception:
            LOGGER.debug("Could not convert %r to a number", found_item, exc_info=True)
            return None
        if amount is not None and float_digits:
            amount = quantize_by_float_digit(amount=amount, float_digits=float_digits)
        return amount


number_reader = NumberReader()
