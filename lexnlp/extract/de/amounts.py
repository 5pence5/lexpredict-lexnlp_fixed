"""Amount extraction for German.

This module implements amount extraction functionality in German.

Todo:
  * Improved unit tests and case coverage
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
from collections.abc import Generator
from decimal import Decimal

import nltk
import regex as re
from num2words import CONVERTER_CLASSES, num2words

from lexnlp.extract.common.annotations.amount_annotation import AmountAnnotation
from lexnlp.extract.en.amounts import (
    following_text,
    fraction_smb_to_string,
    fraction_symbols,
    preceding_text,
    quantize_by_float_digit,
)
from lexnlp.utils.amount_delimiting import infer_delimiters
from lexnlp.utils.nltk_models import pos_tag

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

grammar = r"""
    NBAR:
        {<NN.*|JJ>*<NN.*>}  # Nouns and Adjectives, terminated with Nouns
    NP:
        {<NBAR>}
        {<NBAR><IN><NBAR>}  # Above, connected with in/of/etc...
"""
chunker = nltk.RegexpParser(grammar)


def get_np(text) -> Generator:
    tokens = nltk.word_tokenize(text)
    pos_tokens = pos_tag(tokens)
    chunks = chunker.parse(pos_tokens)
    for subtree in chunks.subtrees(filter=lambda t: t.label() == "NP"):
        np = " ".join([i[0] for i in subtree.leaves()])
        yield np


class AmountParserDE:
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
                "ein": 1,
                "eine": 1,
                "einen": 1,
                "einhalb": Decimal(0.5),
                "eineinhalb": Decimal(1.5),
                "anderthalb": Decimal(1.5),
                "billionen": 1000000000000,
                "millionen": 1000000,
                "millionenste": 1000000,
                "milliarden": 1000000000,
                "milliardenste": 1000000000,
            }
        )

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
                "halbe": Decimal(0.5),
                "k": 1000,
                "m": 1000000,
                "b": 1000000000,
            }
        )

        unique_number_list: list[str] = list(self.UNIQUE_NUMBERS_MAP.keys())
        unique_number_list.sort(key=len, reverse=True)
        abbreviations = ["tsd", "mio", "mrd"]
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
            rf"(?>(?:\d{{1,3}}(?:[\ \u00a0\u202f]\d{{3}})+(?!\d)(?:,\d+)?|\.?\d+(?:[.,']\d+)*)"
            rf"(?:\s?[{fraction_symbols}]|,[-–—]+)?|[{fraction_symbols}])"  # "1.000,- EUR"
        )
        self.NUM_PTN = rf"""
        (?<!\w)(?<!\d[.,'])
        (?:
            {digits}(?:\s*(?:tsd|mio|mrd)(?!\w)\.?|\s+(?:{words})(?:{separator}(?:{words}))*(?!\w))?
        |
            (?:{words})(?:{separator}(?:{words}))*(?!\w)
        )
        """
        self.NUM_PTN_RE = re.compile(self.NUM_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

        self.NON_WRIT_RE = re.compile(r"[\d\.,\s]+")

        self.MIXED_WRIT_RE = re.compile(r"^([\d.,'\s]*)(.*)$", re.DOTALL)

        self.FRACTION_RE = re.compile(rf"(?:\s*und\s+)?({numerators})\s*({denominators})")

    @staticmethod
    def cleanup(text) -> str:

        punctuation_and_whitespace: str = string.punctuation + string.whitespace

        text = text.lower().strip(string.whitespace).rstrip(punctuation_and_whitespace)

        if not (text.startswith(".") and len(text) > 1 and text[1].isdigit()):
            text = text.lstrip(punctuation_and_whitespace)

        # TODO: do not hardcode 'de_DE'! This should come from a locale string
        delimiters: dict | None = infer_delimiters(text, "de_DE")
        if delimiters is None:
            return text

        group_delimiter = delimiters.get("group_delimiter", False)
        decimal_delimiter = delimiters.get("decimal_delimiter", False)
        if group_delimiter:
            text = text.replace(group_delimiter, "")
        if decimal_delimiter:
            text = text.replace(decimal_delimiter, ".")
        return text

    def split(self, text):
        return [i for i in self.UNIQUE_NUMBER_SPLIT_RE.split(text) if i not in ["", " "]]

    def text2num(self, s: str):
        """
        Convert written amount into integer/float.
        :param s: written number
        :param search_fraction: extract fraction
        :return: integer/float
        """
        n: Decimal = Decimal(0)
        g: Decimal = Decimal(0)
        d: Decimal = Decimal(0)
        s = re.sub(r"(?<=\d),[-–—]+", "", s.lower()).strip()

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
            g = Decimal(self.cleanup(p).replace(" ", "").replace("\u00a0", "").replace("\u202f", ""))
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
                    g = Decimal(0.5)
                    continue
                n += Decimal(g or 1) * x
                g = Decimal(0)

            elif x is None:
                raise RuntimeError("Unknown number: " + w)

            else:
                g += x

        return n + g + d

    def parse(
        self, text: str, return_sources: bool = False, extended_sources: bool = True, float_digits: int = 4
    ) -> Generator:
        """
        Find possible amount references in the text.
        :param text: text
        :param return_sources: return amount AND source text
        :param extended_sources: return data around amount itself
        :param float_digits: round float to N digits, don't round if None
        :return: list of amounts
        """
        for ant in self.parse_annotations(text, float_digits, return_sources):
            if not return_sources:
                yield ant.value
            else:
                if extended_sources:
                    yield ant.value, ant.text, ant.coords
                else:
                    yield ant.value, ant.text

    def parse_annotations(
        self, text: str, float_digits: int = 4, return_sources: bool = True
    ) -> Generator[AmountAnnotation]:
        """
        Find possible amount references in the text.
        :param text: text
        :param return_sources: return amount AND source text
        :param extended_sources: return data around amount itself
        :param float_digits: round float to N digits, don't round if None
        :return: list of amounts
        """
        for match in self.NUM_PTN_RE.finditer(text):
            found_item = match.group()
            try:
                amount = self.text2num(found_item)
            except Exception:
                LOGGER.debug("Could not convert %r to a number", found_item, exc_info=True)
                continue
            if amount is None:
                continue
            if float_digits:
                amount: Decimal = quantize_by_float_digit(amount=amount, float_digits=float_digits)

            ant = AmountAnnotation(coords=match.span(), value=amount, locale=self.language)

            if return_sources:
                unit = ""
                next_text = following_text(text, match.end() + 1)  # skip the character which delimits the number
                if next_text:
                    for np in get_np(next_text):
                        if next_text.startswith(np):
                            unit = np
                            break
                    if unit:
                        found_item = " ".join([found_item.strip(), unit])
                if not unit:
                    prev_text = preceding_text(text, match.start())
                    prev_text_tags = nltk.word_tokenize(prev_text)
                    if prev_text_tags and prev_text_tags[-1].lower() in allowed_prev_units:
                        sep = " " if text[match.span()[0] - 1] == " " else ""
                        found_item = sep.join([prev_text_tags[-1], found_item.rstrip()])

                ant.text = found_item.strip()
            yield ant


amount_parser = AmountParserDE()


get_amounts = amount_parser.parse


get_amount_annotations = amount_parser.parse_annotations


def get_amount_list(text: str, return_sources: bool = False, extended_sources: bool = True, float_digits: int = 4):
    return list(get_amounts(text, return_sources, extended_sources, float_digits))


def get_amount_annotation_list(text: str, float_digits: int = 4, return_sources: bool = True) -> list[AmountAnnotation]:
    return list(get_amount_annotations(text, float_digits, return_sources))
