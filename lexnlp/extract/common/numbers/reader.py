"""One reader for numbers in every language.

:func:`read_numbers` finds each number of a text, in digits ("1.234,56", "4 1/4", "2.5 million"), in words ("two hundred
and five thousand") or in both, and works out its exact value. The extractors for money, percentages, ratios and
measures build on it, so a fix here reaches all of them in all languages.

The text is cut into tokens once and every number is limited in length, so the time grows in line with the text.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from bisect import bisect_left
from dataclasses import dataclass, replace
from decimal import Context, Decimal, localcontext
from typing import NamedTuple

import regex as re

from lexnlp.extract.common.numbers.words import LANGUAGES, WITH_ORDINALS, NumberLanguage

FRACTION_SYMBOLS: dict[str, tuple[int, int]] = {
    "½": (1, 2),
    "⅓": (1, 3),
    "⅔": (2, 3),
    "¼": (1, 4),
    "¾": (3, 4),
    "⅕": (1, 5),
    "⅖": (2, 5),
    "⅗": (3, 5),
    "⅘": (4, 5),
    "⅙": (1, 6),
    "⅚": (5, 6),
    "⅐": (1, 7),
    "⅛": (1, 8),
    "⅜": (3, 8),
    "⅝": (5, 8),
    "⅞": (7, 8),
    "⅑": (1, 9),
    "⅒": (1, 10),
}

_ABBREVIATED_SCALES = frozenset(["mio", "mrd", "bio", "mill", "mills", "mn", "bn", "mil", "tsd"])

#: No number is longer than this many tokens
MAX_TOKENS = 40
#: Digits kept of a fraction that does not end, such as 1/3
PRECISION = 28
#: A longer row of digits is not a number that anybody reads
MAX_DIGITS = 40

_TOKEN_RE = re.compile(
    rf"(?P<digits>\.?\d++(?:[.,'’´]\d++)*+)|(?P<symbol>[{''.join(FRACTION_SYMBOLS)}])|(?P<word>[^\W\d_]++)|(?P<other>[^\s])"
)
_CURRENCY_BEFORE_RE = re.compile(r"(?:\p{Sc}|\b[A-Z]{3}|\bS/\.?)\s{0,2}[-(\[]?$")
_CURRENCY_BEHIND_RE = re.compile(
    r"\s{0,2}(?:\p{Sc}|(?:of\s|de\s)?(?:[A-Z]{3}\b|(?i:dollars?|euros?|pounds?|pesos?|d[óo]lares|reais)\b))"
)
_GLUED_PERCENT_RE = re.compile(r"(\w{3,60})(prozentig(?:e[nmrs]?)?)")
_HARD_SPACE = "\u00a0\u202f\u2009"
_GROUP_RE = re.compile(r"\d{3}(?:[.,]\d{1,2})?")
_INDIAN_GROUPS_RE = re.compile(r"\d{1,2}(?:,\d{2})+,\d{3}")
# "2'000.--"
_DASHES_RE = re.compile(r"[.,]\s?[-–—]{1,2}(?!\w)")
_SLASH_WORD_RE = re.compile(r"/\s?[^\W\d_]")


class Token(NamedTuple):
    start: int
    end: int
    kind: str
    #: lower case
    text: str


@dataclass(frozen=True, slots=True)
class Number:
    start: int
    end: int
    value: Decimal
    #: The number without its scale: 2.5 in "2.5 million"
    mantissa: Decimal
    #: 10**6 in "2.5 million", otherwise 1
    scale: int
    #: Written with digits
    in_digits: bool
    #: Only a fraction: "one-half", "3/4"
    is_fraction: bool
    #: The number has the shape of an amount: "1,000", "2.50" or "5 million"
    is_formatted: bool
    #: The value with "." and "," swapped, if both readings are possible: "1.500"
    other_value: Decimal | None = None


def tokenize(text: str, language: NumberLanguage) -> list[Token]:
    tokens: list[Token] = []
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup
        word = match.group().lower()
        percent = _GLUED_PERCENT_RE.fullmatch(word) if kind == "word" and language.code == "de" else None
        if percent:
            # "zehnprozentige": the number is read, "prozentige" stays as its unit
            start = match.start()
            parts = language.compound.fullmatch(percent.group(1))
            spans = parts.spans(1) if parts else [percent.span(1)]
            if parts or language.starts_number(percent.group(1)):
                tokens.extend(Token(start + a, start + b, "word", word[a:b]) for a, b in [*spans, percent.span(2)])
                continue
        if kind == "word" and language.compound is not None and not language.starts_number(word) and len(word) < 120:
            parts = language.compound.fullmatch(word)
            if parts:
                tokens.extend(Token(match.start() + a, match.start() + b, "word", word[a:b]) for a, b in parts.spans(1))
                continue
        tokens.append(Token(match.start(), match.end(), kind, word))
    return tokens


def find_decimal_separator(text: str) -> str | None:
    """Tell from numbers with only one reading, such as "1,234.50", which separator the text uses for decimals."""
    votes = {".": 0, ",": 0}
    for match in re.finditer(r"(?<![\d.,])\d{1,3}(?:([.,])\d{3})+(?!\d)(?:([.,])\d{1,2}(?![\d.,]))?", text):
        groups, decimal = match.group(1), match.group(2)
        separators = {c for c in match.group() if c in ".,"}
        if len(separators) == 2 and decimal and decimal != groups:
            votes[decimal] += 1
        elif len(separators) == 1 and match.group().count(groups) > 1 and not decimal:
            votes["." if groups == "," else ","] += 1
    if votes["."] == votes[","]:
        return None
    return max(votes, key=votes.get)


def parse_digits(digits: str, decimal: str) -> tuple[Decimal, Decimal | None] | None:
    """
    Read a number written in digits.
    :param digits: such as "1.234,56"
    :param decimal: the separator the language uses for decimals, for numbers such as "1.500" that have two readings
    :return: the value and, if there is one, the other reading. None if this is not a number, such as "5.3.1".
    """
    if re.fullmatch(r"\d{1,3}['’´]\d{3}[.,]\d{3}", digits):
        # Peru writes "261'834,000" for millions
        digits = re.sub(r"['’´.,]", "", digits)
    if "." in digits and "," in digits:
        # Peru and Bolivia write "6'030,811.00"
        digits = re.sub(r"['’´]", "," if digits.rindex(".") > digits.rindex(",") else ".", digits)
    digits = re.sub(r"['’´\s]", "", digits)
    if len(digits) > MAX_DIGITS + 20:
        return None
    if digits.startswith("."):
        return (Decimal(digits), None) if digits[1:].isdecimal() else None
    separators = [c for c in digits if c in ".,"]
    if not separators:
        return Decimal(digits), None
    parts = re.split(r"[.,]", digits)
    grouped = "".join(parts)
    as_decimal = f"{''.join(parts[:-1])}.{parts[-1]}"
    if len(set(separators)) == 2:
        # The last one marks the decimals: "1,234.56"
        if separators.count(separators[-1]) > 1 or not _are_groups(parts[:-1], separators[0]):
            return None
        return Decimal(as_decimal), None
    if _are_groups(parts, separators[0]):
        if len(separators) > 1:
            return Decimal(grouped), None
        if parts[0].startswith("0"):
            return Decimal(as_decimal), None
        readings = Decimal(as_decimal), Decimal(grouped)
        return readings if separators[0] == decimal else readings[::-1]
    if len(separators) == 1:
        return Decimal(as_decimal), None
    # "5,000,00": a slip for "5,000.00"
    if len(parts[-1]) == 2 and _are_groups(parts[:-1], separators[0]):
        return Decimal(as_decimal), None
    return None


def _are_groups(parts: list[str], separator: str) -> bool:
    if len(parts) == 1:
        return True
    if 1 <= len(parts[0]) <= 3 and all(len(part) == 3 for part in parts[1:]):
        return True
    return separator == "," and bool(_INDIAN_GROUPS_RE.fullmatch(",".join(parts)))


class NumberReader:
    """Reads the numbers of one text."""

    def __init__(self, text: str, language: str, decimal: str | None = None, *, everything: bool = False):
        """
        :param everything: the caller wants a list of all numbers and does not look at what stands next to them. Reads
            ordinals and "12.3 M" and leaves out "pycopg2".
        """
        self.text = text
        self.everything = everything
        self.language = (WITH_ORDINALS if everything else LANGUAGES)[language]
        self.decimal = decimal or self.language.decimal
        self.tokens = tokenize(text, self.language)
        self._numbers: list[Number] | None = None

    @property
    def numbers(self) -> list[Number]:
        """All numbers, from left to right, without overlaps."""
        if self._numbers is None:
            self._numbers = []
            index = 0
            with localcontext() as context:
                context.prec = MAX_DIGITS + 20
                while index < len(self.tokens):
                    found = self._read(index)
                    if found is None:
                        index += 1
                        if self.tokens[index - 1].kind == "digits" and self._read_scale(index):
                            index += 1  # nothing of "5.4.3 thousand" is a number
                        continue
                    number, index = found
                    if -number.value.as_tuple().exponent >= PRECISION:
                        # "ten and one-third" does not end; long numbers that were written out stay as they are
                        number = replace(number, value=Context(prec=PRECISION).plus(number.value))
                    self._numbers.append(number)
        return self._numbers

    def token_index(self, position: int) -> int:
        """Index of the first token at or after ``position``."""
        return bisect_left(self.tokens, position, key=lambda token: token.start)

    def scale_at(self, position: int) -> tuple[int, int] | None:
        """The scale right behind ``position`` and where it ends: 10**6 for " million" """
        index = self.token_index(position)
        found = self._read_scale(index) if index < len(self.tokens) else None
        if found is None or self.tokens[index].start - position > 2:
            return None
        return found[0], self.tokens[found[1] - 1].end

    # Tokens

    def _get(self, index: int) -> Token | None:
        return self.tokens[index] if index < len(self.tokens) else None

    def _is(self, index: int, kind: str, *words: str) -> bool:
        token = self._get(index)
        return token is not None and token.kind == kind and (not words or token.text in words)

    def _gap(self, index: int) -> str:
        """What stands between this token and the one before."""
        return self.text[self.tokens[index - 1].end : self.tokens[index].start]

    def _skip_hyphen(self, index: int) -> int:
        """Step over the hyphen of "twenty-five"."""
        if self._is(index, "other", "-", "‑", "–") and self._is(index + 1, "word"):
            return index + 1
        return index

    # Numbers

    def _read(self, index: int) -> tuple[Number, int] | None:
        token = self.tokens[index]
        if token.kind in ("digits", "symbol"):
            return self._read_digits(index)
        if token.kind == "word" and self.language.starts_number(token.text):
            # "Xthree" and "a3" are not cut, but a German compound was
            return self._read_words(index)
        return None

    def _read_digits(self, index: int) -> tuple[Number, int] | None:
        first = self.tokens[index]
        value, other = Decimal(0), None
        is_fraction = first.kind == "symbol"
        formatted = False
        after = index
        if first.kind == "digits":
            digits, after = self._join_groups(index)
            if self._is_part_of_code(index, after):
                return None
            # "3/4" and "1/12th", but not the date "1/1/2020"
            fraction = self._read_slash(index)
            if fraction:
                value, after = fraction
                is_fraction = True
            elif self._is(after, "other", "/") and self._is(after + 1, "digits") and not self._gap(after):
                return None  # the date "1/1/2020"
            else:
                parsed = parse_digits(digits, self.decimal)
                if parsed is None:
                    return None
                value, other = parsed
                formatted = any(c in ".,'’" or c.isspace() for c in digits)
        if not is_fraction or first.kind == "symbol":
            tail = self._read_fraction_behind_digits(after, is_whole=first.kind == "digits")
            if tail:
                part, after = tail
                value, other = value + part, None
        # "Fr. 2'000.--", "5.000,-"
        dashes = _DASHES_RE.match(self.text, self.tokens[after - 1].end)
        if dashes and (self.language.code == "en" and "." in dashes.group()[:1] and " " in dashes.group()):
            dashes = None  # the end of a sentence
        end = dashes.end() if dashes else self.tokens[after - 1].end
        if dashes:
            after = max(after, self.token_index(end))
            return Number(first.start, end, value, value, 1, True, is_fraction, True, None), after
        mantissa, scale = value, 1
        scaled = self._read_scale(after)
        if scaled:
            scale, after = scaled
            if (
                self.tokens[after - 1].text in _ABBREVIATED_SCALES
                and self._is(after, "other", ".")
                and not self._gap(after)
            ):
                # "5 Mio. EUR", but not the end of a sentence
                following = self._get(after + 1)
                if following and (
                    following.kind != "word"
                    or self.text[following.start : following.end].isupper()
                    or following.text in ("euro", "franken", "euros", "dollar", "pesos", "dólares", "reais", "de")
                ):
                    after += 1
            half = self._read_half(after)
            if half:
                mantissa, after = mantissa + Decimal("0.5"), half
            other = None if other is None else other * scale
            value = mantissa * scale
            tail = None if half else self._read_joined_fraction(after)
            if tail:
                # "2 hundred and one-thousandth"
                part, after = tail
                value += part
            end = self.tokens[after - 1].end
        elif self._is(after, "word") and not is_fraction:
            # "5 and one-half", "100 and no/100"
            tail = self._read_joined_fraction(after)
            if tail:
                part, after = tail
                value, other = value + part, None
                scaled = self._read_scale(after)
                mantissa = value
                if scaled:
                    scale, after = scaled
                    value *= scale
                end = self.tokens[after - 1].end
        formatted = formatted or scale > 1
        return Number(first.start, end, value, mantissa, scale, True, is_fraction, formatted, other), after

    def _join_groups(self, index: int) -> tuple[str, int]:
        """Join "25 200" and "1 000 000,50"."""
        token = self.tokens[index]
        digits, after = token.text, index + 1
        if not (token.text.isdecimal() and len(token.text) <= 3 and token.text != "0"):
            return digits, after
        # English does not group with spaces, but "PLN 473 610 000,00" occurs
        grouped = self.language.space_groups or (
            self._is(index + 2, "digits")
            and _GROUP_RE.fullmatch(self.tokens[index + 1].text)
            and _GROUP_RE.fullmatch(self.tokens[index + 2].text)
            and _CURRENCY_BEFORE_RE.search(self.text[max(0, token.start - 6) : token.start])
        )
        while self._is(after, "digits") and after - index < 8:
            gap = self._gap(after)
            if len(gap) != 1 or not (gap in _HARD_SPACE or (grouped and gap.isspace())):
                break
            group = self.tokens[after].text
            if not _GROUP_RE.fullmatch(group):
                break
            digits += "\u00a0" + group
            after += 1
            if not group.isdecimal():
                break
        if after == index + 1 and self._is_split_after_comma(after):
            digits, after = f"{digits},{self.tokens[after + 1].text}", after + 2
            return digits, after
        if (after > index + 1 and digits[-3] in ".,") or digits[-2:-1] in (".", ","):
            head, tail = re.split(r"[.,]", digits)
            digits = f"{head}{self.decimal}{tail}"
        return digits, after

    def _is_split_after_comma(self, index: int) -> bool:
        """ "S/. 92, 700.00": a stray space inside a sum, behind a currency"""
        return (
            self._is(index, "other", ",")
            and not self._gap(index)
            and self._is(index + 1, "digits")
            and self._gap(index + 1) == " "
            and re.fullmatch(r"\d{3}\.\d\d", self.tokens[index + 1].text) is not None
            and bool(
                _CURRENCY_BEFORE_RE.search(
                    self.text,
                    max(0, self.tokens[index - 1].start - 6),
                    self.tokens[index].start - len(self.tokens[index - 1].text),
                )
            )
        )

    def _is_part_of_code(self, index: int, after: int) -> bool:
        """Letters or underscores right before the digits: "A5", "EX_10". A currency may stand there: "USD5,000"."""
        start = self.tokens[index].start
        before = self.text[start - 1 : start]
        if before == "_" or (before and before in "./" and self.text[start - 2 : start - 1].isdigit()):
            return True
        if self.everything and before.isalpha() and not _CURRENCY_BEFORE_RE.search(self.text, max(0, start - 6), start):
            if self.text[max(0, start - 4) : start].lower().lstrip() not in ("rs", "fr", "rs.", "fr."):
                return True
        # "5.3.1." and "1.2.3" are caught by parse_digits; "5.-7" and "2020_5" are not
        return self.text[self.tokens[after - 1].end : self.tokens[after - 1].end + 1] == "_"

    def _read_slash(self, index: int) -> tuple[Decimal, int] | None:
        if not (self._is(index + 1, "other", "/") and self._is(index + 2, "digits")) or self._gap(index + 1):
            return None
        top, bottom = self.tokens[index].text, self.tokens[index + 2].text
        if self._gap(index + 2) or (self._is(index + 3, "other", "/") and not self._gap(index + 3)):
            return None
        if not (top.isdecimal() and bottom.isdecimal() and len(top) <= 3 and 0 < int(bottom) <= 1000):
            return None
        after = index + 3
        if self._is(after, "word", "th", "ths", "rd", "rds", "nd") and not self._gap(after):
            after += 1
        return _divide(top, bottom), after

    def _read_fraction_behind_digits(self, index: int, is_whole: bool) -> tuple[Decimal, int] | None:
        """ "½" in "4½", "1/4" in "4 1/4" and "4-1/4"."""
        if self._is(index, "symbol"):
            if is_whole and len(self._gap(index)) > 2:
                return None
            top, bottom = FRACTION_SYMBOLS[self.tokens[index].text]
            return _divide(top, bottom), index + 1
        if not is_whole:
            return None
        start = index + 1 if self._is(index, "other", "-", "‑", "–") and not self._gap(index) else index
        if not self._is(start, "digits") or len(self._gap(start)) > 2 or not self.tokens[index - 1].text.isdecimal():
            return None
        found = self._read_slash(start)
        return found if found and found[0] < 1 and len(self.tokens[index - 1].text) <= 3 else None

    def _read_scale(self, index: int) -> tuple[int, int] | None:
        """ "million", "hundred thousand", "mil millones", "mm" """
        scale = 1
        start = index
        while index - start < 3:
            step = self._skip_hyphen(index)
            token = self._get(step)
            if token is None or token.kind != "word":
                break
            if token.text in self.language.scales:
                factor = self.language.scales[token.text]
            elif token.text in self.language.hundreds:
                factor = 100
            else:
                break
            scale *= factor
            index = step + 1
        if index > start:
            return scale, index
        token = self._get(index)
        if token is not None and token.kind == "word" and token.text in self.language.short_scales:
            if _SLASH_WORD_RE.match(self.text, token.end):
                return None  # "$1.500.000 M/CTE", Colombian legal tender
            if len(self._gap(index)) <= 2 and (
                self.everything or token.text not in ("m", "mm") or self._is_near_currency(index)
            ):
                return self.language.short_scales[token.text], index + 1
        return None

    def _is_near_currency(self, index: int) -> bool:
        """ "$25mm" is money, "25mm" is a length."""
        first = index - 1
        while first and self.tokens[first - 1].kind == "digits":
            first -= 1
        before = self.text[max(0, self.tokens[first].start - 6) : self.tokens[first].start]
        return bool(_CURRENCY_BEFORE_RE.search(before) or _CURRENCY_BEHIND_RE.match(self.text, self.tokens[index].end))

    def _read_half(self, index: int) -> int | None:
        """ "and a half" behind a scale: "2 million and a half" """
        if not self._is(index, "word", *self.language.joiners):
            return None
        index += 1
        if self._is(index, "word", *self.language.articles, "one"):
            index = self._skip_hyphen(index + 1)
        if not self._is(index, "word", *self.language.halves):
            return None
        return index + 1

    def _read_joined_fraction(self, index: int) -> tuple[Decimal, int] | None:
        """ "and one-half", "and 50/100", "and no/100" """
        if self._is(index, "word", *self.language.joiners) or self._is(index, "other", "&"):
            return self._read_fraction(index + 1)
        if self.language.code == "es" and self._is(index, "word", "con") and self._is(index + 3, "digits", "100"):
            return self._read_fraction(index + 1)  # "mil quinientos con 00/100 soles"
        return None

    def _read_fraction(self, index: int) -> tuple[Decimal, int] | None:
        """A fraction below one, in words or digits."""
        language = self.language
        token = self._get(index)
        if token is None:
            return None
        if token.kind == "digits":
            found = self._read_slash(index)
            return found if found and found[0] < 1 else None
        if token.kind == "symbol":
            top, bottom = FRACTION_SYMBOLS[token.text]
            return _divide(top, bottom), index + 1
        if token.kind != "word":
            return None
        if token.text == "no" and self._is(index + 1, "other", "/") and self._is(index + 2, "digits", "100"):
            return Decimal(0), index + 3
        if token.text in language.halves:
            return Decimal("0.5"), index + 1
        # numerator
        top, after = None, index
        if token.text in language.articles:
            top, after = 1, index + 1
        else:
            small = self._read_small(index)
            if small:
                top, after = small
        if top is None:
            return None
        after = self._skip_hyphen(after)
        if top == 1 and self._is(after, "word", *language.halves):
            return Decimal("0.5"), after + 1
        # "twenty-five one-hundredths"
        if language.code == "en" and self._is(after, "word", "one"):
            following = self._skip_hyphen(after + 1)
            if self._is(following, "word", "hundredths", "thousandths", "hundredth", "thousandth"):
                after = following
        denominator = self._get(after)
        if language.code == "en" and self._is(after, "word") and 20 <= language.small.get(denominator.text, 0) < 100:
            # "ten ninety-ninths"
            tens, units = language.small[denominator.text], self._get(self._skip_hyphen(after + 1))
            if units is not None and units.kind == "word" and units.text.endswith("s"):
                ones = language.denominators.get(units.text, 10)
                if ones < 10:
                    return (_divide(top, tens + ones), self._skip_hyphen(after + 1) + 1) if 0 < top < tens else None
        if denominator is None or denominator.kind != "word" or denominator.text not in language.denominators:
            return None
        bottom = language.denominators[denominator.text]
        return (_divide(top, bottom), after + 1) if 0 < top < bottom else None

    def _read_small(self, index: int) -> tuple[int, int] | None:
        """A number below 100 in words."""
        token = self._get(index)
        if token is None or token.kind != "word" or token.text not in self.language.small:
            return None
        value = self.language.small[token.text]
        index += 1
        if 20 <= value < 100 and value % 10 == 0:
            step = self._skip_hyphen(index)
            if self._is(step, "word") and 0 < self.language.small.get(self.tokens[step].text, 0) < 10:
                return value + self.language.small[self.tokens[step].text], step + 1
        return value, index

    def _read_words(self, index: int) -> tuple[Number, int] | None:
        first = self.tokens[index]
        fraction = self._read_fraction(index)
        whole = self._read_whole(index)
        if fraction and (whole is None or fraction[1] >= whole[1]):
            value, after = fraction
            scaled = self._read_scale_word(after)
            scale = 1
            if scaled:
                scale, after = scaled
            number = Number(
                first.start,
                self.tokens[after - 1].end,
                value * scale,
                value,
                scale,
                False,
                scale == 1,
                scale > 1,
            )
            return number, after
        if whole is None:
            return None
        value, after, scale = whole
        mantissa = value / scale
        step = self._skip_hyphen(after)
        if self._is(step, "word", *self.language.points):
            decimals = self._read_decimals(step + 1)
            if decimals:
                digits, after = decimals
                value += Decimal(f"0.{digits}")
                mantissa = value
                scaled = self._read_scale_word(after)
                if scaled:
                    scale, after = scaled
                    value *= scale
        else:
            tail = self._read_joined_fraction(after) or self._read_unjoined_half(step)
            if tail:
                part, end = tail
                is_half = part == Decimal("0.5") and self.tokens[end - 1].text in self.language.halves
                scaled = self._read_scale_word(end)
                if scaled and scale == 1:
                    # "one and one-half million"
                    scale, end = scaled
                    mantissa = value + part
                    value = mantissa * scale
                elif is_half and scale > 1:
                    # "one million and a half"
                    mantissa += part
                    value += part * scale
                else:
                    value += part
                    mantissa = value
                after = end
        end = self.tokens[after - 1].end
        return Number(first.start, end, value, mantissa, scale, False, False, scale > 1), after

    def _read_unjoined_half(self, index: int) -> tuple[Decimal, int] | None:
        """German writes "zweieinhalb"."""
        if self._is(index, "word", "einhalb"):
            return Decimal("0.5"), index + 1
        return None

    def _read_scale_word(self, index: int) -> tuple[int, int] | None:
        step = self._skip_hyphen(index)
        token = self._get(step)
        if token is not None and token.kind == "word" and token.text in self.language.scales:
            return self.language.scales[token.text], step + 1
        return None

    def _read_decimals(self, index: int) -> tuple[str, int] | None:
        digits = ""
        while len(digits) < 8 and self._is(index, "word") and self.tokens[index].text in self.language.small:
            value = self.language.small[self.tokens[index].text]
            digits += str(value)
            index += 1
            step = self._skip_hyphen(index)
            if value >= 20 and self._is(step, "word") and self.language.small.get(self.tokens[step].text, 10) < 10:
                digits = str(int(digits) + self.language.small[self.tokens[step].text]).zfill(len(digits))
                index = step + 1
        return (digits, index) if digits else None

    def _read_whole(self, index: int) -> tuple[Decimal, int, int] | None:
        """
        Read a whole number in words.

        A word is added only if it fits below the last one: "two hundred" can go on with "five", but not with "three
        hundred", and "five" not with "six". That is what tells one number from two neighbours.
        :return: value, index behind the number, its last scale
        """
        language = self.language
        limit = index + MAX_TOKENS
        #: parts with a scale: (value, scale)
        parts: list[tuple[int, int]] = []
        current, room = 0, 0
        seen = False
        last_scale = 1
        token = self.tokens[index]
        if token.text in language.articles:
            step = self._skip_hyphen(index + 1)
            if not self._is(step, "word", *language.hundreds, *language.scales):
                return None
            current, index, seen, room = 1, step, True, 1
        elif token.text in language.mixed:
            value = language.mixed[token.text]
            scaled = self._read_scale_word(index + 1)
            if scaled:
                return value * scaled[0], scaled[1], scaled[0]
            return value, index + 1, 1
        elif token.text not in language.small and (
            token.text in language.halves or token.text in language.denominators
        ):
            return None
        end = index
        cursor = index
        while cursor < limit:
            step = self._skip_hyphen(cursor) if seen else cursor
            joined = False
            if seen and self._is(step, "word", *language.joiners):
                following = self._skip_hyphen(step + 1)
                if not self._is(following, "word"):
                    break
                if language.code == "en" and self._read_fraction(following):
                    break  # "twenty and one-hundredths"
                joined, step = True, following
            elif seen and self._is(step, "other", ",") and room >= 1000 and self._comma_goes_on(step + 1, room):
                step += 1
            token = self._get(step)
            if token is None or token.kind != "word":
                break
            word = token.text
            if word in language.small:
                value = language.small[word]
                if not seen:
                    current = value
                elif language.code == "de" and joined and 0 < current % 100 < 10 and 20 <= value < 100:
                    current += value  # "fünfundzwanzig"
                    value = 1
                elif value < room and (value or not seen):
                    if joined and self._starts_new_number(step, room, in_group=current > 0):
                        break
                    current += value
                else:
                    break
                room = _room_below(value)
            elif word in language.hundreds:
                if joined or current >= 100:
                    break
                current = (current or 1) * 100
                room = 100
            elif word in language.scales:
                if joined:
                    break
                scale = language.scales[word]
                if current == 0 and seen and not parts:
                    break
                lower = sum(value for value, part_scale in parts if part_scale < scale)
                upper = [part for part in parts if part[1] >= scale]
                if any(part[1] == scale for part in upper) or (not current and not lower and parts):
                    break
                parts = [*upper, ((current + lower or 1) * scale, scale)]
                current, room, last_scale = 0, scale, scale
            else:
                break
            seen = True
            cursor = end = step + 1
        if not seen or end == index:
            return None
        value = sum(part for part, _ in parts) + current
        return Decimal(value), end, last_scale if value % last_scale == 0 else 1

    def _starts_new_number(self, index: int, room: int, in_group: bool) -> bool:
        """
        After "and", "ten thousand and twenty thousand" has a second number, "two million and five" does not.
        :param in_group: inside a group such as "a hundred and fifty thousand" the scale applies to the whole group
        """
        language = self.language
        value, highest = 0, 0
        for step in range(index, min(index + 8, len(self.tokens))):
            token = self.tokens[step]
            if token.text in ("-", "‑", *language.joiners):
                continue
            if token.kind != "word":
                break
            if token.text in language.small:
                value += language.small[token.text]
            elif token.text in language.hundreds:
                value *= 100
            elif token.text in language.scales:
                highest = 0 if in_group else value * language.scales[token.text]
                break
            else:
                break
        return max(value, highest) >= room

    def _comma_goes_on(self, index: int, room: int) -> bool:
        """ "one million, two hundred thousand" """
        if not self._is(index, "word") or self.tokens[index].text not in self.language.small:
            return False
        if self.language.small[self.tokens[index].text] >= 100:
            # "setenta e quatro mil, seiscentos e seis"
            return not self._starts_new_number(index, room, in_group=False)
        for step in range(index + 1, min(index + 4, len(self.tokens))):
            word = self.tokens[step].text
            if word in self.language.hundreds or word in self.language.scales:
                return not self._starts_new_number(index, room, in_group=False)
        return False


def _divide(top: str | int, bottom: str | int) -> Decimal:
    with localcontext() as context:
        context.prec = PRECISION
        return Decimal(top) / Decimal(bottom)


def _room_below(value: int) -> int:
    """What can still be added behind a word: below 10 after "twenty", below 100 after "doscientos", nothing after "six"."""
    if value >= 100:
        return 100
    return 10 if value >= 20 and value % 10 == 0 else 0


def read_numbers(text: str, language: str, decimal: str | None = None) -> list[Number]:
    """Find all numbers of a text, ordinals included."""
    return NumberReader(text, language, decimal, everything=True).numbers


__all__ = ["Number", "NumberReader", "find_decimal_separator", "parse_digits", "read_numbers"]
