"""Dates in Portuguese, read with a grammar of their own: whatever isn't written as a date isn't returned.

- ``12 de março de 2024``, ``1º de janeiro de 1999``, ``25-mar-2024``;
- ``15 de fevereiro, 28 de abril e 17 de novembro de 1995``: the year holds for all of them;
- ``5 dias do mês de março de 2024``, ``primeiro de março do ano de dois mil e vinte e quatro``;
- ``01/03/2024``, ``1º.3.2024``, ``15-02-20``: day before month; ``2024-03-01``;
- ``Lei n.º 58/2019, de 8 de agosto``: the year is the one of the act.

A day without a year ("4 de julho") and a month ("maio de 2019") are only returned with ``strict=False``: the first in
the current year, the second as its first day. Periods ("30 dias"), version and article numbers are never dates.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime
from collections.abc import Generator
from typing import Any, Final

import regex as re

from lexnlp.extract.all_locales.languages import Locale
from lexnlp.extract.common.annotations.date_annotation import DateAnnotation
from lexnlp.extract.pt.number_words import WORD_NUMBER_PTN, compile_with_numbers, text_to_number

_MONTH_NUMBER: Final[dict[str, int]] = {
    **{"janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4, "maio": 5, "junho": 6},
    **{"julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12},
}
_MONTH_NUMBER_SHORT: Final[dict[str, int]] = {
    **{"jan": 1, "fev": 2, "mar": 3, "abr": 4, "mai": 5, "jun": 6},
    **{"jul": 7, "ago": 8, "set": 9, "out": 10, "nov": 11, "dez": 12},
}
#: Month names and abbreviations, longest first.
PT_MONTHS: Final[list[str]] = sorted([*_MONTH_NUMBER, *_MONTH_NUMBER_SHORT], key=lambda name: (-len(name), name))

MONTH_PTN: Final = rf"(?:{'|'.join(_MONTH_NUMBER)})(?!\w)"
_MONTH_SHORT_PTN: Final = rf"(?:{'|'.join(_MONTH_NUMBER_SHORT)})(?:\.|(?!\w))"
_DAY_PTN: Final = r"(?<![\d.,/-])\d{1,2}(?:\s?(?:[ºª°]\.?|\.[ºª°]|o(?!\w)))?"
_YEAR_PTN: Final = r"(?:\d{4}(?!\d)|[12]\.\d{3}(?!\d|[.,]\d))"
_FLAGS = re.IGNORECASE | re.UNICODE

# The year may be common to several days: the words between them are looked at afterwards.
_LONG_DATE_RE = compile_with_numbers(
    rf"""
    (?:(?P<day>{_DAY_PTN})(?:\s*\(\s*{WORD_NUMBER_PTN}\s*\))?|(?P<day_words>(?<!\w)primeiro(?!\w)|{WORD_NUMBER_PTN}))
    (?:\s+dias?)?\s*(?:(?:de|do\s+m[êe]s\s+de)\s+)?(?P<month>{MONTH_PTN})
    (?:(?:\s*,)?\s*(?:(?:de|do(?:\s+ano(?:\s+de)?)?)\s+)?
        (?:(?P<year>{_YEAR_PTN})|(?P<year_words>(?=dois\s+mil|mil\s+(?:nove|oito)cent){WORD_NUMBER_PTN})(?!\s+(?:reais|euros))))?
    """,
    re.VERBOSE,
)
_SHORT_DATE_RE = re.compile(
    rf"(?P<day>{_DAY_PTN})(?P<gap>\s+de\s+|[\s./-])(?P<month>{_MONTH_SHORT_PTN})(?:\s+de\s+|\s*[\s./-]\s*)(?P<year>\d{{4}}|\d{{2}})(?![\d/])",
    _FLAGS,
)
_NUMERIC_DATE_RE = re.compile(
    r"(?<![\d.,/-])(?:(?P<day>\d{1,2})[ºª°]?(?P<separator>\s?[./-]\s?)(?P<month>\d{1,2})(?P=separator)(?P<year>\d{4}|\d{2})"
    r"|(?P<year>\d{4})(?P<separator>[/-])(?P<month>\d{2})(?P=separator)(?P<day>\d{2}))"
    r"(?!\d|[./-]\d|,\d|[ºª°%])"
)
_MONTH_OF_YEAR_RE = re.compile(rf"(?<!\w)(?P<month>{MONTH_PTN})(?:\s+de\s+|/|\s+)(?P<year>\d{{4}})(?![\d/])", _FLAGS)

_SHARED_YEAR_GAP_RE = re.compile(r"\s*(?:,|e|a|ou|,\s*e|até|/)\s*(?:(?:de|a|em|o\s+dia|dia)\s+)?", _FLAGS)
# "Lei n.º 58/2019, de 8 de agosto", "Decreto-Lei n.º 74-B/2023, de 28 de agosto"
_ACT_BEFORE_RE = re.compile(r"\d(?:-\p{Lu}{1,2})?/(?P<year>\d{4}|\d{2})(?:/\p{Lu})?\s*,\s*de\s+$")
_NOT_A_DATE_BEFORE_RE = re.compile(
    r"(?:vers[ãa]o|v\.|item|itens|subitem|cl[áa]usulas?|arts?\.?|artigos?|n\.?\s?[º°o]\.?|se[çc][ãa]o|anexo|cap[íi]tulo)\s*$",
    _FLAGS,
)
# Two digits of a year behind full stops are usual in citations of the official journals only: "DJ de 10.3.98"
_JOURNAL_BEFORE_RE = re.compile(
    r"(?:DJ[eU]?|DOU|DOE|julgad[oa]|publicad[oa]|j\.|data)[\s,]*(?:(?:de|em|no\s+dia)\s+)?$", _FLAGS
)
_EARLIEST_YEAR: Final = 1000


class PtDateParser:
    """Reads the dates of Portuguese texts. It keeps no state between calls."""

    def __init__(self, text: str | None = None, locale: Locale | None = None):
        """
        Parameters:
            text: read by the methods which are called without a text
            locale: its language is put on the annotations
        """
        self.text = text
        self.locale = locale or Locale("pt-BR")

    @staticmethod
    def _coerce_year(raw: str) -> int | None:
        """Read a year in digits; 00 to 49 are 2000 to 2049, and 50 to 99 are 1950 to 1999."""
        digits = raw.replace(".", "")
        if not digits.isdecimal():
            return None
        year = int(digits)
        if len(digits) > 2:
            return year
        return 2000 + year if year < 50 else 1900 + year

    @staticmethod
    def _build_date(day: int, month: int, year: int | None) -> datetime.datetime | None:
        """Return the date, or None if the calendar has no such day. Without a year it is one of the current year."""
        year = datetime.datetime.now().year if year is None else year
        try:
            return datetime.datetime(year, month, day)
        except ValueError:
            return None

    def _find_long_dates(self, text: str, strict: bool) -> list[tuple[int, int, datetime.datetime]]:
        """ "12 de março de 2024", in words too, with a year which is shared or taken from an act."""
        found = []
        following: tuple[int, int | None] = (-1, None)  # start and year of the date behind the current one
        for match in reversed(list(_LONG_DATE_RE.finditer(text))):
            day = _read_day(match)
            if day is None:
                continue
            year = None
            if match["year"]:
                year = self._coerce_year(match["year"])
            elif match["year_words"]:
                year = int(text_to_number(match["year_words"]) or 0)
            elif following[1] and _SHARED_YEAR_GAP_RE.fullmatch(text, match.end(), following[0]):
                year = following[1]
            elif act := _ACT_BEFORE_RE.search(text, max(0, match.start() - 30), match.start()):
                year = self._coerce_year(act["year"])
            following = (match.start(), year)
            if strict and year is None:
                continue
            date = self._build_date(day, _MONTH_NUMBER[match["month"].lower()], year)
            if date and (year is None or year >= _EARLIEST_YEAR):
                found.append((match.start(), match.end(), date))
        return found

    def _find_short_dates(self, text: str) -> list[tuple[int, int, datetime.datetime]]:
        """ "25-mar-2024" and "25 mar. 24\""""
        found = []
        for match in _SHORT_DATE_RE.finditer(text):
            day = _read_day(match)
            month = _MONTH_NUMBER_SHORT[match["month"].lower().rstrip(".")]
            if len(match["year"]) == 2 and match["gap"] not in {"/", "-"}:
                continue
            date = self._build_date(day, month, self._coerce_year(match["year"])) if day else None
            if date:
                found.append((match.start(), match.end(), date))
        return found

    def _find_numeric_dates(self, text: str) -> list[tuple[int, int, datetime.datetime]]:
        """ "01/03/2024", "1º.3.2024", "2024-03-01\""""
        found = []
        for match in _NUMERIC_DATE_RE.finditer(text):
            before = text[max(0, match.start() - 25) : match.start()]
            if _NOT_A_DATE_BEFORE_RE.search(before):
                continue
            short_year = len(match["year"]) == 2
            if short_year and match["separator"].strip() == "." and not _JOURNAL_BEFORE_RE.search(before):
                continue  # a section or a version: 1.2.10
            if short_year and match["separator"].strip() == "-" and len(match["day"] + match["month"]) < 4:
                continue
            date = self._build_date(int(match["day"]), int(match["month"]), self._coerce_year(match["year"]))
            if date and date.year >= _EARLIEST_YEAR:
                found.append((match.start(), match.end(), date))
        return found

    def _find_months(self, text: str) -> list[tuple[int, int, datetime.datetime]]:
        found = []
        for match in _MONTH_OF_YEAR_RE.finditer(text):
            date = self._build_date(1, _MONTH_NUMBER[match["month"].lower()], int(match["year"]))
            if date and date.year >= _EARLIEST_YEAR:
                found.append((match.start(), match.end(), date))
        return found

    def get_date_annotations(
        self, text: str | None = None, locale: Locale | None = None, strict: bool = True
    ) -> Generator[DateAnnotation]:
        """
        Yield the dates in ``text`` in reading order.

        Parameters:
            text: defaults to the text given to the parser
            locale: its language is put on the annotations
            strict: leave out dates without a year and months without a day
        """
        text = self.text if text is None else text
        if text is None:
            raise RuntimeError("Define text and language.")
        language = (locale.language if locale else "") or self.locale.language
        found = [*self._find_long_dates(text, strict), *self._find_short_dates(text), *self._find_numeric_dates(text)]
        if not strict:
            found += self._find_months(text)
        position = 0
        for start, end, date in sorted(found, key=lambda item: (item[0], -item[1])):
            if start >= position:
                position = end
                yield DateAnnotation(coords=(start, end), date=date, text=text[start:end], locale=language)

    def get_dates(self, text: str | None = None, locale: Locale | None = None) -> Generator[dict[str, Any]]:
        """Yield the dates as dictionaries, with those which lack a day or a year (see the module's description)."""
        for ant in self.get_date_annotations(text, locale, strict=False):
            yield {
                "location_start": ant.coords[0],
                "location_end": ant.coords[1],
                "value": ant.date,
                "source": ant.text,
            }

    def get_date_list(self, text: str | None = None, locale: Locale | None = None) -> list[dict[str, Any]]:
        """Return the results of :meth:`get_dates` as a list."""
        return list(self.get_dates(text, locale))

    def get_date_annotation_list(
        self, text: str | None = None, locale: Locale | None = None, strict: bool = True
    ) -> list[DateAnnotation]:
        """Return the results of :meth:`get_date_annotations` as a list."""
        return list(self.get_date_annotations(text, locale, strict))


def _read_day(match: re.Match[str]) -> int | None:
    if match["day"]:
        return int(re.match(r"\d+", match["day"]).group())
    if match["day_words"].lower() == "primeiro":
        return 1
    day = text_to_number(match["day_words"])
    return int(day) if day is not None and day == int(day) and 1 <= day <= 31 else None


parser = PtDateParser()

get_dates = parser.get_dates
get_date_list = parser.get_date_list
get_date_annotations = parser.get_date_annotations
get_date_annotation_list = parser.get_date_annotation_list


__all__ = [
    "MONTH_PTN",
    "PT_MONTHS",
    "DateAnnotation",
    "PtDateParser",
    "get_date_annotation_list",
    "get_date_annotations",
    "get_date_list",
    "get_dates",
    "parser",
]
