"""
Date extraction for Spanish.

The dates are found with a grammar of the forms used in Spanish legal texts, not with a free search:

- "1 de marzo de 2024", "1º de enero de 1999", "quince (15) de marzo del año 2024";
- "a uno de marzo de dos mil veinticuatro", "a los 15 días del mes de marzo de 2024";
- "marzo 1, 2024", "marzo 1 de 2024", "5-mar-2024", "05/MAR/2024";
- "01/03/2024", "1.3.2024", "01-03-24", "2024-03-01".

"30 días" is a duration and "versión 1.2.10" or "artículo 1.2.2020" are numbers: neither is a date. A date without a
year takes the year of the next date in an enumeration ("15 de febrero y 28 de abril de 1995") or that of the act it
belongs to ("Ley Orgánica 3/2018, de 5 de diciembre"). Any other is reported only with ``strict=False``, in the current
year. So are months ("marzo de 2024"), as their first day.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime
from collections.abc import Iterator
from typing import Any

import regex as re

from lexnlp.extract.all_locales.languages import Locale
from lexnlp.extract.common.annotations.date_annotation import DateAnnotation
from lexnlp.extract.common.dates import DateParser
from lexnlp.extract.es.number_words import parse_number_words

_MONTHS = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}
_SHORT_MONTHS = {
    "ene": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "sept": 9,
    "sep": 9,
    "set": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12,
}
ES_MONTHS = sorted([*_MONTHS, *_SHORT_MONTHS], key=lambda month: (-len(month), month))

# Regions which write the month first in numbers: "03/01/2024" is the first of March (CLDR, es_PR and es_PA)
MONTH_FIRST_REGIONS = frozenset(["PR", "PA"])

_MONTH_PTN = "|".join(_MONTHS)
_SHORT_MONTH_PTN = "|".join(_SHORT_MONTHS)
_DAY_WORD_PTN = (
    r"primero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|diecis[eé]is|"
    r"diecisiete|dieciocho|diecinueve|veinte|veinti[uú]no?|veintid[oó]s|veintitr[eé]s|veinticuatro|veinticinco|"
    r"veintis[eé]is|veintisiete|veintiocho|veintinueve|treinta(?:\s++y\s++uno?)?"
)
_DAY_PTN = (
    rf"(?:(?P<day>[0-3]?\d)(?:\s?[º°]|\.º|o|ro|er)?|(?P<day_word>{_DAY_WORD_PTN})(?!\w))"
    rf"(?:\s*+\(\s*+(?:[0-3]?\d|{_DAY_WORD_PTN})\s*+\))?"
)
_YEAR_WORD_PTN = (
    r"(?:dos\s++mil(?:\s++(?:veinti\w{3,6}|treinta(?:\s++y\s++\w{3,6})?|\w{3,10}))?"
    r"|mil\s++(?:ochocientos|novecientos)(?:\s++(?:(?:treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa)"
    r"(?:\s++y\s++\w{2,6})?|\w{3,10}))?)"
)
_YEAR_PTN = (
    rf"(?:(?P<year>[12]\d{{3}}|[12]\.\d{{3}})(?!\d|[.,/]\d)|(?P<year_word>{_YEAR_WORD_PTN})(?!\w))"
    rf"(?:\s*+\(\s*+(?:[12]\.?\d{{3}}|{_YEAR_WORD_PTN})\s*+\))?"
)
_YEAR_LINK_PTN = r"(?:\s*+,?\s*+(?:de\s++este\s++|del?\s++)?(?:a[ñn]o\s++)?(?:de\s++)?)"

# "1 de marzo de 2024", "15 días del mes de marzo del año dos mil veinticuatro", "1 de marzo"
_LONG_RE = re.compile(
    rf"(?<![\w/]|\d[.,-]){_DAY_PTN}(?:\s++|(?<=[º°]))(?:d[ií]as?\s++)?(?:del\s++mes\s++)?(?:de\s++)?"
    rf"(?P<month>{_MONTH_PTN}|(?:{_SHORT_MONTH_PTN})(?=\.?\s++(?:del?\s++)?[12]\d{{3}}))(?:\.|(?!\w))"
    rf"(?:{_YEAR_LINK_PTN}{_YEAR_PTN})?",
    re.IGNORECASE,
)
# "marzo 1, 2024", "marzo 1 de 2024", "marzo 1º"
_MONTH_FIRST_RE = re.compile(
    rf"(?<!\w)(?P<month>{_MONTH_PTN})\s++{_DAY_PTN}(?:\s*+,\s*+|\s++del?\s++|\s++){_YEAR_PTN}", re.IGNORECASE
)
# "5-mar-2024", "05/MAR/2024", "5 mar 2024"
_SHORT_RE = re.compile(
    rf"(?<![\w/]|\d[.,-])(?P<day>[0-3]?\d)\s?[-/.]\s?(?P<month>{_MONTH_PTN}|{_SHORT_MONTH_PTN})\.?\s?[-/.]\s?"
    r"(?P<year>[12]\d{3}|\d{2})(?![\w/]|[.,-]\d)",
    re.IGNORECASE,
)
_NUMERIC_RE = re.compile(
    r"(?<![\w/.,-])(?:(?P<first>[0-3]?\d)(?P<separator>\s?[/.-]\s?)(?P<second>[0-3]?\d)(?P=separator)"
    r"(?P<year>[12]\d{3}|\d{2})|(?P<year>[12]\d{3})(?P<separator>[/.-])(?P<month>[01]?\d)(?P=separator)(?P<day>[0-3]?\d))"
    r"(?!\d|[/-]\w|[.,]\d|[^\W\dT])"
)
# "marzo de 2024", "marzo 2024"
_MONTH_YEAR_RE = re.compile(
    rf"(?<!\w)(?P<month>{_MONTH_PTN})(?:\s++del?\s++(?:a[ñn]o\s++)?|\s++){_YEAR_PTN}", re.IGNORECASE
)

# numbers of sections and versions, which may look like "1.2.2020"
_CODE_BEFORE_RE = re.compile(
    r"(?<!\w)(?:versi[oó]n(?:es)?|vers\.|v\.?|art[ií]culos?|arts?\.|apartados?|cl[aá]usulas?|secci[oó]n|anexos?|punto|IP)"
    r"\s?(?:n\.?\s?[º°]\s?)?\Z",
    re.IGNORECASE,
)
# "Ley Orgánica 3/2018, de 5 de diciembre": the year stands in the number of the act
_ACT_BEFORE_RE = re.compile(
    r"(?:\d/(?P<year>(?:19|20)\d{2})|(?<![\d/])(?P<year>(?:19|20)\d{2})/\d{1,4}(?:/\p{Lu}{2,3})?),?\s++de(?:l\s++d[ií]a)?\s++\Z"
)
_LIST_GAP_RE = re.compile(
    r"\s*+[,;]?\s*+(?P<range>al?\s++(?:el\s++)?|hasta\s++el\s++)?(?:[yeo]\s++)?(?:(?:el|del?)\s++)?"
)


class ESDateParser(DateParser):
    """
    Finds dates with regular expressions; keeps the interface of :class:`DateParser`.

    The region of `locale` matters for dates in digits only, see :data:`MONTH_FIRST_REGIONS`.
    """

    DEFAULT_DATEPARSER_SETTINGS = {"PREFER_DAY_OF_MONTH": "first", "STRICT_PARSING": False, "DATE_ORDER": "DMY"}

    def __init__(
        self,
        text: str | None = None,
        locale: Locale = Locale("es-ES"),
        dateparser_settings: dict[str, Any] | None = None,
        enable_classifier_check: bool = False,
        classifier_model: Any | None = None,
        classifier_threshold: float = 0.5,
    ):
        super().__init__(
            [], text, locale, dateparser_settings, enable_classifier_check, classifier_model, classifier_threshold
        )

    def _new_session(self, text: str | None, locale: Locale | None) -> "ESDateParser":
        session = super()._new_session(text, locale)
        if locale and locale.region:
            session.locale.region = locale.region
        return session

    @staticmethod
    def _get_year(match: re.Match) -> int | None:
        groups = match.groupdict()
        if year := groups.get("year"):
            number = int(year.replace(".", ""))
            # two digits: 1970 to 2069, as in POSIX
            return number if number >= 100 else number + (1900 if number >= 70 else 2000)
        if words := groups.get("year_word"):
            try:
                return parse_number_words(words)
            except ValueError:
                return None
        return None

    @staticmethod
    def _get_day(match: re.Match) -> int:
        if word := match.group("day_word"):
            return 1 if word.lower() == "primero" else parse_number_words(word)
        return int(match.group("day"))

    @staticmethod
    def _get_month(name: str) -> int:
        name = name.lower()
        return _MONTHS.get(name) or _SHORT_MONTHS[name]

    @staticmethod
    def _make_date(year: int, month: int, day: int) -> datetime.datetime | None:
        try:
            return datetime.datetime(year, month, day)
        except ValueError:
            return None

    def _get_numeric_date(self, match: re.Match) -> datetime.datetime | None:
        year = self._get_year(match)
        if match.group("first") is None:
            return self._make_date(year, int(match.group("month")), int(match.group("day")))
        if len(match.group("year")) == 2 and "." in match.group("separator"):
            return None  # "1.2.10" is rather a number of a section
        if _CODE_BEFORE_RE.search(self.text, max(0, match.start() - 25), match.start()):
            return None
        day, month = int(match.group("first")), int(match.group("second"))
        if self.locale.region in MONTH_FIRST_REGIONS:
            day, month = month, day
        # "03/25/2024" can be read in one way only
        return self._make_date(year, month, day) or self._make_date(year, day, month)

    def _find_dates(self, strict: bool) -> Iterator[tuple[int, int, datetime.datetime]]:
        """Yield start, end and value of the dates in no particular order; they may overlap."""
        text = self.text
        for match in _NUMERIC_RE.finditer(text):
            if date := self._get_numeric_date(match):
                yield *match.span(), date
        for match in _SHORT_RE.finditer(text):
            if date := self._make_date(
                self._get_year(match), self._get_month(match.group("month")), int(match.group("day"))
            ):
                yield *match.span(), date
        for match in _MONTH_FIRST_RE.finditer(text):
            year = self._get_year(match)
            if year and (date := self._make_date(year, self._get_month(match.group("month")), self._get_day(match))):
                yield *match.span(), date
        yield from self._find_long_dates(strict)
        if not strict:
            for match in _MONTH_YEAR_RE.finditer(text):
                year = self._get_year(match)
                if year and (date := self._make_date(year, self._get_month(match.group("month")), 1)):
                    yield *match.span(), date

    def _find_long_dates(self, strict: bool) -> Iterator[tuple[int, int, datetime.datetime]]:
        text = self.text
        next_start = next_year = next_month = None
        for match in reversed(list(_LONG_RE.finditer(text))):
            start, end = match.span()
            day, month = self._get_day(match), self._get_month(match.group("month"))
            year = self._get_year(match)
            if year is None:
                end = match.end("month")
                act = _ACT_BEFORE_RE.search(text, max(0, start - 20), start)
                gap = _LIST_GAP_RE.fullmatch(text, end, next_start) if next_start is not None else None
                if act:
                    year = int(act.group("year"))
                elif gap and next_year:
                    # "del 1 de diciembre al 31 de enero de 2024" begins in 2023
                    year = next_year - 1 if gap.group("range") and month > next_month else next_year
                next_start, next_year, next_month = start, year, month
                if year is None:
                    if strict:
                        continue
                    year = datetime.date.today().year
            else:
                next_start, next_year, next_month = start, year, month
            if date := self._make_date(year, month, day):
                yield start, end, date

    def _extract_annotations(self, strict: bool) -> Iterator[DateAnnotation]:
        # the longest dates come first and win over the ones inside them, as in the other languages
        taken: list[tuple[int, int]] = []
        found = sorted(self._find_dates(strict), key=lambda item: (item[0], -item[1]))
        annotations = []
        for start, end, date in found:
            if taken and start < taken[-1][1]:
                continue
            taken.append((start, end))
            annotations.append(
                DateAnnotation(coords=(start, end), date=date, text=self.text[start:end], locale=self.locale.language)
            )
        self.dates = [(annotation.text, annotation.date) for annotation in annotations]
        annotations.sort(key=lambda annotation: annotation.coords[0] - annotation.coords[1])
        yield from annotations

    def get_date_list(self, text: str | None = None, locale: Locale | None = None) -> list[dict[str, Any]]:
        return list(self.get_dates(text, locale))


parser = ESDateParser(
    enable_classifier_check=False,
    locale=Locale("es-ES"),
    dateparser_settings={"PREFER_DAY_OF_MONTH": "first", "STRICT_PARSING": False, "DATE_ORDER": "DMY"},
)


get_dates = parser.get_dates

get_date_list = parser.get_date_list

get_date_annotations = parser.get_date_annotations

get_date_annotation_list = parser.get_date_annotation_list
