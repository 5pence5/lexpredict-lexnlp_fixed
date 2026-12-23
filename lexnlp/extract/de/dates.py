"""Date extraction for German.

"01.02.2020", "1. 3. 2024", "1. März 2024", "15. Jänner 2024", "ersten März zweitausendzwanzig", "2020-03-01",
"3/12/2020". The day comes before the month; a month above 12 shows that a date was written the other way round. "März 2024" is the
first day of the month.

A date without a year ("am 1. März") is not reported, because its year would be a guess, and neither are versions and
section numbers ("1.2.10", "Ziffer 3.4.12"). A year of two digits needs a day and a month of two digits ("01.02.20") or
a word like "vom" before it ("v. 1.2.20").
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime
import os
from collections.abc import Generator
from typing import Any

import regex as re

from lexnlp.extract.all_locales.languages import Locale
from lexnlp.extract.common.annotations.date_annotation import DateAnnotation
from lexnlp.extract.de.date_model import DATE_MODEL_CHARS, DE_ALPHA_CHAR_SET, MONTH_NAMES
from lexnlp.extract.de.de_date_parser import DeDateParser
from lexnlp.extract.de.number_words import number_reader
from lexnlp.ml.model_io import load_bundled_model

MODULE_PATH = os.path.dirname(os.path.abspath(__file__))

_MONTHS = {
    **{name.lower(): number for number, name in enumerate(MONTH_NAMES, 1)},
    **{"jänner": 1, "jaenner": 1, "feber": 2, "maerz": 3},
}
_ABBREVIATED_MONTHS = {
    **{"jan": 1, "jän": 1, "feb": 2, "mär": 3, "mrz": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9},
    **{"okt": 10, "nov": 11, "dez": 12},
}
_ROMAN_MONTHS = {
    r: n for n, r in enumerate(["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"], 1)
}
_WRITTEN_DAYS = {
    word: number
    for number, word in enumerate(
        [
            "erst",
            "zweit",
            "dritt",
            "viert",
            "fünft",
            "sechst",
            "siebt",
            "acht",
            "neunt",
            "zehnt",
            "elft",
            "zwölft",
            "dreizehnt",
            "vierzehnt",
            "fünfzehnt",
            "sechzehnt",
            "siebzehnt",
            "achtzehnt",
            "neunzehnt",
            "zwanzigst",
            "einundzwanzigst",
            "zweiundzwanzigst",
            "dreiundzwanzigst",
            "vierundzwanzigst",
            "fünfundzwanzigst",
            "sechsundzwanzigst",
            "siebenundzwanzigst",
            "achtundzwanzigst",
            "neunundzwanzigst",
            "dreißigst",
            "einunddreißigst",
        ],
        1,
    )
}
_WRITTEN_DAYS.update({"siebent": 7, "dreissigst": 30, "einunddreissigst": 31, "fuenft": 5, "zwoelft": 12})

# Two-digit years up to this one belong to the 21st century
_LAST_SHORT_YEAR = 40


def _alternatives(words) -> str:
    return "|".join(sorted(words, key=lambda w: (-len(w), w)))


_MONTH = rf"(?P<month>{_alternatives(_MONTHS)}|(?:{_alternatives(_ABBREVIATED_MONTHS)})(?:\.|(?=\s)))"
_YEAR = r"(?P<year>(?:1[4-9]|20|21)\d\d|['’]?\d\d)"
_WRITTEN_YEAR = r"(?P<written_year>(?:ein)?tausend\w{0,60}|zweitausend\w{0,40}|neunzehnhundert\w{0,40})"

_DATE_RE = re.compile(
    rf"""
    (?:(?<=\.\d{{4}}[-/]|\p{{L}}/)(?=\d)|(?<![\w§]|[\w)][.,/:-]|\d\s[./-]\s?))
    (?:
        (?P<iso_year>(?:1[5-9]|20)\d\d)(?P<sep>[-/])(?P<number>\d\d?)(?P=sep)(?P<day>\d\d?)(?:(?=T\d\d:)|(?!\w))
    |
        (?P<day>\d\d?)\.\s{{0,2}}(?P<number>\d\d?)\.\s{{0,2}}{_YEAR}
    |
        (?P<day>\d\d?)(?P<sep>[-/–])(?P<number>\d\d?)(?P=sep){_YEAR}
    |
        (?P<day>\d\d?)\.\s{{0,2}}(?P<roman>x?(?:v?i{{1,3}}|i?v|ix)|xi{{0,2}})\.\s{{0,2}}(?P<year>(?:1[5-9]|20)\d\d)
    |
        (?:(?:(?P<day>\d\d?)(?:\.|\s)|(?P<written_day>{_alternatives(_WRITTEN_DAYS)})e[nrs]?\s)\s{{0,20}})?
        {_MONTH}
        (?:\s{{1,20}}|,\s|(?<=\.))(?:(?:im\s+jahre?|anno)\s+)?(?:{_YEAR}|{_WRITTEN_YEAR})
    )
    (?!(?!T\d\d:)\w|[%€$]|(?:\.|\.?[-/])\d(?!\d?\.\s?\d)|,\d|(?<!\d\d\d\d)\s?(?:€|EUR\b|Euro\b))
    """,
    re.IGNORECASE | re.VERBOSE,
)
_CUE_RE = re.compile(
    r"(?<!\w)(?:am|vom|v\.|den|bis|bis\s+zum|zum|seit|ab|per|datum|dat\.|stand|geb\.|geboren)\s?:?\s*$",
    re.IGNORECASE,
)


class GermanDateParser(DeDateParser):
    """Finds dates by their written form. ``strict`` has no effect, because every date has at least month and year."""

    def get_date_annotations(
        self, text: str | None = None, locale: Locale | None = None, strict: bool = True
    ) -> Generator[DateAnnotation]:
        """Yield dates in the order of the text; ``date`` is a datetime at midnight."""
        text = self.text if text is None else text
        language = (locale.language if locale else None) or self.locale.language
        for match in _DATE_RE.finditer(text or ""):
            date = _get_date(text, match)
            if date:
                yield DateAnnotation(coords=match.span(), date=date, text=match.group(), locale=language)

    def get_date_list(self, text: str | None = None, locale: Locale | None = None) -> list[dict[str, Any]]:
        return list(self.get_dates(text, locale))


def _get_date(text: str, match: re.Match) -> datetime.datetime | None:
    groups = match.groupdict()
    day = int(groups["day"] or _WRITTEN_DAYS.get((groups["written_day"] or "").lower(), 1))
    has_day = bool(groups["day"] or groups["written_day"])
    if groups["number"]:
        month = int(groups["number"])
    elif groups["roman"]:
        month = _ROMAN_MONTHS.get(groups["roman"].lower(), 0)
    else:
        name = groups["month"].lower().rstrip(".")
        month = _MONTHS.get(name) or _ABBREVIATED_MONTHS[name]
        if not has_day and name in _ABBREVIATED_MONTHS and not groups["month"].endswith("."):
            return None
    if groups["written_year"]:
        year_text = groups["written_year"]
        if year_text.lower().startswith("tausend"):
            year_text = "ein" + year_text
        value = number_reader.convert(year_text)
        if value is None or value != int(value):
            return None
        year = int(value)
    else:
        year = int((groups["iso_year"] or groups["year"]).lstrip("'’"))
        if year < 100:
            if not _is_short_year(text, match, has_day):
                return None
            year += 2000 if year <= _LAST_SHORT_YEAR else 1900
    if groups["sep"] == "/" and groups["year"] and month > 12 >= day:
        day, month = month, day
    try:
        return datetime.datetime(year, month, day)
    except ValueError:
        return None


def _is_short_year(text: str, match: re.Match, has_day: bool) -> bool:
    if not has_day:
        return False
    if match.group("month") or (len(match.group("day")) == 2 and len(match.group("number")) == 2):
        return True
    return bool(_CUE_RE.search(text[max(0, match.start() - 20) : match.start()]))


parser = GermanDateParser(
    DATE_MODEL_CHARS,
    enable_classifier_check=False,
    locale=Locale("de-DE"),
    dateparser_settings={"PREFER_DAY_OF_MONTH": "first", "STRICT_PARSING": False, "DATE_ORDER": "DMY"},
    alphabet_character_set=DE_ALPHA_CHAR_SET,
    count_words=True,
    feature_window=0,
)


def __getattr__(name: str) -> Any:
    # Only the training code in dates_de_classifier needs the model, and it takes long to load
    if name == "MODEL_DATE":
        model = load_bundled_model(os.path.join(MODULE_PATH, "./date_model.pickle"))
        globals()[name] = model
        return model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


get_dates = parser.get_dates

get_date_list = parser.get_date_list

get_date_annotations = parser.get_date_annotations

get_date_annotation_list = parser.get_date_annotation_list
