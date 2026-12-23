"""
Date extraction
Dates parser based on dateparser package
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# pylint: disable=bare-except,broad-except,unused-argument
import copy
import datetime
import logging
import re
import string
import threading
from collections.abc import Generator
from importlib import import_module
from typing import Any

import dateparser
from dateparser.search import search_dates

from lexnlp.extract.all_locales.languages import Locale
from lexnlp.extract.common.annotations.date_annotation import DateAnnotation
from lexnlp.extract.common.dates_classifier_model import get_date_features

LOGGER = logging.getLogger(__name__)

#: ``dateparser.search`` keeps the language of the call in progress on a
#: module-level singleton, so two threads searching in different languages
#: overwrite each other. It is pure Python and holds the GIL throughout, so
#: serialising it costs no parallelism.
_DATEPARSER_SEARCH_LOCK = threading.RLock()

#: No date is written as this many digits in a row, but dateparser's patterns
#: take quadratic time on such runs (seconds for a thousand digits).
_LONG_DIGIT_RUN_RE = re.compile(r"\d{25,}")


class LocaleInfoImport:
    def __init__(self, locale):
        try:
            module = import_module("dateparser.data.date_translation_data." + locale.language)
            data_dict = module.info
            if data_dict.get("locale_specific", None) and locale.get_locale() in data_dict["locale_specific"]:
                self.date_order = data_dict["locale_specific"][locale.get_locale()]["date_order"]
            else:
                self.date_order = data_dict["date_order"]
        except ModuleNotFoundError:
            self.date_order = "MDY"


class DateParser:
    """
    Dates parser based on dateparser package
    """

    BAD_FULL_RE = re.compile(r"\d+\W?|(?:\d+\.? )?die|so|\d+ und \d+|die in einem", re.I)
    BAD_PARTIAL_RE = re.compile("[%s]" % re.escape(re.sub("[.,-:]", "", string.punctuation)))
    TRAILING_WORD_RE = re.compile(r"(?<=\d)[\s,]+(?:am|an|ab|im|in|zu|so|die|y|o|a|e|de|en|em)$", re.I)
    # "de 16 de julho de 2015", "10 Am 7. Dezember 2016": up to the preposition the text is not the date's own
    LEADING_WORDS_RE = re.compile(
        r"(?:(?:\d{1,3}\W?|de|y|e|a),?\s+)*?(?:em|de|do|da|no|na|a|e|en|del|el|al|y|am|vom|zum|den|dem|der)\s+"
        r"(?=\d{1,2}(?:[/.\-]\d|\W{0,2}\s*(?:de\s+)?[^\W\d_]{3}))",
        re.I,
    )
    # A piece of a longer number: "9-34.2016.7.09.0009"
    INSIDE_NUMBER_RE = re.compile(r"\d[.\-/]$")
    DEFAULT_DATEPARSER_SETTINGS = {"PREFER_DAY_OF_MONTH": "first", "STRICT_PARSING": False}

    def __init__(
        self,
        characters: list[str],
        text: str | None = None,
        locale: Locale = Locale("en-US"),
        dateparser_settings: dict[str, Any] | None = None,
        enable_classifier_check: bool = True,
        classifier_model: Any | None = None,
        classifier_threshold: float = 0.5,
        alphabet_character_set: set[str] | None = None,
        count_words=False,
        feature_window=5,
    ):
        """
        :param locale: locale object with language code and locale code
        :param enable_classifier_check: bool - enable date check using classifier model
        :param classifier_model: obj - classifier itself
        :param classifier_threshold: float 0<x<1 - min value to predict date
        :param dateparser_settings: dict - settings for dateparser
        """
        self.characters = characters
        self.count_words = count_words
        self.alphabet_character_set = alphabet_character_set
        self.locale = locale
        self.text = text
        self.dates = []
        self.enable_classifier_check = enable_classifier_check
        self.classifier_model = classifier_model
        self.classifier_threshold = classifier_threshold
        self.dateparser_settings = dateparser_settings or self.DEFAULT_DATEPARSER_SETTINGS
        self.feature_window = feature_window

    def get_dateparser_dates(self, text: str | None, strict: bool) -> list[tuple[str, datetime.datetime]]:
        """
        Extract possible dates with dateparser
        """
        text = text or self.text
        # INFO: 'DATE_ORDER': 'DMY' prevents parsing date like 2004-12-13T00:00:00Z,
        #  use SKIP_TOKENS setting if needed along with DATE_ORDER
        settings = {
            **self.dateparser_settings,
            "STRICT_PARSING": strict,
            "DATE_ORDER": LocaleInfoImport(self.locale).date_order,
        }
        if text:
            text = _LONG_DIGIT_RUN_RE.sub(lambda run: "x" * len(run.group()), text)
        with _DATEPARSER_SEARCH_LOCK:
            dates = search_dates(text, languages=[self.locale.language], settings=settings)
        return [(source, date) for source, date in dates or [] if not self._is_relative(source, date)]

    def _is_relative(self, source: str, date: datetime.datetime) -> bool:
        """
        dateparser counts "5 dias", "13d-3" and "10:30" from the current day or from the previous date
        """
        if date.microsecond:  # only the clock gives these
            return True
        settings = {"PARSERS": ["relative-time"]}
        return dateparser.parse(source, languages=[self.locale.language], settings=settings) is not None

    def _new_session(self, text: str | None, locale: Locale | None) -> "DateParser":
        """
        Return a copy of this parser that owns the state of a single extraction.

        The locale modules publish one shared parser instance, and extraction
        keeps its text, candidate dates and language on ``self``. Working on a
        copy stops concurrent (or merely interleaved) calls from reading each
        other's documents.
        """
        session = copy.copy(self)
        session.locale = copy.copy(self.locale)
        session.dates = []
        if text is not None:
            session.text = text.replace("\n", " ")
        if locale and locale.language:
            session.locale.language = locale.language
        return session

    def get_extra_dates(self, strict: bool):
        """
        Add custom search logic; use self.TEXT, self.LANGUAGE, self.DATES; update self.DATES
        :return: None
        """
        # self.DATES += (custom logic)

    def trim_end(self, start: int, end: int) -> int:
        """
        dateparser takes the preposition or conjunction behind a date for a part of it
        :return: end of the date without that word
        """
        match = self.TRAILING_WORD_RE.search(self.text, start, end)
        return match.start() if match else end

    def trim_start(self, start: int, end: int) -> int:
        """
        :return: start of the date without the prepositions, and the number of another clause, in front of it
        """
        match = self.LEADING_WORDS_RE.match(self.text, start, end)
        return match.end() if match else start

    def passed_general_check(self, date_str: str, _date):
        """
        Apply custom checks like for unwanted symbols in a date
        """
        return not (self.BAD_FULL_RE.fullmatch(date_str) or self.BAD_PARTIAL_RE.search(date_str))

    def passed_classifier_check(self, location_start, location_end):
        """
        Use pre-trained classifier model to predict whether a date has right format
        Should be pluggable as it takes 90% parsing time
        """
        features = [
            get_date_features(
                self.text,
                location_start,
                location_end,
                self.characters,
                self.alphabet_character_set,
                count_words=self.count_words,
                window=self.feature_window,
            )
        ][0]
        # rearrange the features to self.classifier_model.columns order
        feature_list = len(features) * [0.0]
        for i, col in enumerate(self.classifier_model.columns):
            feature_list[i] = features[col]
        date_score = self.classifier_model.predict_proba([feature_list])
        return date_score[0, 1] > self.classifier_threshold

    def get_dates(self, text: str | None = None, locale: Locale | None = None) -> Generator[dict[str, Any]]:
        """
        Yield dictionaries describing each date found in the provided text.

        Parameters:
            text (str | None): Text to search for dates; if None, uses the instance's stored text.
            locale (Locale | None): Locale to guide parsing; if None, uses the instance's configured locale.

        Returns:
            Generator[dict[str, Any]]: Yields dictionaries with keys:
                - location_start (int): start index of the matched substring.
                - location_end (int): end index of the matched substring.
                - value (datetime.datetime): parsed/normalized date value.
                - source (str): the exact substring from the text that produced the date.
        """
        strict = self.dateparser_settings.get(
            "STRICT_PARSING", self.DEFAULT_DATEPARSER_SETTINGS.get("STRICT_PARSING", False)
        )
        for ant in self.get_date_annotations(text, locale, strict=strict):
            yield {
                "location_start": ant.coords[0],
                "location_end": ant.coords[1],
                "value": ant.date,
                "source": ant.text,
            }

    def get_date_annotations(
        self, text: str | None = None, locale: Locale | None = None, strict: bool = True
    ) -> Generator[DateAnnotation]:
        """
        Generate DateAnnotation objects for each accepted date mention found in the input text.

        If `text` is provided, newlines are replaced with spaces before extraction. If `locale` is provided, its `language` overrides the parser's current language. Extraction results are filtered for unwanted patterns, suppressed for overlapping spans, and optionally validated by a classifier.

        Parameters:
            text (str | None): Text to search for dates; if None, uses the instance's existing `self.text`.
            locale (Locale | None): Locale to use for extraction; if provided, its `language` overrides the parser's current language.
            strict (bool): Controls strictness of the underlying date extraction.

        Returns:
            Generator[DateAnnotation]: Yields DateAnnotation objects with `coords` (start,end), `date`, `text` (matched substring), and `locale` for each accepted date mention.

        Raises:
            RuntimeError: If neither `text` nor the parser's locale language is defined.
        """
        session = self._new_session(text, locale)
        if session.text is None or not session.locale.language:
            raise RuntimeError("Define text and language.")
        # An empty document has no dates; only a missing one is a caller error.
        if session.text:
            yield from session._extract_annotations(strict)

    def _extract_annotations(self, strict: bool) -> Generator[DateAnnotation]:
        """Run the extraction; call only on a parser returned by ``_new_session``."""

        self.dates = []  # not the ones of the previous text, in case the search fails
        # First try dateparser searcher. Pass the newline-normalised text so
        # dateparser does not split coordinated phrases like
        # "28 de abril e 17 de\nnovembro de 1995".
        try:
            self.dates = self.get_dateparser_dates(self.text, strict)
        except Exception:
            LOGGER.warning("dateparser failed to search the text", exc_info=True)

        # Next try custom search logic
        self.get_extra_dates(strict)

        positions = []
        for date_str, date in sorted(self.dates, key=lambda i: -len(i[0])):
            # if possible date has weird format or unwanted symbols
            if not self.passed_general_check(date_str, date):
                continue

            for match in re.finditer(re.escape(date_str), self.text):
                location_start, location_end = match.span()
                if self.text[location_start].isdigit() and self.INSIDE_NUMBER_RE.search(
                    self.text[max(0, location_start - 2) : location_start]
                ):
                    continue

                # skip overlapping entities
                if any(1 for i, j in positions if location_start >= i and location_end <= j):
                    continue
                positions.append(match.span())

                # filter out possible dates using classifier
                if self.enable_classifier_check and not self.passed_classifier_check(location_start, location_end):
                    continue

                location_end = self.trim_end(location_start, location_end)
                location_start = self.trim_start(location_start, location_end)
                ant = DateAnnotation(
                    coords=(location_start, location_end),
                    date=date,
                    text=self.text[location_start:location_end],
                    locale=self.locale.language,
                )
                yield ant

    def get_date_list(self, text: str, locale: Locale | None = None) -> list:
        return list(self.get_dates(text, locale))

    def get_date_annotation_list(
        self,
        text: str | None = None,
        locale: Locale | None = None,
        strict: bool = True,
    ) -> list[DateAnnotation]:
        """
        Produce a list of date annotations extracted from the given text.

        Parameters:
            text (str | None): Text to analyze; if None, the parser uses the instance's stored text.
            locale (Locale | None): Locale override for parsing language; if None, the instance's locale is used.
            strict (bool): If True, enable strict parsing rules for date extraction.

        Returns:
            list[DateAnnotation]: List of detected date annotations with coordinates, normalized date value, and source text.
        """
        return list(self.get_date_annotations(text, locale, strict))
