__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import inspect
import locale
import re
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any


class LocaleContextManager:
    def __init__(self, category: int, _locale: str) -> None:
        """
        Initialize the LocaleContextManager by recording the current locale and the target category and locale.

        Parameters:
            category (int): The LC_* category to modify (e.g., locale.LC_TIME).
            _locale (str | tuple[str, str] | None): The desired locale (a locale string, a two-item (language, encoding) tuple, or None).
        """
        # Query the category being changed. ``locale.getlocale()`` reports
        # LC_CTYPE, so restoring from it rewrote LC_NUMERIC on exit.
        self._original_locale: str = locale.setlocale(category)
        self.category: int = category
        self.locale: str = _locale

    def __enter__(self) -> str | None:
        """
        Temporarily set the process locale for the instance's category.

        Attempts to set the locale to the instance's configured value and returns the effective locale string when successful; if setting the locale fails due to a locale.Error, returns `None`.

        Returns:
            `str` effective locale string on success, `None` if the requested locale could not be set.
        """
        try:
            return locale.setlocale(self.category, self.locale)
        except locale.Error:
            return None

    def __exit__(self, type, value, traceback) -> None:
        """
        Restore the process locale for the context's category.

        Always sets the locale for the stored category back to the original locale saved when the context was entered. This restoration is performed regardless of whether the with-block raised an exception and the method does not suppress exceptions (it returns None).

        Parameters:
            type: The exception type if an exception was raised in the with-block, otherwise None. Ignored.
            value: The exception instance if raised, otherwise None. Ignored.
            traceback: The traceback object if an exception was raised, otherwise None. Ignored.
        """
        locale.setlocale(self.category, self._original_locale)


class Language:
    def __init__(
        self,
        code: str,  # ISO 639-1 2-symbol code
        code_3: str,  # ISO 639-2 3-symbol code
        title: str,
    ):
        self.code = code
        self.code_3 = code_3
        self.title = title

    def __str__(self):
        return self.code


# ISO 639-2 codes of the languages LexNLP reads, both the bibliographic and the terminological forms.
_THREE_LETTER_LANGUAGES = {"eng": "en", "ger": "de", "deu": "de", "spa": "es", "por": "pt"}


class Locale:
    """
    A language with an optional region: "de", "de-CH", "de_CH", "pt-BR" or "en_US.UTF-8".

    `region` is empty when the caller named none. `locale_code` repeats the language in that case ("de" gives "DE"),
    which older callers rely on.
    """

    def __init__(self, locale: str = ""):
        # POSIX names carry an encoding or a modifier: en_US.UTF-8, de_DE@euro
        language, *subtags = re.split(r"[-_/]", re.split(r"[.@]", locale.strip(), maxsplit=1)[0])
        language = language.lower()
        self.language = _THREE_LETTER_LANGUAGES.get(language, language)
        # zh-Hant-HK: the region has two letters or three digits, the script has four letters
        self.region = next((tag.upper() for tag in subtags if re.fullmatch(r"[A-Za-z]{2}|\d{3}", tag)), "")
        self.locale_code = self.region or self.language.upper()

    def get_locale(self):
        return f"{self.language}-{self.locale_code}"


class UnsupportedLocaleError(ValueError):
    """No rules exist for the requested language, so no result would be trustworthy."""


def select_routine(routines: Mapping[str, Callable[..., Any]], locale: Locale) -> Callable[..., Any]:
    """
    Return the routine written for the language of `locale`, with the region of `locale` filled in if it takes one.

    An empty locale means the default language. Any other language without rules of its own raises: reading
    "5,125%" in a French text with English rules gives 5125 percent.
    """
    language = locale.language or DEFAULT_LANGUAGE.code
    try:
        routine = routines[language]
    except KeyError:
        supported = ", ".join(sorted(routines))
        raise UnsupportedLocaleError(
            f"No rules for the language {language!r} in this extractor. Supported languages: {supported}."
        ) from None
    if "region" in inspect.signature(routine).parameters:
        return partial(routine, region=locale.region or None)
    return routine


LANG_EN = Language("en", "eng", "English")
LANG_DE = Language("de", "ger", "German")
LANG_ES = Language("es", "spa", "Spanish")
LANG_PT = Language("pt", "por", "Portuguese")

LANGUAGES = [LANG_EN, LANG_DE, LANG_ES, LANG_PT]

DEFAULT_LANGUAGE = LANG_EN
