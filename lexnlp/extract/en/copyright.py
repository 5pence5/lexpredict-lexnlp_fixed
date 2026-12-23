"""Copyright extraction for English.

A copyright notice is a sign ("Copyright", "©", "(C)"), the years and the name of the owner.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.copyright_annotation import CopyrightAnnotation
from lexnlp.extract.common.copyrights.copyright_en_style_parser import CopyrightEnStyleParser

_YEARS = r"(?:(?:19|20)\d{2}(?:\s*(?:[-–—,&]|to|and)\s*(?:(?:19|20)\d{2}|[Pp]resent)(?!\w))*)(?!\w|[.,]\d)"
_NAME_WORD = r"[\p{Lu}\d][\w&.'’/+\-]*(?:\s?\([RC]\)|\s?\(TM\)|[®™])?"
_NAME = rf"{_NAME_WORD}(?:,?\s+(?:(?:of|and|&|for|the|in|de|von|van)\s+){{0,2}}{_NAME_WORD}){{0,11}}"
COPYRIGHT_PTN_RE = re.compile(
    rf"""
    (?<!\w)
    (?P<signs>(?:(?P<sign>[Cc]opyright(?:ed)?|COPYRIGHT|\(\s?[Cc]\s?\)|©|Ó(?=\s?(?:19|20)\d\d))[\s:,]*)+)
    (?:(?P<years>{_YEARS}(?:,?\s*[©Ó]\s*{_YEARS})?)[\s,.\-–]*)?  # the American "1987, © 1997"
    (?P<by>(?:by|BY|By)\s+)?
    (?:(?:the|The)\s+)?
    (?P<name>{_NAME})?
    """,
    re.VERBOSE,
)
_YEAR_AT_END_RE = re.compile(rf"[\s,.]*(?P<years>{_YEARS})\W*$")
_RIGHTS_RE = re.compile(r"[\s.,;]*(?:All|ALL)\s+(?:rights|Rights|RIGHTS)\b")
_RIGHTS_AT_END_RE = re.compile(r"[\s.,;]*\b(?:All|ALL)(?:\s+(?:Rights|RIGHTS)(?:\s+(?:Reserved|RESERVED))?)?\W*$")
_COMPANY_RE = re.compile(
    r"\b(?:Inc|Corp|Corporation|Company|Co|Ltd|Limited|LLC|L\.L\.C|LLP|L\.?P|PLC|plc|GmbH|AG|S\.A|N\.V|B\.V|Association|University)\b"
)
# "Foo Corp. The": a full stop ends the name unless it belongs to an abbreviation
_SENTENCE_END_RE = re.compile(
    r"(?<!\b(?:Inc|Corp|Co|Ltd|Bros|Assoc|St|Dr|Mr|Mrs|Jr|Sr|No|U\.S|\p{Lu}))\.(?=\s)", re.IGNORECASE
)
_LIST_ITEM_BEFORE_RE = re.compile(r"\([Bb]\)")
_LIST_LENGTH = 8000
_SPACED_SIGN_RE = re.compile(r"\s*(\((?:R|C|c|TM)\))\s*")


def _tidy(text: str) -> str:
    """Bring the spacing in order: "(C)Maverick(R)  International" is "(C) Maverick (R) International"."""
    return " ".join(_SPACED_SIGN_RE.sub(r" \1 ", text).split())


class CopyrightEnParser(CopyrightEnStyleParser):
    @classmethod
    def get_copyright_annotations(cls, text: str, return_sources: bool = False) -> Generator[CopyrightAnnotation]:
        """
        Find copyright notices. A notice consists of a sign, the years and the owner. The word "copyright" alone
        is none ("Copyright Security Agreement") and "(c)" is mostly the third item of a list.
        """
        position = 0
        while match := COPYRIGHT_PTN_RE.search(text, position):
            position = match.end("signs")
            ant = cls._parse(text, match)
            if ant is None:
                continue
            position = max(position, ant.coords[1])
            if return_sources:
                ant.text = _tidy(text[slice(*ant.coords)])
            yield ant

    @classmethod
    def _parse(cls, text: str, match: re.Match) -> CopyrightAnnotation | None:
        signs = [sign.strip() for sign in match.captures("sign")]
        years = match.group("years")
        name = match.group("name") or ""
        start = match.start()
        # the name doesn't go on in the next line of a page footer
        lines = name.splitlines()
        if len(lines) > 1 and _COMPANY_RE.search(lines[0].rstrip(" .,")[-15:]):
            name = lines[0]
        sentence_end = _SENTENCE_END_RE.search(name)
        if sentence_end:
            name = name[: sentence_end.start()]
        rights = _RIGHTS_RE.match(text, match.start("name") + len(name)) if name else None
        rights_in_name = _RIGHTS_AT_END_RE.search(name)
        if rights_in_name:
            rights = rights_in_name
            name = name[: rights_in_name.start()] + (name[rights_in_name.start()] == ".") * "."
        year_at_end = None if years else _YEAR_AT_END_RE.search(name)
        source_name = name
        if year_at_end:
            years = year_at_end.group("years")
            name = name[: year_at_end.start()]
        if not name.strip(" .,"):
            return None

        is_company = len(name.split()) > 1 and _COMPANY_RE.search(name)
        has_word = any(sign.lower().startswith("copyright") for sign in signs)
        has_symbol = "©" in signs or "Ó" in signs
        if has_word or has_symbol:
            # not "the Copyright Act of 1976" or "a patent or copyright by the Software"
            years_first = years and not year_at_end
            if not (years_first or rights or is_company or (year_at_end and len(signs) > 1)):
                return None
        elif not rights:
            attached = match.end("signs") - match.start("signs") == len(signs[0])
            if not years and not (attached and signs[0] == "(C)"):
                return None
            if _LIST_ITEM_BEFORE_RE.search(text, max(0, start - _LIST_LENGTH), start):
                return None

        clean_name = cls.clean_name(_tidy(name))
        end = match.start("name") + len(source_name.rstrip(" ,;:-" if clean_name.endswith(".") else " .,;:-"))
        ant = CopyrightAnnotation(coords=(start, end), sign=signs[-1], date=years, name=clean_name)
        found_years = [int(year) for year in re.findall(r"\d{4}", years or "")]
        if found_years:
            ant.year_start = min(found_years)
            if len(found_years) > 1:
                ant.year_end = max(found_years)
        cls.derive_company_name(ant, ant.name)
        return ant


def get_copyrights(
    text: str, return_sources: bool = False
) -> Generator[tuple[str, str, str] | tuple[str, str, str, str]]:
    """
    Gets copyrights.

    Args:
        text (str):
            An input string to search for copyrights.

        return_sources (bool=False):
            Whether to return the input text.

    Yields:
        Tuples representing copyright annotations.
    """
    for ant in get_copyright_annotations(text, return_sources):
        if return_sources:
            yield ant.sign, ant.date, ant.name, ant.text
        else:
            yield ant.sign, ant.date, ant.name


def get_copyright_list(
    text: str, return_sources: bool = False
) -> list[tuple[str, str, str] | tuple[str, str, str, str]]:
    """
    Gets copyrights.

    Args:
        text (str):
            An input string to search for copyrights.

        return_sources (bool=False):
            Whether to return the input text.

    Returns:
        A list of tuples representing copyright annotations.
    """
    return list(get_copyrights(text, return_sources))


def get_copyright_annotations(
    text: str,
    return_sources=False,
) -> Generator[CopyrightAnnotation]:
    """
    Gets copyright annotations.

    Args:
        text (str):
            An input string to search for copyrights.

        return_sources (bool=False):
            Whether to return the input text.

    Yields:
        CopyrightAnnotation
    """
    for ant in CopyrightEnParser.get_copyright_annotations(text, return_sources):
        ant.locale = "en"
        yield ant


def get_copyright_annotation_list(text: str, return_sources: bool = False) -> list[CopyrightAnnotation]:
    """
    Gets a list of copyright annotations.

    Args:
        text (str):
            An input string to search for copyrights.

        return_sources (bool=False):
            Whether to return the input text.

    Returns:
        A list of CopyrightAnnotations
    """
    return list(get_copyright_annotations(text, return_sources))
