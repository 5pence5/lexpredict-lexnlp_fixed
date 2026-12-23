"""Citation extraction for English.

This module implements citation extraction functionality in English.

Todo:
  * Improved unit tests and case coverage
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# pylint: disable=bare-except

from collections.abc import Generator
from typing import Literal

import regex as re
from reporters_db import EDITIONS, REPORTERS

from lexnlp.extract.common.annotations.citation_annotation import CitationAnnotation
from lexnlp.extract.en.case_citations import EYECITE_INSTALLED, get_case_citation_list

Engine = Literal["auto", "eyecite", "regex"]


def _get_reporter_pattern(edition: str) -> str:
    """Match an edition however its abbreviation is spaced: "U.S." and "U. S.", "F. Supp. 2d" and "F.Supp.2d"."""
    return r"\s*".join(re.escape(part) for part in re.findall(r"[^\s.]+\.?|\.", edition))


def _squeeze(reporter: str) -> str:
    return "".join(reporter.split())


# The spelling of a listed edition wins over another edition which only differs in spacing.
EDITIONS_BY_SQUEEZED_NAME: dict[str, str] = {}
for _edition in EDITIONS:
    EDITIONS_BY_SQUEEZED_NAME.setdefault(_squeeze(_edition), _edition)

CITATION_PTN = r"""
(?<=[\s,:;\(\[]|^)
(
(\d+)\s+
({reporters})\s+
(\d+)
(?:,\s+(\d+(?:[\-–]\d+)?)(?!\w|\s+[A-Z][\w.\s]{{0,25}}\s\d))?
(?:\s+\(([^()]{{1,80}}?)?(\d{{4}})\))?
)
(?!\w)
""".format(reporters="|".join(_get_reporter_pattern(i) for i in sorted(EDITIONS, key=len, reverse=True)))
CITATION_PTN_RE = re.compile(CITATION_PTN, re.MULTILINE | re.DOTALL | re.VERBOSE)


def get_citations(
    text: str,
    return_source: bool = False,
    as_dict: bool = False,
    engine: Engine = "auto",
) -> Generator[dict | tuple]:
    """
    Get a list of citations.

    Args:
        text (str):
            An input string.

        return_source (bool=False):
            Whether to return the source.

        as_dict (bool=False):
            Whether to return a dictionary. If False (default), returns tuples.

        engine (str="auto"):
            What finds the citations; see ``get_citation_annotations``.

    Returns:
        A list of tuples or dictionaries representing citations.
    """
    for ant in get_citation_annotations(text, engine):
        if as_dict:
            yield ant.to_dictionary_legacy()
        else:
            item = (ant.volume, ant.reporter, ant.reporter_full_name, ant.page, ant.page_range, ant.court, ant.year)
            if return_source:
                item += (ant.source,)
            yield item


def get_citation_list(
    text: str,
    return_source: bool = False,
    as_dict: bool = False,
    engine: Engine = "auto",
) -> list[dict | tuple]:
    """
    Get a list of citations.

    Args:
        text (str):
            An input string.

        return_source (bool=False):
            Whether to return the source.

        as_dict (bool=False):
            Whether to return a dictionary. If False (default), returns tuples.

        engine (str="auto"):
            What finds the citations; see ``get_citation_annotations``.

    Returns:
        A list of tuples or dictionaries representing citations.
    """
    return list(
        get_citations(
            text=text,
            return_source=return_source,
            as_dict=as_dict,
            engine=engine,
        )
    )


def get_citation_annotations(text: str, engine: Engine = "auto") -> Generator[CitationAnnotation]:
    """
    Get the full case citations in a text. ``lexnlp.extract.en.case_citations`` also finds short forms, supra and id.

    Args:
        text (str):
            An input string.

        engine (str="auto"):
            "eyecite" knows many more spellings of reporters and gives the court and year to each parallel citation. It
            needs ``pip install lexnlp[citations]``. "regex" is built in, and faster. "auto" is eyecite if it is
            installed.

    Yields:
        CitationAnnotations
    """
    if engine not in ("auto", "eyecite", "regex"):
        raise ValueError(f"Unknown citation engine: {engine}")
    if engine == "eyecite" or (engine == "auto" and EYECITE_INSTALLED):
        yield from _get_eyecite_annotations(text)
    else:
        yield from _get_regex_annotations(text)


def _get_eyecite_annotations(text: str) -> Generator[CitationAnnotation]:
    for case in get_case_citation_list(text, ["full"]):
        if case.source_type != "case":
            continue
        start, end = case.coords
        # the court and date are part of the citation if they follow it directly
        date = _DATE_PTN_RE.match(text, end) if case.year else None
        if date is not None:
            end = date.end()
        yield CitationAnnotation(
            coords=(start, end),
            volume=int(case.volume) if case.volume and case.volume.isdecimal() else None,
            volume_str=case.volume,
            year=case.year,
            reporter=case.reporter,
            reporter_full_name=case.reporter_full_name,
            page=int(case.page) if case.page and case.page.isdecimal() else None,
            page_range=case.pin_cite,
            source=text[start:end],
            court=case.court,
            locale="en",
        )


_DATE_PTN_RE = re.compile(r"\s*\([^()]{0,80}?\d{4}\)")


def _get_regex_annotations(text: str) -> Generator[CitationAnnotation]:
    for match in CITATION_PTN_RE.finditer(text):
        source_text, volume, reporter, page, page2, court, year = match.groups()
        try:
            if reporter not in EDITIONS:
                reporter = EDITIONS_BY_SQUEEZED_NAME[_squeeze(reporter)]
            reporter_data = REPORTERS[EDITIONS[reporter]]
            reporter_full_name = ""
            if len(reporter_data) == 1:
                reporter_full_name = reporter_data[0]["name"]
            elif year:
                for period_data in reporter_data:
                    if reporter in period_data["editions"]:
                        start = period_data["editions"][reporter]["start"].year
                        end = period_data["editions"][reporter]["end"]
                        if start <= int(year) and (not end or int(year) <= end.year):
                            reporter_full_name = period_data["name"]
                            break

            ant = CitationAnnotation(
                coords=match.span(1),
                volume=int(volume) if volume else None,
                year=int(year) if year and year.isdigit() else None,
                reporter=reporter,
                reporter_full_name=reporter_full_name,
                page=int(page) if page else None,
                page_range=page2,
                source=source_text.strip(),
                court=court.strip(", ") if court else None,
                locale="en",
            )

            yield ant
        except KeyError:
            pass


def get_citation_annotation_list(text: str, engine: Engine = "auto") -> list[CitationAnnotation]:
    """
    Get citation annotations.

    Args:
        text (str):

    Returns:
        A list of CitationAnnotations.
    """
    return list(get_citation_annotations(text, engine))
