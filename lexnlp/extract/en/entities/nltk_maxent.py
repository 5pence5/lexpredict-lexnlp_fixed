"""Entity extraction for English using NLTK and NLTK pre-trained maximum entropy classifier.

This module implements basic entity extraction functionality in English relying on the pre-trained
NLTK functionality, including POS tagger and NE (fuzzy) chunkers.

Todo:
  * Better define interface for sentences vs. raw text
  * Standardize generator vs list
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# pylint: disable=W0612

import re
from collections.abc import Generator

from lexnlp.config.en.company_types import COMPANY_DESCRIPTIONS, COMPANY_TYPES
from lexnlp.extract.common.annotations.company_annotation import CompanyAnnotation
from lexnlp.extract.common.annotations.person_annotation import PersonAnnotation
from lexnlp.extract.common.annotations.place_annotation import PlaceAnnotation
from lexnlp.extract.common.entities.entity_banlist import BanListUsage
from lexnlp.extract.en.entities.company_detector import CompanyDetector, get_source_sentences
from lexnlp.extract.en.entities.nltk_re import RE_PARTY_AS
from lexnlp.extract.en.places import PlaceMention, find_places

default_company_detector = CompanyDetector(COMPANY_TYPES, COMPANY_DESCRIPTIONS)


def get_company_annotations(
    text: str,
    strict: bool = False,
    use_gnp: bool = False,
    count_unique: bool = False,
    name_upper: bool = False,
    banlist_usage: BanListUsage | None = None,
) -> Generator[CompanyAnnotation]:
    yield from default_company_detector.get_company_annotations(
        text, strict, use_gnp, count_unique, name_upper, banlist_usage
    )


def get_geopolitical(text, strict=False, return_source=False, window=2) -> Generator:
    """
    Get countries, regions and cities from text.

    A town is joined with the state or country behind it, "Danville, California", unless ``strict`` is set.
    ``window`` has no effect. ``get_place_annotations`` gives positions, countries and what each place is used for.
    """
    places: list[tuple[int, int]] = []
    last: PlaceMention | None = None
    for place in find_places(text):
        between = text[last.end : place.start] if last else ""
        if (
            not strict
            and last
            and last.kind in ("city", "region")
            and _is_part_of(last, place)
            and _PLACE_LINK(between)
        ):
            places[-1] = (places[-1][0], place.end)
        else:
            places.append((place.start, place.end))
        last = place
    names = [" ".join(text[start:end].split()) for start, end in places]
    if return_source:
        yield from zip(names, get_source_sentences(text, [start for start, _ in places]), strict=True)
    else:
        yield from names


_PLACE_LINK = re.compile(r",?\s+").fullmatch
_PLACE_SIZES = {"city": 0, "region": 1, "country": 2}


def _is_part_of(place: PlaceMention, other: PlaceMention) -> bool:
    return place.country == other.country and _PLACE_SIZES[place.kind] < _PLACE_SIZES[other.kind]


def get_place_annotations(text: str) -> Generator[PlaceAnnotation]:
    """
    Get countries, regions and cities with their positions, their country and their role in the document.
    """
    for place in find_places(text):
        yield PlaceAnnotation(
            coords=(place.start, place.end),
            text=place.text,
            name=place.name,
            kind=place.kind,
            country=place.country or None,
            region=place.region or None,
            role=place.role,
        )


def get_companies(
    text: str,
    strict: bool = False,
    use_gnp: bool = False,
    detail_type: bool = False,
    count_unique: bool = False,
    name_upper: bool = False,
    parse_name_abbr: bool = False,
    return_source: bool = False,
    banlist_usage: BanListUsage | None = None,
):
    return default_company_detector.get_companies(
        text, strict, use_gnp, detail_type, count_unique, name_upper, parse_name_abbr, return_source, banlist_usage
    )


def get_persons(text: str, strict=False, return_source=False, window=2) -> Generator:
    return default_company_detector.get_persons(text, strict, return_source, window)


def get_person_annotations(text: str) -> Generator[PersonAnnotation]:
    """Get people with their positions in the text."""
    return default_company_detector.get_person_annotations(text)


# pylint: disable=unused-argument
def get_parties_as(text: str, detail_type=False) -> Generator[tuple[str, str, str, str]]:
    """
    :param text: source text to search for companies
    :param detail_type: obsolete
    :return: parties: [(name, company type, company description, party type), ...]
    """
    # Iterate through matches
    for match in RE_PARTY_AS.finditer(text):
        # Setup fields
        captures = match.capturesdict()
        party_string = "".join(captures["party_string"])
        party_type = "".join(captures["party_type"])

        # Skip dates
        if party_type.lower().startswith("of "):
            continue

        # ``get_companies`` yields plain tuples; the annotations carry the fields.
        for ant in get_company_annotations(party_string):
            yield ant.name, ant.company_type, ant.description, party_type
