"""
Times of day in English, with their time zones: "5:00 p.m., New York City time", "12:00 noon (London time)".

A zone is given by its IANA name, which takes care of daylight saving time. Contracts write "EST" all year round
for the time in New York, so abbreviations stand for the place and not for a fixed offset.
"""

import datetime
from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.time_annotation import TimeAnnotation

ZONES_BY_PLACE = {
    "America/New_York": (
        "eastern",
        "new york",
        "new york city",
        "new york, new york",
        "new york, ny",
        "nyc",
        "boston",
        "philadelphia",
        "atlanta",
        "miami",
    ),
    "America/Chicago": ("central", "chicago", "houston", "dallas", "austin", "minneapolis"),
    "America/Denver": ("mountain", "denver"),
    "America/Phoenix": ("arizona", "phoenix"),
    "America/Los_Angeles": ("pacific", "los angeles", "san francisco", "seattle", "california"),
    "America/Anchorage": ("alaska",),
    "Pacific/Honolulu": ("hawaii",),
    "America/Toronto": ("toronto",),
    "America/Vancouver": ("vancouver",),
    "America/Sao_Paulo": ("são paulo", "sao paulo", "brasília", "brasilia"),
    "Europe/London": ("london", "london, england", "london england", "uk", "united kingdom"),
    "Europe/Dublin": ("dublin", "irish"),
    "Europe/Paris": ("paris", "central european"),
    "Europe/Berlin": ("berlin", "frankfurt", "munich"),
    "Europe/Amsterdam": ("amsterdam",),
    "Europe/Brussels": ("brussels",),
    "Europe/Luxembourg": ("luxembourg",),
    "Europe/Madrid": ("madrid",),
    "Europe/Zurich": ("zurich", "geneva", "swiss"),
    "Asia/Tokyo": ("tokyo", "japan"),
    "Asia/Hong_Kong": ("hong kong",),
    "Asia/Singapore": ("singapore",),
    "Asia/Shanghai": ("beijing", "shanghai", "china"),
    "Asia/Kolkata": ("mumbai", "new delhi", "indian"),
    "Asia/Jerusalem": ("israel", "tel aviv"),
    "Asia/Dubai": ("dubai",),
    "Australia/Sydney": ("sydney",),
    "Australia/Melbourne": ("melbourne",),
    "Etc/UTC": ("greenwich mean", "coordinated universal", "universal"),
}
# "CST" and "IST" have other meanings outside of the United States, where nearly all contracts with them are from
ZONES_BY_ABBREVIATION = {
    "America/New_York": ("ET", "EST", "EDT"),
    "America/Chicago": ("CT", "CST", "CDT"),
    "America/Denver": ("MT", "MST", "MDT"),
    "America/Los_Angeles": ("PT", "PST", "PDT"),
    "Europe/London": ("BST",),
    "Europe/Paris": ("CET", "CEST"),
    "Etc/UTC": ("GMT", "UTC"),
}
_PLACES = {place: zone for zone, places in ZONES_BY_PLACE.items() for place in places}
_ABBREVIATIONS = {name: zone for zone, names in ZONES_BY_ABBREVIATION.items() for name in names}

# A place which is not in the list needs a capital letter: "5 p.m. Lisbon time", but not "5 p.m. at that time"
_PLACE = r"(?P<place>(?-i:[A-Z])[\w.]*+(?:,?[ \t\n]++(?-i:[A-Z])[\w.]*+){0,3}?)"
_KNOWN_PLACE = (
    rf"(?P<known>{'|'.join(sorted(map(re.escape, _PLACES), key=len, reverse=True)).replace(chr(92) + ' ', r'\s+')})"
)
TIME_ZONE_RE = re.compile(
    rf"""
    \s*+(?:,\s*+)?[(\[]?(?P<zone>
        (?:(?:prevailing|local|then\s+current)\s+)?(?:U\.?S\.?\s+)?
        (?:
            (?-i:(?P<abbreviation>{"|".join(sorted(_ABBREVIATIONS, key=len, reverse=True))}))(?!\w)
            |
            (?:{_KNOWN_PLACE}|{_PLACE})(?:\s+(?:standard|daylight|daylight\s+saving|summer|clock|local|prevailing))*+\s+times?\b
        )
        |
        local\s+time\b
    )(?:\s*[)\]])?""",
    re.IGNORECASE | re.VERBOSE,
)

_HALF = r"(?P<half>[ap])(?:\.\s?m\b\.?|m\b\.?)"
TIME_RE = re.compile(
    rf"""
    (?<![\w:.$/\-])(?:
        (?P<hour>\d{{1,2}})(?:[:.](?P<minute>[0-5]\d)(?::(?P<second>[0-5]\d))?)?\s*(?:o['’]clock\s*)?(?:{_HALF}|(?P<word>noon|midnight)\b)
        |
        (?P<hour>\d{{1,2}}):(?P<minute>[0-5]\d)(?::(?P<second>[0-5]\d))?(?:\s?(?P<hours>hours|hrs)\b)?(?![\w:%/]|\.\d)
        |
        (?P<word>noon|midnight)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)
# "10:30" can be a ratio or a verse, unless the words around it or a zone say that it is a time
CONTEXT_RE = re.compile(r"\b(?:at|by|until|till|from|before|after|between|than|time:?)\s+$", re.IGNORECASE)
RANGE_RE = re.compile(r"\s*+(?:to|until|till|through|and|or|[\-–—])\s*+", re.IGNORECASE)


def find_time_zone(text: str, position: int) -> tuple[str | None, str, int] | None:
    """
    :param position: the end of a time of day
    :return: the IANA name, or None for a place which is not known, the words for the zone, and where they end with
        their bracket. None if no zone follows
    """
    match = TIME_ZONE_RE.match(text, position)
    if not match:
        return None
    if match.group("abbreviation"):
        zone = _ABBREVIATIONS[match.group("abbreviation")]
    else:
        zone = _PLACES.get(re.sub(r"\s+", " ", match.group("known") or "").lower())
    return zone, match.group("zone"), match.end()


def _get_time(match: re.Match) -> datetime.time | None:
    word = (match.group("word") or "").lower()
    hour = int(match.group("hour") or 12)
    minute, second = int(match.group("minute") or 0), int(match.group("second") or 0)
    if word:
        if hour != 12 or minute:
            return None
        hour = 12 if word == "noon" else 0
    elif match.group("half"):
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if match.group("half").lower() == "p" else 0)
    return datetime.time(hour, minute, second) if hour < 24 else None


def get_time_annotations(text: str) -> Generator[TimeAnnotation]:
    previous: TimeAnnotation | None = None
    for match in TIME_RE.finditer(text):
        time = _get_time(match)
        if time is None:
            continue
        start, end = match.span()
        zone, zone_text = None, None
        if found := find_time_zone(text, end):
            zone, zone_text, end = found
        is_certain = zone_text or match.group("half") or match.group("word") or match.group("hours")
        if not is_certain and not CONTEXT_RE.search(text[max(0, start - 12) : start]):
            continue
        annotation = TimeAnnotation(
            coords=(start, end), text=text[start:end], time=time, time_zone=zone, time_zone_text=zone_text
        )
        if previous:
            # "9:00 a.m. to 5:00 p.m., London time" states the zone once for both
            if not previous.time_zone_text and RANGE_RE.fullmatch(text, previous.coords[1], start):
                previous.time_zone, previous.time_zone_text = zone, zone_text
            yield previous
        previous = annotation
    if previous:
        yield previous


def get_time_annotation_list(text: str) -> list[TimeAnnotation]:
    return list(get_time_annotations(text))


def get_times(text: str) -> Generator[tuple[datetime.time, str | None]]:
    """
    :return: tuples of the time and the IANA name of its zone, if the text states one which is known
    """
    for annotation in get_time_annotations(text):
        yield annotation.time, annotation.time_zone


def get_time_list(text: str) -> list[tuple[datetime.time, str | None]]:
    return list(get_times(text))
