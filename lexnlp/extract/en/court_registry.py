"""Identifying the court that a written court name or citation abbreviation stands for.

The registry combines the courts of the courts-db package, which are the courts of CourtListener, with the courts of
the LexNLP tables that courts-db lacks. A written form is reduced to a small set of words, so that "S.D.N.Y.",
"District Court, S.D. New York" and "United States District Court for the Southern District of New York" are looked up
alike, and no pattern is ever run for each court. When the text fits several courts all of them are reported.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import csv
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from importlib.resources import files
from typing import NamedTuple

from lexnlp.extract.common.base_path import lexnlp_base_path

COURT_CONFIG_PATH = os.path.join(lexnlp_base_path, "lexnlp/config/en")
COURT_TABLES = ("us_state_courts.csv", "us_courts.csv", "ca_courts.csv", "au_courts.csv")
COURT_DETAILS_PATH = os.path.join(COURT_CONFIG_PATH, "court_details.csv")

RESOLVED = "resolved"
AMBIGUOUS = "ambiguous"
NOT_FOUND = "not found"

FEDERAL = "Federal"
UNITED_STATES = "@united states"
# A longer text is not the name of one court.
MAX_NAME_LENGTH = 300

# courts-db entries which stand for a group of courts, for something other than a court or for a court listed twice
_NOT_COURTS = frozenset(["usdistct", "uscirct", "judcoun", "deptinterior", "fcc", "olc", "mdcirct", "nykingctyct"])
# courts-db files the appellate court of the commonwealth under the federal courts
_NOT_FEDERAL = frozenset(["prapp"])

# Abbreviations of the places which have courts of their own.
_PLACES = {
    "alabama": "ala",
    "alaska": "",
    "american samoa": "am samoa",
    "arizona": "ariz",
    "arkansas": "ark",
    "california": "cal;calif",
    "colorado": "colo",
    "connecticut": "conn",
    "delaware": "del",
    "district of columbia": "d c;dc;washington d c",
    "florida": "fla",
    "georgia": "ga",
    "guam": "",
    "hawaii": "haw;hawai i",
    "idaho": "",
    "illinois": "ill",
    "indiana": "ind",
    "iowa": "",
    "kansas": "kan",
    "kentucky": "ky",
    "louisiana": "la",
    "maine": "me",
    "maryland": "md",
    "massachusetts": "mass",
    "michigan": "mich",
    "minnesota": "minn",
    "mississippi": "miss",
    "missouri": "mo",
    "montana": "mont",
    "nebraska": "neb",
    "nevada": "nev",
    "new hampshire": "n h;nh",
    "new jersey": "n j;nj",
    "new mexico": "n m;nm",
    "new york": "n y;ny",
    "north carolina": "n c;nc",
    "north dakota": "n d;nd",
    "northern mariana islands": "n mar i;n mar is",
    "ohio": "oh",
    "oklahoma": "okla",
    "oregon": "or",
    "pennsylvania": "pa;penn;penna",
    "puerto rico": "p r;pr",
    "rhode island": "r i;ri",
    "south carolina": "s c;sc",
    "south dakota": "s d;sd",
    "tennessee": "tenn",
    "texas": "tex",
    "utah": "",
    "vermont": "vt",
    "virgin islands": "v i;vi;u s virgin islands;united states virgin islands",
    "virginia": "va",
    "washington": "wash",
    "west virginia": "w va;wv",
    "wisconsin": "wis;wisc",
    "wyoming": "wyo",
    "alberta": "",
    "british columbia": "",
    "manitoba": "",
    "new brunswick": "",
    "newfoundland and labrador": "",
    "northwest territories": "",
    "nova scotia": "",
    "nunavut": "",
    "ontario": "",
    "prince edward island": "",
    "québec": "quebec",
    "saskatchewan": "",
    "yukon": "",
    "australian capital territory": "",
    "new south wales": "",
    "northern territory": "northern territory of australia",
    "queensland": "",
    "south australia": "",
    "victoria": "",
    "western australia": "",
    "canada": "",
    "australia": "",
    "canal zone": "c z",
    "indian territory": "indian terr;ind terr",
    "united states": "u s;us;u s a;united states of america",
}
# "Washington County" and the like are not in the state of that name.
_COUNTIES = frozenset(["@delaware", "@indiana", "@nevada", "@ontario", "@washington", "@wyoming"])
_COUNTY_FORMS = (["county"], ["cty"], ["cnty"], ["co"])
_LOCATION_NAMES = {
    "Washington D.C.": "district of columbia",
    "D.C.": "district of columbia",
    "DC": "district of columbia",
    "U.S. Virgin Islands": "virgin islands",
    "Panama": "canal zone",
    "Federal": "united states",
}
_COUNTRIES = {"us": "United States", "ca": "Canada", "au": "Australia"}

# Words of court names by their abbreviations.
_WORDS = {
    "adjudication": "adjud",
    "admiralty": "adm",
    "administrative": "admin",
    "appeals": "appeal;apps",
    "appellate": "",
    "bankruptcy": "bankr;bkrtcy;bank;bankruptcies",
    "board": "bd",
    "business": "bus",
    "chancery": "ch;chanc",
    "circuit": "cir;circ;circuits",
    "city": "",
    "civil": "civ",
    "claims": "cl",
    "commerce": "comm",
    "commission": "comm'n;commn",
    "common pleas": "com pl;common pl;cmn pleas;c p;com pleas",
    "commonwealth": "commw;cmmw",
    "county": "co;cty;cnty;counties",
    "criminal": "crim",
    "customs": "cust",
    "department": "dep't;dept",
    "district": "dist;districts",
    "division": "div",
    "domestic": "dom",
    "eastern": "",
    "emergency": "emer;emerg",
    "errors": "err",
    "family": "fam",
    "federal": "fed",
    "general": "gen",
    "industrial": "indus",
    "international": "int'l;intl",
    "judge": "judges",
    "justice": "just",
    "juvenile": "juv",
    "king": "kings",
    "magistrate": "magis;magistrates",
    "military": "mil",
    "municipal": "mun;muni",
    "orphans": "orph;orphan",
    "panel": "panels;pnl",
    "patent": "pat",
    "probate": "prob",
    "quarter": "qtr;quar",
    "relations": "rel",
    "sessions": "sess;session",
    "special": "spec",
    "superior": "super",
    "supreme": "sup",
    "surrogate": "surr;sur;surrogates",
    "tax": "t c",
    "terminer": "term'r",
    "territory": "terr",
    "trade": "",
    "tribal": "trib",
    "veterans": "vet;veteran",
    "workers": "worker;workmen;workmens;work",
    "bankruptcy appellate panel": "b a p;bap",
    "district appeals": "dca",
    "philadelphia": "phila",
}
_NOISE = frozenset(["a", "an", "and", "at", "for", "holden", "in", "on", "of", "the", "judicial", "state"])
_COURT_WORDS = frozenset(["court", "courts", "ct", "cts"])
# Names made of these words and numbers alone say what kind of court it is but not which one.
_GENERIC = frozenset(
    [
        *(word for name in _WORDS for word in name.split()),
        "app",
        "appeal",
        "districtof",
        "western",
        "northern",
        "southern",
        "central",
        "middle",
    ]
    + ["term", "trial", "review", "peace", "small", "city", "town", "village"]
) - {"philadelphia", "international", "customs", "patent", "veterans", "military", "emergency"}
_DISTRICT_WORDS = frozenset(
    ["district", "districtof", "northern", "southern", "eastern", "western", "central", "middle"]
)
_DIRECTIONS = {"n": "northern", "s": "southern", "e": "eastern", "w": "western", "c": "central", "m": "middle"}
# Abbreviations and most writers don't keep these apart, so they are the same word if the exact words aren't found.
_LOOSE_WORDS = {"appeals": "appeal", "appellate": "appeal", "app": "appeal"}
_NUMBERS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
_ORDINALS = [
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_WORDS = {
    **{word: value for words in (_NUMBERS, _ORDINALS) for value, word in enumerate(words)},
    **_TENS,
    **{word.removesuffix("y") + "ieth": value for word, value in _TENS.items()},
}
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7}

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_DIGITS_RE = re.compile(r"(\d{1,3})(?:st|nd|rd|th|d)?")
_YEAR_RE = re.compile(r"[\s,]+((?:1[6-9]|20)\d\d)$")
_CIRCUIT_COURT_RE = re.compile(
    r"U\.S\. Circuit Court for the (?:District of (?!Columbia))?(?:(Northern|Southern|Eastern|Western|Middle|Central) )?"
    r"(?:District of (?!Columbia))?(.+)"
)
# "4th Cir. Md." is the federal court on appeal from Maryland
_CIRCUIT_AND_STATE_RE = re.compile(r"(\d{1,2}(?:st|nd|rd|th|d) Cir\.?),? ([A-Z][\w. ]*)")
_INITIALS_RE = re.compile(r"(?:[A-Za-z]\. ?){2,6}")
_DIVISION_RE = re.compile(r" ?[A-Z][\w.]+(?: [A-Z][\w.]+)? (?:Division|Div\.)")


def _build_phrases() -> dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]]:
    """Get the known phrases by their first word, longest first, with the words that they stand for."""
    phrases: dict[tuple[str, ...], tuple[str, ...]] = {}
    for word, forms in _WORDS.items():
        meaning = (word,) if word == "common pleas" else tuple(word.split())
        for form in (word, *filter(None, forms.split(";"))):
            phrases[tuple(form.split())] = meaning
    for place, forms in _PLACES.items():
        for form in (place, *filter(None, forms.split(";"))):
            phrases[tuple(form.split())] = (f"@{place}",)
    by_first_word = defaultdict(list)
    for phrase, meaning in sorted(phrases.items(), key=lambda item: -len(item[0])):
        by_first_word[phrase[0]].append((phrase, meaning))
    return dict(by_first_word)


_PHRASES = _build_phrases()


class _Key(NamedTuple):
    """A written court name reduced to what identifies the court."""

    words: frozenset[str]
    is_federal: bool
    names_court: bool

    @property
    def places(self) -> list[str]:
        return [word for word in self.words if word.startswith("@")]


def _is_generic(words: frozenset[str]) -> bool:
    return all(word in _GENERIC or word.startswith("#") for word in words)


def _loosen(words: frozenset[str]) -> frozenset[str]:
    return frozenset(_LOOSE_WORDS.get(word, word) for word in words)


def _drop_place_of_district(words: frozenset[str]) -> frozenset[str]:
    return words - {"districtof"} | {"district"} if "districtof" in words else words


def _get_number(tokens: list[str], position: int) -> tuple[int, int]:
    """Get the number written at a position and how many tokens it takes, or zeros."""
    token = tokens[position]
    if token[0].isdigit():
        digits = _DIGITS_RE.fullmatch(token)
        return (int(digits.group(1)), 1) if digits is not None else (0, 0)
    if token in _TENS and position + 1 < len(tokens):
        ones = _NUMBER_WORDS.get(tokens[position + 1], 0)
        if 0 < ones < 10:
            return _TENS[token] + ones, 2
    if token in _NUMBER_WORDS:
        number, length = _NUMBER_WORDS[token], 1
        if tokens[position + 1 : position + 2] in (["hundred"], ["hundredth"]):
            rest = position + (3 if tokens[position + 2 : position + 3] == ["and"] else 2)
            rest_number, rest_length = _get_number(tokens, rest) if rest < len(tokens) else (0, 0)
            return number * 100 + rest_number, rest + rest_length - position
        return number, length
    if token in _ROMAN and position and tokens[position - 1] in ("division", "div", "district", "dist"):
        return _ROMAN[token], 1
    return 0, 0


def _match_phrase(tokens: list[str], position: int) -> tuple[tuple[str, ...], int]:
    """Get the meaning of the longest known phrase at a position and how many tokens it takes."""
    if position < len(tokens):
        for phrase, meaning in _PHRASES.get(tokens[position], ()):
            if tuple(tokens[position : position + len(phrase)]) == phrase:
                return meaning, len(phrase)
    return (), 0


def _is_place(tokens: list[str], position: int) -> bool:
    while position < len(tokens) and tokens[position] in ("of", "the", "state"):
        position += 1
    meaning, _ = _match_phrase(tokens, position)
    return bool(meaning) and meaning[0].startswith("@") and meaning[0] != UNITED_STATES


def _tokenize(text: str) -> list[str]:
    text = text.replace("’", "'").replace("‘", "'").replace("`", "").replace("&", " and ").lower()
    return [token.removesuffix("'s") for token in _TOKEN_RE.findall(text)]


def _match_district(tokens: list[str], position: int, has_place: bool) -> tuple[tuple[str, ...], int]:
    """
    Match an abbreviated district: "S.D.N.Y." is a district of New York, but "S.D." alone is South Dakota.
    """
    token = tokens[position]
    if token in _DIRECTIONS and tokens[position + 1 : position + 2] == ["d"]:
        if _is_place(tokens, position + 2):
            return (_DIRECTIONS[token], "districtof"), 2
        if has_place and position + 2 == len(tokens):
            return (_DIRECTIONS[token], "district"), 2
    if token == "d" and _is_place(tokens, position + 1):
        return ("districtof",), 1
    # the circuit courts that were abolished in 1911: "C.C.S.D.N.Y."
    if tokens[position : position + 2] == ["c", "c"] and "d" in tokens[position + 2 : position + 4]:
        return ("circuit",), 2
    return (), 0


@lru_cache(maxsize=4096)
def _get_key(text: str) -> _Key:
    tokens = _tokenize(text)
    words: set[str] = set()
    names_court = False
    has_place = False
    after_number = False
    position = 0
    while position < len(tokens):
        token = tokens[position]
        number, length = _get_number(tokens, position)
        if length:
            words.add(f"#{number}")
            position += length
            after_number = True
            continue
        meaning, length = _match_district(tokens, position, has_place)
        if not length:
            meaning, length = _match_phrase(tokens, position)
            # the district of a place, unlike "Third District, California"
            if meaning == ("district",) and not after_number and _is_place(tokens, position + length):
                meaning = ("districtof",)
        if meaning and meaning[0] in _COUNTIES and tokens[position + length : position + length + 1] in _COUNTY_FORMS:
            meaning = (meaning[0][1:],)
        if length:
            words.update(meaning)
            has_place = has_place or meaning[0][0] == "@"
        elif token in _COURT_WORDS:
            names_court = True
        elif token not in _NOISE:
            words.add(token)
        after_number = after_number and token in _NOISE
        position += length or 1
    is_federal = UNITED_STATES in words
    words.discard(UNITED_STATES)
    return _Key(frozenset(words), is_federal, names_court)


def _get_place(location: str) -> str:
    return "@" + _LOCATION_NAMES.get(location, location).lower()


def _compact(text: str) -> str:
    return "".join(_TOKEN_RE.findall(text.replace("’", "'").lower()))


class CourtRow(NamedTuple):
    """The name, type and jurisdiction under which a court is reported."""

    name: str
    court_type: str
    jurisdiction: str


_NO_ROW = CourtRow("", "", "")


@dataclass(frozen=True)
class CourtRecord:
    """
    One court.

    court_id is the courts-db and CourtListener id, such as "nysd". The id of a court which these lack starts with
    "lexnlp:" and is made of its country, jurisdiction, type and name in the LexNLP tables.
    Dates are ISO dates, or None when they aren't known or the court still exists.
    """

    court_id: str
    name: str
    citation: str
    location: str
    system: str
    parent_id: str | None = None
    periods: tuple[tuple[str | None, str | None], ...] = ()
    row: CourtRow = _NO_ROW

    @property
    def is_local(self) -> bool:
        """Tell whether it's a trial court of a state, whose name can recur in other states."""
        return self.system == "state" and self.row.court_type not in ("Supreme Court", "Appellate Court")

    @property
    def start_date(self) -> str | None:
        starts = [start for start, _ in self.periods]
        return min(starts) if starts and all(starts) else None

    @property
    def end_date(self) -> str | None:
        ends = [end for _, end in self.periods]
        return max(ends) if ends and all(ends) else None

    def existed_in(self, year: int) -> bool | None:
        """Tell whether the court existed at some time in the year, or None if no dates are known."""
        known = [period for period in self.periods if any(period)]
        if not known:
            return None
        return any((start or "0")[:4] <= str(year) <= (end or "9999")[:4] for start, end in known)


@dataclass(frozen=True)
class CourtResolution:
    """
    The outcome of looking up one written court.

    status is "resolved", "ambiguous" or "not found". An ambiguous text has the courts that it may mean as candidates.
    There can be a single candidate, when the text leaves out the state that the court's name needs.
    existed_in_year is False if the year which was given lies outside the known dates of the resolved court.
    """

    text: str
    status: str
    court: CourtRecord | None = None
    candidates: tuple[CourtRecord, ...] = ()
    year: int | None = None
    existed_in_year: bool | None = None

    @property
    def court_id(self) -> str:
        return self.court.court_id if self.court is not None else ""

    @property
    def is_ambiguous(self) -> bool:
        return self.status == AMBIGUOUS

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(court.court_id for court in self.candidates)


class _Details(NamedTuple):
    """Additions and corrections to a court, from court_details.csv."""

    name: str = ""
    citation: str = ""
    start_date: str | None = None
    end_date: str | None = None
    parent_id: str | None = None
    aliases: tuple[str, ...] = ()


def _split(aliases: str) -> tuple[str, ...]:
    return tuple(alias for alias in (" ".join(a.split()) for a in aliases.split(";")) if alias)


def _load_details() -> dict[str, _Details]:
    with open(COURT_DETAILS_PATH, encoding="utf-8", newline="") as f:
        return {
            row["Court ID"]: _Details(
                row["Court Name"],
                row["Citation"],
                row["Start Date"] or None,
                row["End Date"] or None,
                row["Parent ID"] or None,
                _split(row["Alias"]),
            )
            for row in csv.DictReader(f)
        }


def _load_tables() -> list[tuple[str, CourtRow, tuple[str, ...]]]:
    rows = []
    for table in COURT_TABLES:
        with open(os.path.join(COURT_CONFIG_PATH, table), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                court = CourtRow(*(" ".join(row[c].split()) for c in ("Court Name", "Court Type", "Jurisdiction")))
                rows.append((row["Term Locale"][-2:].lower(), court, _split(row["Alias"] or "")))
    # an alias of several courts of one state, such as "Virginia Circuit Court", identifies none of them
    uses = Counter(
        (court.jurisdiction, court.court_type, alias) for _, court, aliases in rows for alias in set(aliases)
    )
    return [
        (country, court, tuple(a for a in aliases if uses[court.jurisdiction, court.court_type, a] == 1))
        for country, court, aliases in rows
    ]


def _make_id(country: str, row: CourtRow) -> str:
    parts = [re.sub(r"\W+", "-", part.lower().replace("'", "")).strip("-") for part in (row[2], row[1], row[0])]
    return "lexnlp:" + "/".join([country, *(part for part in parts if part)])


# Types of the courts which only courts-db has, by the words of their names.
_COURT_TYPES = [
    ("bankruptcy appellate panel", "Bankruptcy Appellate Panel"),
    ("bankruptcy court", "Bankruptcy Court"),
    ("supreme judicial court", "Supreme Court"),
    ("appellate division", "Appellate Court"),
    ("appellate term", "Appellate Court"),
    ("appellate", "Appellate Court"),
    ("appeal", "Appellate Court"),
    ("supreme court", "Supreme Court"),
    ("superior court", "Superior Court"),
    ("chancery", "Chancery Court"),
    ("circuit court", "Circuit Court"),
    ("district court", "District Court"),
    ("county court", "County Court"),
    ("business court", "Business Court"),
    ("tax court", "Tax Court"),
]


def _describe(name: str, location: str, system: str) -> CourtRow:
    """Get the values under which to report a court that is in none of the tables."""
    if system == "tribal":
        return CourtRow(name, "Tribal Court", "Tribal")
    lower_name = name.lower()
    court_type = next((court_type for words, court_type in _COURT_TYPES if words in lower_name), "Trial Court")
    if system == "federal":
        if court_type == "District Court":
            return CourtRow(name, "Federal District Court", location)
        if court_type == "Bankruptcy Court":
            return CourtRow(name, court_type, location)
        if court_type not in ("Bankruptcy Appellate Panel", "Circuit Court", "Appellate Court"):
            court_type = "Federal Court"
        return CourtRow(name, court_type, FEDERAL)
    return CourtRow(name, court_type, "District of Columbia" if location == "Washington D.C." else location)


class _Index:
    """The ids of courts by the words of their names."""

    def __init__(self):
        self.by_words: dict[frozenset[str], list[str]] = defaultdict(list)
        # without the place of the court itself
        self.by_place: dict[tuple[str, frozenset[str]], list[str]] = defaultdict(list)
        # names which don't say which court it is because the place is missing
        self.incomplete: dict[frozenset[str], list[str]] = defaultdict(list)

    def add(self, court_id: str, place: str, key: _Key, is_complete: bool, is_local: bool) -> None:
        words = key.words - {place}
        has_place = place in key.words or (place == UNITED_STATES and key.is_federal)
        _append(self.by_place, (place, words), court_id)
        if is_complete or place in key.words or not (is_local or _is_generic(words)):
            _append(self.by_words, key.words, court_id)
        if not is_local and not _is_generic(words):
            _append(self.by_words, words, court_id)
        if words:
            _append(self.incomplete, _drop_place_of_district(words), court_id)
            if "districtof" in words and len(words) > 1:
                _append(self.incomplete, words - _DISTRICT_WORDS, court_id)

    def find(self, key: _Key, places: list[str]) -> list[str]:
        found = list(self.by_words.get(key.words, ()))
        for place in places:
            found += self.by_place.get((place, key.words - {place}), ())
        return found


def _append(index: dict, key, court_id: str) -> None:
    if court_id not in index[key]:
        index[key].append(court_id)


class CourtRegistry:
    """All known courts, with an index of the ways in which they are written."""

    def __init__(self):
        details = _load_details()
        self.by_id: dict[str, CourtRecord] = {}
        # the names, as opposed to abbreviations, under which each court is known
        self.names: dict[str, list[str]] = defaultdict(list)
        self.ids_by_row: dict[CourtRow, list[str]] = {}
        self._by_citation: dict[str, list[str]] = defaultdict(list)
        self._exact = _Index()
        self._loose = _Index()

        courts = json.loads((files("courts_db") / "data/courts.json").read_text("utf-8"))
        for court in courts:
            if court["id"] not in _NOT_COURTS and court["type"] != "ag":
                self._add_courts_db_court(court, details.get(court["id"], _Details()))
        # match all rows to the courts of courts-db before adding courts which are only in the tables
        rows = [
            (country, row, aliases, self._match_row(country, row, aliases)) for country, row, aliases in _load_tables()
        ]
        for country, row, aliases, court_ids in rows:
            self._add_row(country, row, aliases, court_ids, details)

    def _add_courts_db_court(self, court: dict, detail: _Details) -> None:
        court_id = court["id"]
        name = detail.name or " ".join(court["name"].split()).replace(" The ", " the ")
        citation = detail.citation or " ".join((court["citation_string"] or "").split())
        location = court["location"]
        system = "state" if court_id in _NOT_FEDERAL else court["system"]
        circuit_court = _CIRCUIT_COURT_RE.fullmatch(name)
        if circuit_court is not None:
            direction, place = circuit_court.groups()
            name = f"United States Circuit Court for the {direction + ' ' if direction else ''}District of {place}"
        periods = tuple((period["start"], period["end"]) for period in court["dates"])
        if detail.start_date:
            periods = ((detail.start_date, periods[0][1]), *periods[1:])
        if detail.end_date:
            periods = (*periods[:-1], (periods[-1][0], detail.end_date))
        record = CourtRecord(
            court_id,
            name,
            "" if citation == "-" else citation,
            location,
            system,
            detail.parent_id or (None if court.get("parent") in _NOT_COURTS else court.get("parent")),
            periods,
            _describe(name, location, system),
        )
        forms = [name, *detail.aliases]
        if system == "federal" and record.row.court_type == "Federal District Court" and record.citation:
            forms.append(f"United States District Court for the {record.citation}")
        self._add(record, forms)

    def _add_row(
        self, country: str, row: CourtRow, aliases: tuple[str, ...], court_ids: list[str], details: dict[str, _Details]
    ) -> None:
        forms = self._get_row_forms(country, row, aliases)
        if not court_ids:
            court_id = _make_id(country, row)
            detail = details.get(court_id, _Details())
            is_national = row.jurisdiction in (FEDERAL, "Commonwealth")
            record = CourtRecord(
                court_id,
                detail.name or row.name,
                detail.citation or next((alias for alias in aliases if _is_abbreviation(alias)), ""),
                _COUNTRIES[country] if is_national else row.jurisdiction,
                "federal" if is_national and country == "us" else "state" if country == "us" else country,
                detail.parent_id,
                ((detail.start_date, detail.end_date),),
                row,
            )
            self._add(record, [*forms, *detail.aliases])
            court_ids = [court_id]
        elif len(court_ids) == 1:
            record = self.by_id[court_ids[0]]
            # courts are reported under the names of the tables
            if record.row not in self.ids_by_row:
                record = replace(record, row=row)
                self.by_id[record.court_id] = record
            for form in forms:
                self._index(record, form)
        self.ids_by_row.setdefault(row, court_ids)

    @staticmethod
    def _get_row_forms(country: str, row: CourtRow, aliases: tuple[str, ...]) -> list[str]:
        """Get the ways to write the court of a row, with its type where the name is only a number."""
        forms = []
        for form in (row.name, *aliases):
            if form == "Supreme Court" or form == row.court_type:
                continue
            if country == "us" and row.jurisdiction != FEDERAL and not row.court_type.startswith(("Federal", "Bankr")):
                if _is_generic(_get_key(form).words) and row.court_type not in ("Trial Court", "County Court"):
                    form = f"{row.jurisdiction} {row.court_type} {form}"
            elif row.court_type == "Bankruptcy Court" and "Bankr." not in form:
                form = f"United States Bankruptcy Court for the {form}"
            forms.append(form)
        return forms

    def _match_row(self, country: str, row: CourtRow, aliases: tuple[str, ...]) -> list[str]:
        """Find the courts of courts-db which a row of the tables describes."""
        if country != "us":
            return []
        forms = self._get_row_forms(country, row, aliases)
        for form in sorted(forms, key=lambda form: not _is_abbreviation(form)):
            resolution = self.resolve(form, jurisdiction=row.jurisdiction)
            if resolution.court is not None:
                return [resolution.court.court_id]
            if resolution.status == AMBIGUOUS and row.court_type == "Bankruptcy Court":
                return list(resolution.candidate_ids)
        return []

    def _add(self, record: CourtRecord, forms: Iterable[str]) -> None:
        self.by_id[record.court_id] = record
        if record.citation:
            # the citation itself is unambiguous unless other states can have a court of the same name
            if not record.is_local or _get_key(record.citation).places:
                _append(self._by_citation, _compact(record.citation), record.court_id)
            self._index(record, record.citation)
        for form in forms:
            self._index(record, form)

    def _index(self, record: CourtRecord, form: str) -> None:
        key = _get_key(form)
        if _is_abbreviation(form):
            if not record.is_local or key.places:
                _append(self._by_citation, _compact(form), record.court_id)
        elif form not in self.names[record.court_id]:
            self.names[record.court_id].append(form)
        is_national = record.system == "federal" and record.row.jurisdiction == FEDERAL
        place = UNITED_STATES if is_national else _get_place(record.location)
        if is_national and record.row.court_type == "Circuit Court":
            place = _get_place(record.location)
        is_complete = is_national and any(word.startswith("#") or word in ("circuit", "federal") for word in key.words)
        if any(len(word) > 1 for word in key.words):
            self._exact.add(record.court_id, place, key, is_complete, record.is_local)
            loose_key = key._replace(words=_loosen(key.words))
            self._loose.add(record.court_id, place, loose_key, is_complete, record.is_local)

    def resolve(self, text: str, year: int | None = None, jurisdiction: str | None = None) -> CourtResolution:
        """Look up one written court; see resolve_court."""
        name = text.strip().strip("()").strip()
        if len(name) > MAX_NAME_LENGTH:
            return CourtResolution(text, NOT_FOUND, year=year)
        found = self._find(name, jurisdiction)
        written_year = _YEAR_RE.search(name)
        if found is None and written_year is not None:
            year = year or int(written_year.group(1))
            found = self._find(name[: written_year.start()], jurisdiction)
        if found is None:
            return CourtResolution(text, NOT_FOUND, year=year)
        court_ids, is_complete = found
        courts = [self.by_id[court_id] for court_id in dict.fromkeys(court_ids)]
        if len(courts) > 1 and year is not None:
            courts = [court for court in courts if court.existed_in(year) is not False] or courts
        if len(courts) > 1 and is_complete:
            same_name = [court for court in courts if self._is_named(court, name)]
            courts = same_name if len(same_name) == 1 else self._get_common_parent(courts) or courts
        if len(courts) > 1 or not is_complete:
            return CourtResolution(text, AMBIGUOUS, candidates=tuple(courts), year=year)
        existed = courts[0].existed_in(year) if year is not None else None
        return CourtResolution(text, RESOLVED, courts[0], tuple(courts), year, existed)

    def _is_named(self, court: CourtRecord, name: str) -> bool:
        return any(name.lower() == form.lower() for form in self.names.get(court.court_id, ()))

    def _find(self, name: str, jurisdiction: str | None) -> tuple[list[str], bool] | None:
        """Get the ids of the courts that a name fits, and whether the name is all it takes to tell them apart."""
        if not name:
            return None
        circuit = _CIRCUIT_AND_STATE_RE.fullmatch(name)
        if circuit is not None and _get_key(circuit.group(2)).words == set(_get_key(circuit.group(2)).places):
            name = circuit.group(1)
        court_ids = self._keep_possible(self._by_citation.get(_compact(name), ()), False, jurisdiction)
        if court_ids:
            return court_ids, True
        key = _get_key(name)
        if _INITIALS_RE.fullmatch(name) and not key.places:
            # "I.C.C." is the Interstate Commerce Commission and not an intermediate court
            return None
        if not key.words.difference(key.places) and (key.names_court or not key.words):
            return None
        places = key.places + ([UNITED_STATES] if key.is_federal else [])
        if jurisdiction:
            places.append(_get_place(jurisdiction))
        # counties are often left out, as in "Chatham Superior Court"
        other_key = key._replace(words=key.words ^ {"county"})
        for index, loosen in ((self._exact, False), (self._loose, True)):
            for candidate in (key, other_key) if other_key.words.difference(key.places) else (key,):
                if loosen:
                    candidate = candidate._replace(words=_loosen(candidate.words))
                found = self._keep_possible(index.find(candidate, places), key.is_federal, jurisdiction)
                if found:
                    return found, True
        for index, all_words in (
            (self._exact, (key.words, other_key.words)),
            (self._loose, (_loosen(key.words), _loosen(other_key.words))),
        ):
            court_ids = [i for words in all_words for i in index.incomplete.get(_drop_place_of_district(words), ())]
            found = self._keep_possible(court_ids, key.is_federal, jurisdiction)
            if found:
                return found, False
        # "Court of Appeals of Virginia, Norfolk" is the court sitting at a place
        court_name, _, place = name.rpartition(",")
        if court_name and (_is_plain_place(place) or _DIVISION_RE.fullmatch(place)):
            return self._find(court_name, jurisdiction)
        return None

    def _keep_possible(self, court_ids: Iterable[str], is_federal: bool, jurisdiction: str | None) -> list[str]:
        """Leave out the courts that aren't federal or aren't in the jurisdiction, if these are known."""
        courts = [self.by_id[court_id] for court_id in court_ids]
        if is_federal or jurisdiction == FEDERAL:
            courts = [court for court in courts if court.system == "federal" or court.row.jurisdiction == FEDERAL]
        if jurisdiction and jurisdiction != FEDERAL:
            place = _get_place(jurisdiction)
            courts = [c for c in courts if c.row.jurisdiction == jurisdiction or _is_local(c, place)]
        return [court.court_id for court in courts]

    def _get_common_parent(self, courts: list[CourtRecord]) -> list[CourtRecord]:
        """Get the court of which all the others are parts, if there is one."""
        ids = {court.court_id for court in courts}
        for court in courts:
            if all(court.court_id in self._get_ancestors(other_id) for other_id in ids - {court.court_id}):
                return [court]
        return []

    def _get_ancestors(self, court_id: str) -> list[str]:
        ancestors: list[str] = []
        parent_id = self.by_id[court_id].parent_id
        while parent_id in self.by_id and parent_id not in ancestors:
            ancestors.append(parent_id)
            parent_id = self.by_id[parent_id].parent_id
        return ancestors


def _is_local(court: CourtRecord, place: str) -> bool:
    """Tell whether a court belongs to a place, unlike a national court or a circuit court which only sits there."""
    if court.row.jurisdiction == FEDERAL:
        # such as the Court of Appeals for the District of Columbia Circuit
        return place in _get_key(court.name).words
    return _get_place(court.location) == place


def _is_abbreviation(form: str) -> bool:
    return re.search(r"\b(?:Ct|Cts|Cir|Circ|App|Bankr|D|Cl|[A-Z])\.|^[A-Z]{3,}$|^\w+\.$", form) is not None


def _is_plain_place(text: str) -> bool:
    """Tell whether a text is a capitalized name which has no words of court names."""
    key = _get_key(text)
    return (
        bool(key.words)
        and not (key.names_court or key.places or key.is_federal)
        and not any(word in _GENERIC or word.startswith("#") for word in key.words)
        and all(word[0].isupper() for word in text.split())
    )


@cache
def get_court_registry() -> CourtRegistry:
    """Get the registry, which is built when it's first needed."""
    return CourtRegistry()


def resolve_court(text: str, year: int | None = None, jurisdiction: str | None = None) -> CourtResolution:
    """
    Identify the court that a name or a citation abbreviation such as "S.D.N.Y." or "9th Cir." stands for.

    The outcome is ambiguous, with the candidates, if the text fits more than one court or leaves out the state which
    the name needs. A court is never chosen because it's the most likely one.

    Parameters:
        text (str): One court as it's written in a citation or a caption. It may end with a year.
        year (int | None): The year of the decision. Courts which didn't exist then are ruled out if others remain.
        jurisdiction (str | None): The state or province of the court, or "Federal", if it's known from elsewhere.
    """
    return get_court_registry().resolve(text, year, jurisdiction)


def get_court_by_id(court_id: str) -> CourtRecord | None:
    """Get a court by its courts-db, CourtListener or LexNLP id."""
    return get_court_registry().by_id.get(court_id)
