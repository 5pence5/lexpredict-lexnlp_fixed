"""Locating and resolving references to courts in English text.

The court tables describe courts by name, type and jurisdiction, but documents rarely repeat a table entry
literally: "the United States Bankruptcy Court for the Southern District of New York" is one court whose table name is
"Southern District of New York". This module reads such references as a whole and only names a jurisdiction which the
text itself supports, so a bare "Supreme Court" is not attributed to whichever state comes first in the table.

The court registry adds the names of the courts which the tables lack, reads the court of a citation such as
"(Tex. App.—Houston [1st Dist.] 2001)" and tells which one court, or which candidates, each reference stands for.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Generator, Iterable
from functools import cached_property, lru_cache
from typing import NamedTuple

from lexnlp.extract.common.annotations.court_annotation import CourtAnnotation
from lexnlp.extract.common.universal_court_parser import ParserInitParams, UniversalCourtsParser
from lexnlp.extract.en.court_registry import CourtResolution, CourtRow, get_court_registry

FEDERAL = "Federal"
FEDERAL_DISTRICT_COURT = "Federal District Court"
BANKRUPTCY_COURT = "Bankruptcy Court"
UNITED_STATES_SUPREME_COURT = "United States Supreme Court"

# Whitespace between two words of a name: a name may be wrapped onto the next line but never spans a blank line.
_WS = r"(?:[^\S\n]+\n?[^\S\n]*|\n[^\S\n]*)"

_ORDINAL_WORDS = [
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
    "thirtieth",
    "fortieth",
    "twenty",
    "thirty",
    "forty",
]
_CARDINAL_WORDS = [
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
]
# A name made of these words alone ("Eastern District", "District 5") exists in many places.
_GENERIC_NAME_WORDS = frozenset(
    [*_ORDINAL_WORDS, *_CARDINAL_WORDS]
    + [
        "eastern",
        "western",
        "southern",
        "northern",
        "central",
        "middle",
        "district",
        "districts",
        "division",
        "circuit",
        "department",
        "judicial",
        "superior",
        "court",
        "of",
        "appeal",
        "appeals",
    ]
)

_COURT_WORD_RE = re.compile(r"\b(?:courts?|tribunal|board|commission|judiciary|justice)\b", re.IGNORECASE)
_ABBREVIATION_RE = re.compile(r"(?:\w\.|\w\w\.)|^[A-Z]{3,}$")
_WORD_RE = re.compile(r"\w[\w.'’`]*")
_RUN_RE = re.compile(r"\S+|\s+")
_IRREGULAR_SPACE_RE = re.compile(r"[^\S ]|  ")
# Abbreviations which are more often something other than the court.
_AMBIGUOUS_ALIASES = frozenset(["FISA"])

_FEDERAL_CIRCUIT_RE = re.compile(r"(?:\w+(?:st|nd|rd|th)|D\.C\.|Federal) (?:Circuit|Cir\.)", re.IGNORECASE)
_DIRECTED_DISTRICT_RE = re.compile(r"(?:eastern|western|southern|northern|central|middle)\b.* of ", re.IGNORECASE)

_UNITED_STATES = rf"(?:United{_WS}States|U\.{_WS}?S\.|US)"
_UNITED_STATES_SUPREME_COURT_RE = re.compile(
    rf"\b(?:Supreme{_WS}Court{_WS}of{_WS}the{_WS}{_UNITED_STATES}(?:{_WS}of{_WS}America)?|{_UNITED_STATES}{_WS}Supreme{_WS}Court)(?!\w)",
    re.IGNORECASE,
)
_FEDERAL_PREFIX_RE = re.compile(rf"(?<!\w)(?:{_UNITED_STATES}|Federal){_WS}$", re.IGNORECASE)
_COURT_FOR_PREFIX_RE = re.compile(
    rf"(?<!\w)(?:(?:{_UNITED_STATES}|Federal){_WS})?"
    rf"(?:(?:District|Bankruptcy|Circuit){_WS}Court|(?:Circuit{_WS})?Court{_WS}of{_WS}Appeals)s?"
    rf"(?:,{_WS}?|{_WS}(?:in{_WS}and{_WS})?(?:for|of|in){_WS})(?:the{_WS})?$",
    re.IGNORECASE,
)
_COURT_SUFFIX_RE = re.compile(rf"{_WS}(?:Bankruptcy{_WS})?Court(?:{_WS}of{_WS}Appeals?)?\b", re.IGNORECASE)
_BANKRUPTCY_RE = re.compile(r"\bbankr(?:uptcy\b|\.)", re.IGNORECASE)
_STATE_OF = rf"(?:the{_WS})?(?:(?:State|Commonwealth|Territory|Province){_WS}of{_WS}(?:the{_WS})?)?"
_PHRASE_END_RE = re.compile(r"[;:]|\n[^\S\n]*\n|(?<=\w\w\w)\.(?=\s|$)")

_NAMED_COURT_RE = re.compile(r"\w[^,]* .*\b(?:courts?|tribunal|panel)\b|\bcourts?\b.* \w", re.IGNORECASE)
_COUNTY_COURT_RE = re.compile(r"(?P<county>[A-Z].* County) (?P<court>Court of .+|(?:[A-Z]\w+ ){1,2}Court)")
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)[a-z]*\.?"
_YEAR = r"((?:1[6-9]|20)\d\d)"
_CITED_COURT_RE = re.compile(
    rf"\(((?=[A-Z\d])(?:[^()\s]|\s(?!\s)){{1,90}}?),?\s(?:{_MONTH}\s(?:\d{{1,2}},\s)?)?{_YEAR}(?!\w)"
)
_ABBREVIATED_COURT_RE = re.compile(r"\b(?:Courts?|Cts?|Cir|App|Bankr|Dist|D|Ch|Super)\b|\b[A-Z]\.[A-Z]\.")
_COURT_PART_RE = re.compile(
    rf",{_WS}(?:[A-Z][\w-]*{_WS}){{0,2}}(?:District|Circuit|Department|Division)\b(?:{_WS}[IVX]+\b)?"
    rf"|,{_WS}[A-Z][\w-]+(?:{_WS}[A-Z][\w-]+)?(?:{_WS}[(\[]\d+\w+{_WS}Dist\.[)\]])?"
)
_CAPITALIZED_WORDS_RE = re.compile(
    rf"(?<!\S)(?:(?!(?i:the|an?|and|at|by|for|from|in|of|on|to)\b)[A-Z](?:\w\.|[\w'’-])*"
    # a longer word with a full stop ends a sentence
    rf"(?:(?<!\w{{5}})\.)?{_WS}){{1,4}}$"
)
_COUNTY_BEFORE_RE = re.compile(rf"\w{_WS}County{_WS}$", re.IGNORECASE)
_PAGE_RE = re.compile(r"\d\s*$")
_DECISION_YEAR_RE = re.compile(rf",?\s(?:{_MONTH}\s(?:\d{{1,2}},\s)?)?{_YEAR}(?=[),;\s])")

# The longest text that is looked at before and after a name.
_CONTEXT_LENGTH = 160


# One row of the court tables.
Court = CourtRow


class _Found(NamedTuple):
    start: int
    end: int
    court: Court


class _Words:
    """The words of a text at which a term can start, with their positions."""

    def __init__(self, text: str, first_words: set[str]):
        self.text = text
        self.words = [
            (match.start(), word)
            for match in _WORD_RE.finditer(text)
            if (word := match.group().rstrip(".'’`")).lower() in first_words
        ]


class _TermIndex:
    """Finds the longest of many terms at every word of a text."""

    def __init__(self, terms: Iterable[str], ignore_case: bool):
        self.ignore_case = ignore_case
        self.terms = {self._fold(_normalize(term)): term for term in terms}
        lengths: dict[str, set[int]] = defaultdict(set)
        for folded, term in self.terms.items():
            first_word = _WORD_RE.match(term)
            if first_word is not None:
                lengths[self._fold(first_word.group().rstrip(".'’`"))].add(len(folded))
        # the lengths of the terms which start with a word, longest first
        self.lengths = {word: sorted(values, reverse=True) for word, values in lengths.items()}

    def _fold(self, text: str) -> str:
        if not self.ignore_case:
            return text
        folded = text.lower()
        # the few letters which are longer in lower case would shift the positions
        return folded if len(folded) == len(text) else "".join(c.lower() if len(c.lower()) == 1 else c for c in text)

    def find(self, words: _Words) -> Generator[tuple[int, int, str]]:
        text = words.text
        for start, word in words.words:
            lengths = self.lengths.get(word.lower() if self.ignore_case else word)
            if lengths is None:
                continue
            written, offsets = _unwrap(text, start, lengths[0] + 1)
            written = self._fold(written)
            for length in lengths:
                term = self.terms.get(written[:length]) if length <= len(written) else None
                if term is not None and not _is_word_character(written[length : length + 1]):
                    yield start, offsets[length - 1] + 1 if offsets else start + length, term
                    break


def _is_word_character(character: str) -> bool:
    return character.isalnum() or character == "_"


def _unwrap(text: str, start: int, length: int) -> tuple[str, list[int]]:
    """
    Get a piece of text with one space for each run of whitespace, and the position of each of its characters.

    There are no positions if the text is unchanged. The piece ends before a blank line.
    """
    piece = text[start : start + length]
    if _IRREGULAR_SPACE_RE.search(piece) is None:
        return piece, []
    parts: list[str] = []
    offsets: list[int] = []
    for match in _RUN_RE.finditer(text, start):
        run = match.group()
        if run.isspace():
            if run.count("\n") > 1:
                break
            parts.append(" ")
            offsets.append(match.start())
        else:
            run = run[: length - len(offsets)]
            parts.append(run)
            offsets.extend(range(match.start(), match.start() + len(run)))
        if len(offsets) >= length:
            break
    return "".join(parts), offsets


def _keep_longest(found: list[_Found]) -> list[_Found]:
    """Get the finds which don't overlap a longer one, in order. The first of several equal finds is kept."""
    accepted: list[_Found] = []
    starts: list[int] = []
    for item in sorted(found, key=lambda f: (f.start - f.end, f.start)):
        position = bisect_left(starts, item.end)
        # no accepted find is shorter, so only the last one which starts before the end can overlap
        if position == 0 or accepted[position - 1].end <= item.start:
            position = bisect_left(starts, item.start)
            starts.insert(position, item.start)
            accepted.insert(position, item)
    return accepted


def _normalize(name: str) -> str:
    return " ".join(name.split())


@lru_cache(maxsize=4096)
def _resolve(written: str, year: int | None, jurisdiction: str | None) -> CourtResolution:
    return get_court_registry().resolve(written, year, jurisdiction)


def _get_name_variants(name: str, place: str) -> Generator[str]:
    """Get the usual ways of writing a court's name: "Ohio Court of Claims" and "Court of Claims of Ohio"."""
    yield name
    if name.startswith(f"{place} "):
        court = name.removeprefix(f"{place} ")
        yield f"{court} of {place}"
        yield f"{court} of the State of {place}"
    elif name.endswith(f" of {place}"):
        yield f"{place} {name.removesuffix(f' of {place}')}"
    county_court = _COUNTY_COURT_RE.fullmatch(name)
    if county_court is not None:
        yield f"{county_court['court']} of {county_court['county']}"
        yield f"{county_court['court']}, {county_court['county']}"


def _is_generic(name: str) -> bool:
    return all(
        word.isdigit() or word in _GENERIC_NAME_WORDS or re.fullmatch(r"\d+(?:st|nd|rd|th)", word)
        for word in re.split(r"[\s-]+", name.lower())
    )


class EnCourtsParser(UniversalCourtsParser):
    """
    Finds references to the courts of the English-language court tables.
    """

    def __init__(self, ptrs: ParserInitParams):
        super().__init__(ptrs)
        self.by_name: dict[str, list[Court]] = defaultdict(list)
        self.by_alias: dict[str, list[Court]] = defaultdict(list)
        court_types: dict[str, str] = {}
        jurisdictions: dict[str, str] = {}
        rows = []
        for _, row in self.courts.iterrows():
            court = Court(
                _normalize(row[self.court_name_column]),
                _normalize(row[self.court_type_column]),
                _normalize(row[self.jurisdiction_column]),
            )
            rows.append((court, [_normalize(alias) for alias in row[self.court_alias_column].split(";")]))
            court_types[court.court_type.lower()] = court.court_type
            if court.jurisdiction and court.jurisdiction not in (FEDERAL, "Commonwealth"):
                jurisdictions[court.jurisdiction.lower()] = court.jurisdiction

        for court, aliases in rows:
            if court.name.lower() not in court_types:
                self._add(self.by_name, court.name.lower(), court)
            for alias in aliases:
                if not alias or alias in _AMBIGUOUS_ALIASES or alias.lower() in court_types or alias == "High Court":
                    continue
                if _ABBREVIATION_RE.search(alias) and not _COURT_WORD_RE.search(alias):
                    self._add(self.by_alias, alias, court)
                else:
                    self._add(self.by_name, alias.lower(), court)

        self.court_types = court_types
        self.jurisdictions = jurisdictions
        self.courts_by_type: dict[tuple[str, str], list[Court]] = defaultdict(list)
        for court, _ in rows:
            self.courts_by_type[court.court_type, court.jurisdiction].append(court)
        self.name_index = _TermIndex(self.by_name, ignore_case=True)
        self.alias_index = _TermIndex(self.by_alias, ignore_case=False)
        self.type_index = _TermIndex(court_types, ignore_case=True)

        any_jurisdiction = "|".join(
            _WS.join(re.escape(word) for word in name.split()) for name in sorted(jurisdictions, key=len, reverse=True)
        )
        self.jurisdiction_before_re = re.compile(rf"(?<!\w)({any_jurisdiction})(?:{_WS}State)?{_WS}$", re.IGNORECASE)
        self.jurisdiction_after_re = re.compile(
            rf"(?:,?{_WS}(?:of|in|for|within){_WS}{_STATE_OF}|(?:,{_WS}[\w. ]{{1,40}}{_WS}County)?,{_WS}{_STATE_OF})({any_jurisdiction})\b",
            re.IGNORECASE,
        )
        self.jurisdiction_later_re = re.compile(
            rf"^[^,()]*?{_WS}(?:in|of|for){_WS}{_STATE_OF}({any_jurisdiction})\b", re.IGNORECASE
        )

    @staticmethod
    def _add(courts: dict[str, list[Court]], key: str, court: Court) -> None:
        if court not in courts[key]:
            courts[key].append(court)

    def parse(self, text: str, locale: str | None = None) -> Generator[CourtAnnotation]:
        """
        Yield the courts mentioned in the text, in order of their position.

        Parameters:
            text (str): The text to search.
            locale (str | None): Locale to report in the annotations.
        """
        self.locale = locale
        words = _Words(text, self._first_words)
        found = [
            _Found(m.start(), m.end(), self._supreme_court) for m in _UNITED_STATES_SUPREME_COURT_RE.finditer(text)
        ]
        found += self._find_aliases(text, words)
        found += self._find_names(text, words)
        found += self._find_types(text, words)
        registry_found = list(self._find_registry_names(text, words))
        # the circuit court of a district, abolished in 1911, isn't its district court
        found = [f for f in registry_found if f.court[1:] == ("Circuit Court", FEDERAL)] + found + registry_found
        found += self._find_cited_courts(text)
        for item in _keep_longest([*(self._extend(text, item) for item in found), *found]):
            identity = self._identify(text, item)
            yield CourtAnnotation(
                name=item.court.name,
                coords=(item.start, item.end),
                locale=locale,
                text=text[item.start : item.end],
                jurisdiction=item.court.jurisdiction,
                court_type=item.court.court_type,
                **identity,
            )

    def _extend(self, text: str, item: _Found) -> _Found:
        """
        Take in the words before a court, "Cincinnati Superior Court", or the part of a court after its name,
        "District Court of Appeal of Florida, Second District", if the whole is a more specific known court.
        """
        base = _resolve(_normalize(text[item.start : item.end]), None, None)
        before = None
        # "District" belongs to the name of a District Court of Appeal
        if item.court.name == item.court.court_type or text.startswith("District ", max(0, item.start - 9)):
            before = _CAPITALIZED_WORDS_RE.search(text, max(0, item.start - _CONTEXT_LENGTH), item.start)
        while before is not None:
            whole = _normalize(text[before.start() : item.end])
            resolution = _resolve(whole, None, None)
            if resolution.candidates and (base.court is not None or resolution.candidates != base.candidates):
                court = Court(whole, item.court.court_type, item.court.jurisdiction)
                if resolution.court is not None:
                    court = resolution.court.row
                item, base = _Found(before.start(), item.end, court), resolution
                break
            before = _CAPITALIZED_WORDS_RE.search(text, before.start() + 1, item.start)
        part = _COURT_PART_RE.match(text, item.end)
        if part is not None and base.candidates:
            court = _resolve(_normalize(text[item.start : part.end()]), None, None).court
            is_part = court is not None and (
                court in base.candidates if base.court is None else court.location == base.court.location
            )
            if is_part and court != base.court:
                return _Found(item.start, part.end(), court.row)
        return item

    @cached_property
    def _registry_courts(self) -> dict[str, list[str]]:
        """Ids of the courts by the names, in lower case, which the tables don't have."""
        registry = get_court_registry()
        courts: dict[str, list[str]] = defaultdict(list)
        for court_id, names in registry.names.items():
            court = registry.by_id[court_id]
            for name in names:
                for form in _get_name_variants(name, court.location):
                    key = form.lower()
                    is_new = key not in self.by_name and key not in self.court_types and court_id not in courts[key]
                    if is_new and _NAMED_COURT_RE.search(form):
                        courts[key].append(court_id)
        return {name: court_ids for name, court_ids in courts.items() if court_ids}

    @cached_property
    def _registry_index(self) -> _TermIndex:
        return _TermIndex(self._registry_courts, ignore_case=True)

    @cached_property
    def _first_words(self) -> set[str]:
        indexes = (self.name_index, self.alias_index, self.type_index, self._registry_index)
        return {word.lower() for index in indexes for word in index.lengths}

    def _find_registry_names(self, text: str, words: _Words) -> Generator[_Found]:
        """Find the courts which only the registry has."""
        for start, end, _ in self._registry_index.find(words):
            if text[start].isupper():
                written = _normalize(text[start:end])
                resolution = _resolve(written, None, None)
                if resolution.court is not None:
                    yield _Found(start, end, resolution.court.row)
                    continue
                jurisdiction, start, end = self._get_jurisdiction(text, start, end)
                resolution = _resolve(written, None, jurisdiction)
                if resolution.candidates:
                    row = resolution.candidates[0].row
                    is_known = resolution.court is not None
                    yield _Found(start, end, row if is_known else Court(written, row.court_type, jurisdiction))

    def _find_cited_courts(self, text: str) -> Generator[_Found]:
        """Find the courts which are given with the year of a decision in parentheses."""
        for match in _CITED_COURT_RE.finditer(text):
            written = match.group(1)
            # a state alone stands for its highest court only after the page of a citation
            if (
                _ABBREVIATED_COURT_RE.search(written) is None
                and _PAGE_RE.search(text, max(0, match.start() - 10), match.start()) is None
            ):
                continue
            written = _normalize(written)
            resolution = _resolve(written, int(match.group(2)), None)
            if resolution.court is not None:
                yield _Found(match.start(1), match.end(1), resolution.court.row)
            elif resolution.candidates:
                court_types = {court.row.court_type for court in resolution.candidates}
                jurisdictions = {"" if court.is_local else court.row.jurisdiction for court in resolution.candidates}
                if len(resolution.candidates) == 1:
                    # the state is missing from the text
                    jurisdictions = {""}
                yield _Found(
                    match.start(1),
                    match.end(1),
                    Court(
                        written,
                        court_types.pop() if len(court_types) == 1 else "",
                        jurisdictions.pop() if len(jurisdictions) == 1 else "",
                    ),
                )

    def _identify(self, text: str, item: _Found) -> dict:
        """Get the values of an annotation which tell what court it is, or what courts it can be."""
        registry = get_court_registry()
        year = _DECISION_YEAR_RE.match(text, item.end)
        resolution = _resolve(
            _normalize(text[item.start : item.end]), int(year.group(1)) if year else None, item.court.jurisdiction
        )
        courts = resolution.candidates
        is_certain = resolution.court is not None
        if not is_certain:
            row_ids = registry.ids_by_row.get(item.court, ())
            courts = tuple(registry.by_id[court_id] for court_id in row_ids) or courts
            is_certain = len(row_ids) == 1
        if is_certain and courts[0].is_local:
            # a table which has only one Marion County doesn't make it the one that is meant
            context = text[max(0, item.start - _CONTEXT_LENGTH) : item.end + _CONTEXT_LENGTH]
            is_certain = (
                item.court.jurisdiction.lower() in _normalize(context).lower()
                or _resolve(_normalize(text[item.start : item.end]), None, None).court is not None
            )
        if not is_certain:
            # "Saginaw County Circuit Court", if unknown, is none of the courts which are just called "Circuit Court"
            if item.court.name == item.court.court_type and _COUNTY_BEFORE_RE.search(
                text, max(0, item.start - 20), item.start
            ):
                courts = ()
            return {"candidate_ids": [court.court_id for court in courts]}
        court = courts[0]
        return {
            "court_id": court.court_id,
            "citation": court.citation,
            "start_date": court.start_date,
            "end_date": court.end_date,
            "candidate_ids": [court.court_id],
        }

    @property
    def _supreme_court(self) -> Court:
        return self.by_name[UNITED_STATES_SUPREME_COURT.lower()][0]

    def _find_aliases(self, text: str, words: _Words) -> Generator[_Found]:
        for start, end, alias in self.alias_index.find(words):
            courts = self.by_alias[alias]
            prefix = _COURT_FOR_PREFIX_RE.search(text, max(0, start - _CONTEXT_LENGTH), start)
            yield _Found(prefix.start() if prefix else start, end, self._merge(courts))

    def _find_names(self, text: str, words: _Words) -> Generator[_Found]:
        for start, end, name in self.name_index.find(words):
            courts = self.by_name[name]
            written = text[start:end]
            prefix = _COURT_FOR_PREFIX_RE.search(text, max(0, start - _CONTEXT_LENGTH), start)
            suffix = _COURT_SUFFIX_RE.match(text, end)
            if _is_generic(name) or _FEDERAL_CIRCUIT_RE.fullmatch(name):
                found = self._resolve_generic_name(text, start, suffix.end() if suffix else end, courts)
                if found is not None:
                    yield found._replace(start=min(found.start, prefix.start())) if prefix else found
                continue
            names_a_court = (
                prefix is not None
                or _COURT_WORD_RE.search(name) is not None
                or "panel" in name
                or _DIRECTED_DISTRICT_RE.match(name) is not None
                or _COURT_WORD_RE.search(self._get_phrase(text, start, end)) is not None
            )
            # table names of places are capitalized: "the northern district of Texas" is a place
            if not names_a_court or written[0].islower():
                continue
            court = self._resolve_name(text, start, end, courts, prefix)
            yield _Found(prefix.start() if prefix else start, suffix.end() if suffix else end, court)

    def _find_types(self, text: str, words: _Words) -> Generator[_Found]:
        for start, end, type_key in self.type_index.find(words):
            court_type = self.court_types[type_key]
            federal = _FEDERAL_PREFIX_RE.search(text, max(0, start - _CONTEXT_LENGTH), start)
            if federal or court_type.startswith(FEDERAL):
                full_type = FEDERAL_DISTRICT_COURT if court_type == "District Court" else court_type
                name = _normalize(text[start:end]) if text[start:end].istitle() else court_type
                yield _Found(federal.start() if federal else start, end, Court(name, full_type, FEDERAL))
                continue
            jurisdiction, start, end = self._get_jurisdiction(text, start, end)
            yield _Found(start, end, self._resolve_type(court_type, jurisdiction))

    def _resolve_type(self, court_type: str, jurisdiction: str) -> Court:
        """Name the court of a type and jurisdiction when the table has exactly one which is called so."""
        same_type = [
            court
            for court in self.courts_by_type.get((court_type, jurisdiction), ())
            if court_type.lower() in court.name.lower()
        ]
        if jurisdiction and len(same_type) == 1:
            return same_type[0]
        return Court(court_type, court_type, jurisdiction)

    def _resolve_name(self, text: str, start: int, end: int, courts: list[Court], prefix: re.Match | None) -> Court:
        if len(courts) == 1:
            return courts[0]
        # the district and the bankruptcy court of a district share their name
        context = prefix.group() if prefix else text[max(0, start - 20) : start]
        in_bankruptcy = _BANKRUPTCY_RE.search(context) is not None
        by_type = [court for court in courts if (court.court_type == BANKRUPTCY_COURT) == in_bankruptcy]
        courts = by_type or courts
        if len(courts) > 1:
            jurisdiction = self._get_jurisdiction(text, start, end)[0]
            courts = [court for court in courts if court.jurisdiction == jurisdiction] or courts
        return self._merge(courts)

    def _resolve_generic_name(self, text: str, start: int, end: int, courts: list[Court]) -> _Found | None:
        """
        Resolve a name such as "Ninth Circuit" or "First District", which says nothing about the place.
        """
        jurisdiction, full_start, full_end = self._get_jurisdiction(text, start, end)
        in_place = [court for court in courts if jurisdiction and court.jurisdiction == jurisdiction]
        if in_place and _COURT_WORD_RE.search(self._get_phrase(text, start, end)) is not None:
            return _Found(full_start, full_end, in_place[0])
        federal = [court for court in courts if court.jurisdiction == FEDERAL]
        if federal and not text[start:end].islower():
            return _Found(start, end, federal[0])
        return None

    def _get_jurisdiction(self, text: str, start: int, end: int) -> tuple[str, int, int]:
        """
        Get the jurisdiction which the words around a court give for it, and the bounds of the reference with it.
        """
        before = self.jurisdiction_before_re.search(text, max(0, start - _CONTEXT_LENGTH), start)
        if before is not None:
            return self._get_jurisdiction_name(before), before.start(), end
        after = self.jurisdiction_after_re.match(text, end)
        if after is not None:
            return self._get_jurisdiction_name(after), start, after.end()
        # "of" and a capitalized name that isn't in the tables: the court of some other place
        if re.compile(rf"{_WS}of{_WS}(?:the{_WS})?[A-Z]").match(text, end) is None:
            phrase_end = _PHRASE_END_RE.search(text, end)
            later_text = text[end : min(end + _CONTEXT_LENGTH, phrase_end.start() if phrase_end else len(text))]
            later = self.jurisdiction_later_re.match(later_text)
            if later is not None and _COURT_WORD_RE.search(later.group()) is None:
                return self._get_jurisdiction_name(later), start, end
        return "", start, end

    def _get_jurisdiction_name(self, match: re.Match) -> str:
        return self.jurisdictions[_normalize(match.group(1)).lower()]

    @staticmethod
    def _merge(courts: list[Court]) -> Court:
        """Describe several candidates by what they have in common."""
        first = courts[0]
        same_jurisdiction = all(court.jurisdiction == first.jurisdiction for court in courts)
        return first if same_jurisdiction else first._replace(jurisdiction="")

    @staticmethod
    def _get_phrase(text: str, start: int, end: int) -> str:
        """Get the part of the sentence around a name."""
        phrase_start = max(0, start - _CONTEXT_LENGTH)
        for match in _PHRASE_END_RE.finditer(text, phrase_start, start):
            phrase_start = match.end()
        phrase_end = _PHRASE_END_RE.search(text, end)
        return text[phrase_start : min(end + _CONTEXT_LENGTH, phrase_end.start() if phrase_end else len(text))]
