"""Locating and resolving references to courts in English text.

The court tables describe courts by name, type and jurisdiction, but documents rarely repeat a table entry
literally: "the United States Bankruptcy Court for the Southern District of New York" is one court whose table name is
"Southern District of New York". This module reads such references as a whole and only names a jurisdiction which the
text itself supports, so a bare "Supreme Court" is not attributed to whichever state comes first in the table.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import re
from collections import defaultdict
from collections.abc import Generator, Iterable
from typing import NamedTuple

from lexnlp.extract.common.annotations.court_annotation import CourtAnnotation
from lexnlp.extract.common.universal_court_parser import ParserInitParams, UniversalCourtsParser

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

# The longest text that is looked at before and after a name.
_CONTEXT_LENGTH = 160


class Court(NamedTuple):
    """One row of the court tables."""

    name: str
    court_type: str
    jurisdiction: str


class _Term(NamedTuple):
    pattern: re.Pattern
    text: str


class _Found(NamedTuple):
    start: int
    end: int
    court: Court


class _TermIndex:
    """Finds the longest of many terms at every word of a text."""

    def __init__(self, terms: Iterable[str], ignore_case: bool):
        self.ignore_case = ignore_case
        by_first_word: dict[str, list[_Term]] = defaultdict(list)
        for term in sorted(set(terms), key=lambda t: (-len(t), t)):
            words = term.split()
            first_word = _WORD_RE.match(words[0])
            if first_word is None:
                continue
            pattern = re.compile(
                _WS.join(re.escape(word) for word in words) + r"(?!\w)", re.IGNORECASE if ignore_case else 0
            )
            by_first_word[self._key(first_word.group())].append(_Term(pattern, term))
        self.by_first_word = dict(by_first_word)

    def _key(self, word: str) -> str:
        word = word.rstrip(".'’`")
        return word.lower() if self.ignore_case else word

    def find(self, text: str) -> Generator[tuple[int, int, str]]:
        for word in _WORD_RE.finditer(text):
            for term in self.by_first_word.get(self._key(word.group()), ()):
                match = term.pattern.match(text, word.start())
                if match is not None:
                    yield match.start(), match.end(), term.text
                    break


def _normalize(name: str) -> str:
    return " ".join(name.split())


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
        found = [
            _Found(m.start(), m.end(), self._supreme_court) for m in _UNITED_STATES_SUPREME_COURT_RE.finditer(text)
        ]
        found += self._find_aliases(text)
        found += self._find_names(text)
        found += self._find_types(text)
        found.sort(key=lambda f: (f.start - f.end, f.start))
        accepted: list[_Found] = []
        for item in found:
            if all(item.end <= other.start or item.start >= other.end for other in accepted):
                accepted.append(item)
        for item in sorted(accepted):
            yield CourtAnnotation(
                name=item.court.name,
                coords=(item.start, item.end),
                locale=locale,
                text=text[item.start : item.end],
                jurisdiction=item.court.jurisdiction,
                court_type=item.court.court_type,
            )

    @property
    def _supreme_court(self) -> Court:
        return self.by_name[UNITED_STATES_SUPREME_COURT.lower()][0]

    def _find_aliases(self, text: str) -> Generator[_Found]:
        for start, end, alias in self.alias_index.find(text):
            courts = self.by_alias[alias]
            prefix = _COURT_FOR_PREFIX_RE.search(text, max(0, start - _CONTEXT_LENGTH), start)
            yield _Found(prefix.start() if prefix else start, end, self._merge(courts))

    def _find_names(self, text: str) -> Generator[_Found]:
        for start, end, name in self.name_index.find(text):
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
                or _DIRECTED_DISTRICT_RE.match(name) is not None
                or _COURT_WORD_RE.search(self._get_phrase(text, start, end)) is not None
            )
            # table names of places are capitalized: "the northern district of Texas" is a place
            if not names_a_court or written[0].islower():
                continue
            court = self._resolve_name(text, start, end, courts, prefix)
            yield _Found(prefix.start() if prefix else start, suffix.end() if suffix else end, court)

    def _find_types(self, text: str) -> Generator[_Found]:
        for start, end, type_key in self.type_index.find(text):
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
