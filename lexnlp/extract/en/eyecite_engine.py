"""A fast path through eyecite, Free Law Project's citation parser.

eyecite knows several thousand reporter spellings and holds one regular expression for each. Its default tokenizer
narrows them down with an Aho-Corasick search, but then runs every one that is left over the whole text, and it scans
the rest of the text again for each case it finds. Here the search also says *where* a reporter was seen, so each
expression only looks at the text around it, and later mentions of a party are found in one pass.

The citations are those of ``eyecite.get_citations``; ``tests/test_eyecite_engine.py`` compares the two. eyecite is
optional (``pip install lexnlp[citations]``): importing this module without it raises ``ImportError``.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import logging
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Generator, Iterable
from contextvars import ContextVar
from functools import cache, lru_cache
from typing import Any

import ahocorasick
import courts_db
import regex
from eyecite.helpers import (
    add_pre_citation,
    clean_pin_cite,
    extract_pin_cite,
    filter_citations,
    find_case_name,
    get_year,
    match_on_tokens,
    process_parenthetical,
)
from eyecite.models import (
    CaseReferenceToken,
    CitationBase,
    CitationToken,
    Document,
    FullCaseCitation,
    FullJournalCitation,
    FullLawCitation,
    IdCitation,
    IdToken,
    PlaceholderCitationToken,
    ReferenceCitation,
    SectionToken,
    ShortCaseCitation,
    SupraCitation,
    SupraToken,
    Token,
    TokenExtractor,
    UnknownCitation,
)
from eyecite.regexes import POST_FULL_CITATION_REGEX, SUPRA_ANTECEDENT_REGEX, reference_pin_cite_re
from eyecite.tokenizers import Tokenizer
from eyecite.utils import is_valid_name

# How far around a reporter its citation is looked for, not counting whitespace. A citation that runs into the end of
# this window is looked for again in a larger one.
_WINDOW_BEFORE = 60
_WINDOW_AFTER = 120

_WHITESPACE_RE = re.compile(r"\s+")
_SECTION_WORD_RE = re.compile(r"\S+")
_WHOLE_WORD_RE = re.compile(r"(\S+)")


class _TextMap:
    """A text without its whitespace, and the way back to positions in the text."""

    def __init__(self, text: str):
        kept, self._starts, self._shifts = [], [0], [0]
        position = shift = 0
        for space in _WHITESPACE_RE.finditer(text):
            kept.append(text[position : space.start()])
            shift += space.end() - space.start()
            position = space.end()
            self._starts.append(position - shift)
            self._shifts.append(shift)
        kept.append(text[position:])
        self.text = "".join(kept)

    def to_source(self, position: int) -> int:
        return position + self._shifts[bisect_right(self._starts, position) - 1]


class WindowedTokenizer(Tokenizer):
    """
    An eyecite tokenizer that runs each expression only where the text has one of its reporters.
    """

    def __init__(self):
        super().__init__()
        self._everywhere: list[tuple[int, TokenExtractor]] = []
        extractors_by_string: dict[str, list[int]] = defaultdict(list)
        for index, extractor in enumerate(self.extractors):
            if extractor.strings and not extractor.flags & re.IGNORECASE and "§" not in extractor.strings:
                for string in extractor.strings:
                    extractors_by_string[_WHITESPACE_RE.sub("", string)].append(index)
            else:
                self._everywhere.append((index, extractor))
        self._automaton = ahocorasick.Automaton()
        for string, indexes in extractors_by_string.items():
            self._automaton.add_word(string, (len(string), tuple(indexes)))
        self._automaton.make_automaton()

    def extract_tokens(self, text: str) -> Generator[Token]:
        """Yield the tokens in the order of the extractors, which decides between equal matches."""
        squeezed = _TextMap(text)
        windows: dict[int, list[list[int]]] = {}
        for last, (length, indexes) in self._automaton.iter(squeezed.text):
            start = max(0, last + 1 - length - _WINDOW_BEFORE)
            end = min(len(squeezed.text), last + 1 + _WINDOW_AFTER)
            for index in indexes:
                spans = windows.setdefault(index, [])
                if spans and start <= spans[-1][1]:
                    spans[-1][1] = end
                else:
                    spans.append([start, end])

        everywhere = dict(self._everywhere)
        for index in sorted([*windows, *everywhere]):
            extractor = self.extractors[index]
            if index in everywhere:
                matches: Iterable[re.Match] = self._match_everywhere(extractor, text)
            else:
                matches = self._match_windows(extractor, text, squeezed, windows[index])
            for match in matches:
                yield extractor.get_token(match)

    @staticmethod
    def _match_everywhere(extractor: TokenExtractor, text: str) -> Iterable[re.Match]:
        if extractor.constructor == SectionToken.from_match:
            # "\S*§\S*" is quadratic in the length of a word
            return (
                match
                for word in _SECTION_WORD_RE.finditer(text)
                if "§" in word.group() and (match := _WHOLE_WORD_RE.match(text, word.start())) is not None
            )
        if extractor.constructor == PlaceholderCitationToken.from_match:
            # so is a blank line of underscores
            return _get_placeholder_re(extractor).finditer(text)
        return extractor.get_matches(text)

    @staticmethod
    def _match_windows(
        extractor: TokenExtractor, text: str, squeezed: _TextMap, windows: list[list[int]]
    ) -> Generator[re.Match]:
        pattern = extractor.compiled_regex
        done = 0
        for start, end in windows:
            position = max(done, squeezed.to_source(start))
            size = end - start
            while True:
                # the window ends after a character, so whitespace following it doesn't hide the end of a number
                limit = squeezed.to_source(end) if end < len(squeezed.text) else len(text)
                match = pattern.search(text, position, limit)
                if match is None:
                    break
                if match.end() >= limit and limit < len(text):
                    size *= 2
                    end = min(len(squeezed.text), end + size)
                    continue
                yield match
                done = position = max(match.end(), position + 1)


@cache
def _get_placeholder_re_of(pattern: str, flags: int) -> re.Pattern:
    return re.compile(r"(?<![_—–-])" + pattern.replace("[_—–-]+", "[_—–-]++", 1), flags)


def _get_placeholder_re(extractor: TokenExtractor) -> re.Pattern:
    return _get_placeholder_re_of(extractor.regex, extractor.flags)


@cache
def _get_tokenizer() -> WindowedTokenizer:
    return WindowedTokenizer()


@cache
def _get_court_names() -> tuple[dict[str, str], list[tuple[str, str]]]:
    names = [(re.sub(r"\W", "", court["citation_string"]).lower(), str(court["id"])) for court in courts_db.courts]
    exact: dict[str, str] = {}
    for name, court_id in names:
        exact.setdefault(name, court_id)
    return exact, names


@lru_cache(maxsize=4096)
def get_court_id(abbreviation: str) -> str | None:
    """
    Get the CourtListener id of a court from how a citation writes it: "9th Cir." is ``ca9``.

    Works as ``eyecite.helpers.get_court_by_paren``, which goes through all courts every time.
    """
    written = re.sub(r"\W", "", abbreviation).lower()
    if not written:
        return None
    exact, names = _get_court_names()
    if written in exact:
        return exact[written]
    return next((court_id for name, court_id in reversed(names) if name.startswith(written)), None)


class CaseCitationMatch(FullCaseCitation):
    """A full case citation which also keeps how its court is written."""

    court_text: str | None = None


# eyecite logs every pair of overlapping citations as a warning, which floods the log for ordinary opinions
_silent: ContextVar[bool] = ContextVar("_silent", default=False)
logging.getLogger("eyecite.helpers").addFilter(lambda record: not _silent.get())


def find_citations(text: str) -> list[CitationBase]:
    """
    Find all citations in a text, as ``eyecite.get_citations`` does.

    Two things differ on purpose. A parallel citation always takes the parties and year of the one before it, also when
    the case is mentioned again later, and one later mention of a case is reported for the latest citation of it.

    Args:
        text (str):
            The text. eyecite expects single spaces between words, and takes a line break as the end of a paragraph.

    Returns:
        eyecite's citation objects in the order of the text.
    """
    if not text.strip():
        return []
    document = Document(plain_text=text)
    document.tokenize(_get_tokenizer())
    citations: list[CitationBase] = []
    previous: CitationBase | None = None
    for index, token in document.citation_tokens:
        citation = _get_citation(document, index, token)
        if citation is None:
            continue
        if isinstance(citation, FullCaseCitation) and isinstance(previous, FullCaseCitation):
            citation.is_parallel_citation(previous)
        citation.document = document
        citations.append(citation)
        previous = citation
    citations.extend(_find_references(document, [c for c in citations if isinstance(c, FullCaseCitation)]))

    reset = _silent.set(True)
    try:
        return filter_citations(citations)
    finally:
        _silent.reset(reset)


def _get_citation(document: Document, index: int, token: Token) -> CitationBase | None:
    if isinstance(token, CitationToken):
        return _get_short_citation(document, index, token) if token.short else _get_full(document, index, token)
    if isinstance(token, IdToken):
        pin_cite, span_end, parenthetical = extract_pin_cite(document.words, index)
        return IdCitation(
            token, index, span_end=span_end, metadata={"pin_cite": pin_cite, "parenthetical": parenthetical}
        )
    if isinstance(token, SupraToken):
        return _get_supra(document, index, token)
    if isinstance(token, SectionToken):
        return UnknownCitation(token, index)
    return None


def _get_full(document: Document, index: int, token: CitationToken) -> CitationBase:
    editions: dict[str, Any] = {
        "exact_editions": token.exact_editions,
        "variation_editions": token.variation_editions,
    }
    sources = {edition.reporter.source for edition in token.exact_editions or token.variation_editions}
    if "reporters" not in sources:
        kind = FullLawCitation if "laws" in sources else FullJournalCitation
        citation = kind(token, index, **editions)
        citation.add_metadata(document)
        return citation
    case = CaseCitationMatch(token, index, **editions)
    _add_post_citation(case, document)
    find_case_name(case, document)
    add_pre_citation(case, document)
    case.guess_court()
    case.guess_edition()
    return case


def _add_post_citation(citation: CaseCitationMatch, document: Document) -> None:
    """Read what follows a case citation: pin cite, court, date and parenthetical."""
    match = match_on_tokens(document.words, citation.index + 1, POST_FULL_CITATION_REGEX)
    if not match:
        return
    metadata = citation.metadata
    cite_end = citation.span()[1]
    citation.full_span_end = cite_end + match.end()
    metadata.pin_cite = clean_pin_cite(match["pin_cite"]) or None
    if match["pin_cite"]:
        metadata.pin_cite_span_end = cite_end + len(match["pin_cite"])
    metadata.extra = (match["extra"] or "").strip() or None
    metadata.parenthetical = process_parenthetical(match["parenthetical"])
    if metadata.parenthetical is not None:
        citation.full_span_end -= len(match["parenthetical"]) - len(metadata.parenthetical)
    metadata.year, metadata.month, metadata.day = match["year"], match["month"], match["day"]
    if match["year"]:
        citation.year = get_year(match["year"])
    if match["court"]:
        citation.court_text = match["court"].strip(" ,")
        metadata.court = get_court_id(match["court"])


def _get_short_citation(document: Document, index: int, token: CitationToken) -> ShortCaseCitation:
    pin_cite, span_end, parenthetical = extract_pin_cite(document.words, index, prefix=token.groups["page"] or "")
    citation = ShortCaseCitation(
        token,
        index,
        exact_editions=token.exact_editions,
        variation_editions=token.variation_editions,
        span_end=span_end or 0,
        full_span_end=max(span_end or 0, token.end),
        metadata={"pin_cite": pin_cite, "parenthetical": parenthetical},
    )
    find_case_name(citation, document, short=True)
    citation.guess_edition()
    citation.guess_court()
    return citation


def _get_supra(document: Document, index: int, token: SupraToken) -> SupraCitation:
    pin_cite, span_end, parenthetical = extract_pin_cite(document.words, index)
    match = match_on_tokens(document.words, index - 1, SUPRA_ANTECEDENT_REGEX, strings_only=True, forward=False)
    return SupraCitation(
        token,
        index,
        full_span_start=token.start - (len(match.group()) if match else 0),
        full_span_end=span_end or token.end,
        span_end=span_end,
        metadata={
            "antecedent_guess": match["antecedent"] if match else None,
            "pin_cite": pin_cite,
            "parenthetical": parenthetical,
            "volume": match["volume"] if match else None,
        },
    )


# A party name and the page after it, as eyecite writes it. The name is matched beforehand.
_REFERENCE_PIN_CITE_RE = regex.compile(reference_pin_cite_re([""]).removeprefix(r"\b(?:)"), regex.VERBOSE)


def _find_references(document: Document, cases: list[FullCaseCitation]) -> Generator[ReferenceCitation]:
    """
    Find the places after a citation where the case is mentioned by the name of a party and a page: "Roe at 153".
    """
    text = document.plain_text
    cited_before: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for case in cases:
        for party in ("plaintiff", "defendant"):
            name = getattr(case.metadata, party)
            if name and is_valid_name(name):
                cited_before[name].append((case.span()[1], party))
    if not cited_before:
        return
    names = ahocorasick.Automaton()
    for name in cited_before:
        names.add_word(name, name)
    names.make_automaton()
    for last, name in names.iter(text):
        start, end = last + 1 - len(name), last + 1
        if start and (text[start - 1].isalnum() or text[start - 1] == "_"):
            continue
        citations = cited_before[name]
        latest = bisect_left(citations, (start + 1,)) - 1
        if latest < 0 or (match := _REFERENCE_PIN_CITE_RE.match(text, end)) is None:
            continue
        yield ReferenceCitation(
            CaseReferenceToken(data=text[start : match.end()], start=start, end=match.end()),
            index=0,
            span_start=start,
            span_end=match.end(),
            full_span_start=start,
            full_span_end=match.end(),
            metadata={citations[latest][1]: name, "pin_cite": match["pin_cite"]},
            document=document,
        )
