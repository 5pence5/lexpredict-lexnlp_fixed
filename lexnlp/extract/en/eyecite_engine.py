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
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Generator, Iterable
from contextvars import ContextVar
from functools import cache, lru_cache
from typing import Any

import ahocorasick
import courts_db
import numpy as np
import regex
from eyecite.helpers import (
    BACKWARD_SEEK,
    MAX_MATCH_CHARS,
    _process_case_name,
    add_pre_citation,
    clean_pin_cite,
    filter_citations,
    get_year,
    match_on_tokens,
    process_parenthetical,
)
from eyecite.models import (
    CaseCitation,
    CaseReferenceToken,
    CitationBase,
    CitationToken,
    Document,
    FullCaseCitation,
    FullJournalCitation,
    FullLawCitation,
    IdCitation,
    IdToken,
    ParagraphToken,
    PlaceholderCitationToken,
    ReferenceCitation,
    SectionToken,
    ShortCaseCitation,
    StopWordToken,
    SupraCitation,
    SupraToken,
    Token,
    TokenExtractor,
    UnknownCitation,
)
from eyecite.regexes import (
    POST_FULL_CITATION_REGEX,
    POST_SHORT_CITATION_REGEX,
    SUPRA_ANTECEDENT_REGEX,
    reference_pin_cite_re,
)
from eyecite.tokenizers import Tokenizer
from eyecite.utils import is_valid_name

# How far around a reporter its citation is looked for, not counting whitespace. A citation that runs into the end of
# this window is looked for again in a larger one.
_WINDOW_BEFORE = 60
_WINDOW_AFTER = 120

_WHITESPACE_RE = re.compile(r"\s+")
_WHOLE_WORD_RE = re.compile(r"(\S+)")
# "\s" in a table by code point; there is no whitespace above it
_LAST_WHITESPACE = 0x3000
_IS_WHITESPACE = np.array([chr(code).isspace() for code in range(_LAST_WHITESPACE + 2)])

# How eyecite's expressions begin
_BOUNDARY = "(?:^|[^a-zA-Z0-9])("
_GROUP_NAME_RE = re.compile(r"\?P<\w+>|\?:")
# A volume, year or title which has to be there and ends in a digit, right before the reporter
_DIGIT_LED_RE = re.compile(r"\((?:\\d|[][0-9(){}|*,+?-])*(?:\\d|[0-9]|\])(?:[+*]|\{[\d,]+\})?\)+ \??")
_LITERAL_RE = re.compile(r"(?:[A-Za-z ]|\\[. ])+(?![?*{])")
# A group up to its closing bracket, without alternatives of its own
_NO_ALTERNATIVES_RE = regex.compile(r"(?P<item>\\.|\[(?:\\.|[^]\\])*+\]|[^][()|\\]|\((?:(?&item)|\|)*+\))*+\)")


# Tokens that only help to read the citations around them
_CONTEXT_CONSTRUCTORS = (ParagraphToken.from_match, StopWordToken.from_match, PlaceholderCitationToken.from_match)


class _TextMap:
    """A text without its whitespace, and the way back to positions in the text."""

    def __init__(self, text: str):
        codes = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)
        kept = np.flatnonzero(~_IS_WHITESPACE[np.minimum(codes, _LAST_WHITESPACE + 1)])
        self.text = codes[kept].tobytes().decode("utf-32-le", "surrogatepass")
        self._kept = kept
        self._source_length = len(text)

    def to_source(self, position: int) -> int:
        return int(self._kept[position]) if position < len(self._kept) else self._source_length


def _is_digit_led(extractor: TokenExtractor) -> bool:
    """Tell if each match has a digit right before its reporter, not counting whitespace."""
    lead, found, _ = extractor.regex.removeprefix(_BOUNDARY).partition("(?P<reporter>")
    if not found or not extractor.regex.startswith(_BOUNDARY):
        return False
    # "(?:(?P<volume>1) )?" ends in a question mark and so isn't one
    return _DIGIT_LED_RE.fullmatch(_GROUP_NAME_RE.sub("", lead)) is not None


def _get_first_literal(extractor: TokenExtractor) -> str:
    """Get the text which each reporter of an expression starts with, or an empty string."""
    reporter = extractor.regex.partition("(?P<reporter>")[2]
    match = _LITERAL_RE.match(reporter)
    return match.group().replace("\\", "") if match and _NO_ALTERNATIVES_RE.match(reporter) else ""


class WindowedTokenizer(Tokenizer):
    """
    An eyecite tokenizer that runs each expression only where the text has one of its reporters.

    Nearly all expressions want a number before the reporter. Their reporters are looked up only where a number ends,
    which is far less often than names such as "A." and "Or." occur.
    """

    def __init__(self):
        super().__init__()
        self._everywhere: list[tuple[int, TokenExtractor, str]] = []
        after_digit: dict[str, list[int]] = defaultdict(list)
        anywhere: dict[str, list[int]] = defaultdict(list)
        for index, extractor in enumerate(self.extractors):
            strings = {_WHITESPACE_RE.sub("", string) for string in extractor.strings}
            if extractor.flags & re.IGNORECASE or "§" in strings:
                self._everywhere.append((index, extractor, ""))
                continue
            digit_led = _is_digit_led(extractor)
            if not strings:
                literal = _get_first_literal(extractor)
                if not digit_led or not literal:
                    self._everywhere.append((index, extractor, literal))
                    continue
                strings = {_WHITESPACE_RE.sub("", literal)}
            for string in strings:
                (after_digit if digit_led and not string[0].isdecimal() else anywhere)[string].append(index)

        self._after_digit = {string: tuple(indexes) for string, indexes in after_digit.items()}
        self._lengths: dict[str, list[int]] = defaultdict(list)
        for start, length in sorted({(string[:2], len(string)) for string in after_digit}):
            self._lengths[start].append(length)
        self._longest = max(map(len, [*after_digit, *anywhere]))
        first_characters = "".join(sorted({re.escape(string[0]) for string in after_digit}))
        self._digit_end_re = re.compile(rf"\d(?=[{first_characters}])")
        self._automaton = ahocorasick.Automaton()
        for string, indexes in anywhere.items():
            self._automaton.add_word(string, tuple(indexes))
        self._automaton.make_automaton()

    def _find_reporters(self, text: str) -> Generator[tuple[int, tuple[int, ...]]]:
        """Yield the end of each reporter in a text without whitespace, and its expressions."""
        for digit in self._digit_end_re.finditer(text):
            start = digit.end()
            # a reporter of one character is only listed under itself
            for beginning in {text[start : start + 2], text[start]}:
                for length in self._lengths.get(beginning, ()):
                    indexes = self._after_digit.get(text[start : start + length])
                    if indexes is not None and (length > 1) == (len(beginning) > 1):
                        yield start + length, indexes
        for last, indexes in self._automaton.iter(text):
            yield last + 1, indexes

    def extract_tokens(self, text: str) -> Generator[Token]:
        """Yield the tokens in the order of the extractors, which decides between equal matches."""
        yield from self._extract(text, (Token,))

    def tokenize_if_any(self, text: str, wanted: tuple[type[Token], ...]) -> tuple[list, list[tuple[int, Token]]]:
        """
        Tokenize a text, or stop early and return nothing if it has no token of the wanted types.

        Most contracts cite no case, and this spares them the search for the ends of sentences and case names.
        """
        tokens = self._extract(text, wanted)
        return _FoundTokens(tokens).tokenize(text) if tokens else ([], [])

    def _extract(self, text: str, wanted: tuple[type[Token], ...]) -> list[Token]:
        squeezed = _TextMap(text)
        ends: dict[int, list[int]] = defaultdict(list)
        for end, indexes in self._find_reporters(squeezed.text):
            for index in indexes:
                ends[index].append(end)
        found: list[tuple[int, list[Token]]] = []
        for index, reporter_ends in ends.items():
            extractor = self.extractors[index]
            windows = self._get_windows(reporter_ends, squeezed)
            matches: Iterable[re.Match] = self._match_windows(extractor, text, squeezed, windows)
            found.append((index, [extractor.get_token(match) for match in matches]))

        later = []
        for index, extractor, literal in self._everywhere:
            if extractor.constructor in _CONTEXT_CONSTRUCTORS:
                later.append((index, extractor))
            elif literal in text:
                found.append((index, [extractor.get_token(match) for match in self._match_everywhere(extractor, text)]))
        if not any(isinstance(token, wanted) for _, tokens in found for token in tokens) and Token not in wanted:
            return []
        for index, extractor in later:
            found.append((index, [extractor.get_token(match) for match in self._match_everywhere(extractor, text)]))
        found.sort(key=lambda item: item[0])
        return [token for _, tokens in found for token in tokens]

    def _get_windows(self, ends: list[int], squeezed: _TextMap) -> list[list[int]]:
        windows: list[list[int]] = []
        for reporter_end in sorted(ends):
            start = max(0, reporter_end - self._longest - _WINDOW_BEFORE)
            end = min(len(squeezed.text), reporter_end + _WINDOW_AFTER)
            if windows and start <= windows[-1][1]:
                windows[-1][1] = end
            else:
                windows.append([start, end])
        return windows

    @staticmethod
    def _match_everywhere(extractor: TokenExtractor, text: str) -> Iterable[re.Match]:
        if extractor.constructor == SectionToken.from_match:
            return _find_section_words(text)
        if extractor.constructor == PlaceholderCitationToken.from_match:
            # a blank line of underscores takes quadratic time
            return _get_placeholder_re(extractor).finditer(text)
        return _match_after_boundary(extractor, text)

    @staticmethod
    def _match_windows(
        extractor: TokenExtractor, text: str, squeezed: _TextMap, windows: list[list[int]]
    ) -> Generator[re.Match]:
        pattern = _get_inner_re(extractor.regex, extractor.flags)
        done = 0
        for start, end in windows:
            # the character before a citation is part of the expression, also if it is a space that starts the text
            position = max(done, squeezed.to_source(start) if start else 0)
            size = end - start
            while True:
                # the window ends after a character, so whitespace following it doesn't hide the end of a number
                limit = squeezed.to_source(end) if end < len(squeezed.text) else len(text)
                match = extractor.compiled_regex.match(text, 0, limit) if position == 0 else None
                match = match or pattern.search(text, position, limit)
                if match is None:
                    break
                if match.end() >= limit and limit < len(text):
                    size *= 2
                    end = min(len(squeezed.text), end + size)
                    continue
                yield match
                done = position = max(match.end(), position + 1)


class _FoundTokens(Tokenizer):
    """Puts tokens that were found before in order and splits the text between them."""

    def __init__(self, tokens: list[Token]):
        super().__init__(extractors=[])
        self._tokens = tokens

    def extract_tokens(self, text: str) -> Generator[Token]:
        yield from self._tokens


@cache
def _get_inner_re(pattern: str, flags: int) -> re.Pattern:
    """
    Get an expression without the choice to match at the start of the text.

    An expression that begins with "(?:^|\\s)" is tried in full at every character. Without "^", Python skips to the
    next whitespace.
    """
    for boundary, inner in (("(?:^|[^a-zA-Z0-9])", "[^a-zA-Z0-9]"), (r"(?:^|\s)", r"\s")):
        if pattern.startswith(boundary):
            return re.compile(inner + pattern.removeprefix(boundary), flags)
    return re.compile(pattern, flags)


def _match_after_boundary(extractor: TokenExtractor, text: str) -> Generator[re.Match]:
    first = extractor.compiled_regex.match(text)
    if first is not None:
        yield first
    yield from _get_inner_re(extractor.regex, extractor.flags).finditer(text, first.end() if first else 0)


def _find_section_words(text: str) -> Generator[re.Match]:
    """Find the words with a section mark. "\\S*§\\S*" is quadratic in the length of a word."""
    done = 0
    while (mark := text.find("§", done)) >= 0:
        start = mark
        while start > done and not text[start - 1].isspace():
            start -= 1
        match = _WHOLE_WORD_RE.match(text, start)
        if match is None:
            return
        yield match
        done = match.end()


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


def find_citations(text: str, sections: bool = True) -> list[CitationBase]:
    """
    Find all citations in a text, as ``eyecite.get_citations`` does.

    Two things differ on purpose. A parallel citation always takes the parties and year of the one before it, also when
    the case is mentioned again later, and one later mention of a case is reported for the latest citation of it.

    Args:
        text (str):
            The text. eyecite expects single spaces between words, and takes a line break as the end of a paragraph.

        sections (bool=True):
            False if a text with nothing but unknown "§" references may be skipped, which is faster.

    Returns:
        eyecite's citation objects in the order of the text.
    """
    if not text.strip():
        return []
    document = Document(plain_text=text)
    wanted = (CitationToken, IdToken, SupraToken, *([SectionToken] if sections else []))
    document.words, document.citation_tokens = _get_tokenizer().tokenize_if_any(text, wanted)
    if not document.citation_tokens:
        return []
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
        pin_cite, span_end, parenthetical = _extract_pin_cite(document.words, index)
        return IdCitation(
            token, index, span_end=span_end, metadata={"pin_cite": pin_cite, "parenthetical": parenthetical}
        )
    if isinstance(token, SupraToken):
        return _get_supra(document, index, token)
    if isinstance(token, SectionToken):
        return UnknownCitation(token, index)
    return None


# As eyecite.helpers.match_on_tokens and extract_pin_cite, which put these long expressions together for every call
_POST_FULL_CITATION_RE = regex.compile(rf"^(?:{POST_FULL_CITATION_REGEX})", regex.VERBOSE)
_POST_SHORT_CITATION_RE = regex.compile(rf"^(?:{POST_SHORT_CITATION_REGEX})", regex.VERBOSE)


def _match_forward(words: list, index: int, pattern: Any, prefix: str = "", strings_only: bool = False) -> Any:
    """Match an expression with the text that follows, up to the end of the paragraph."""
    parts, length = [prefix], len(prefix)
    for position in range(index, len(words)):
        word = words[position]
        if type(word) is not str:
            if strings_only or isinstance(word, ParagraphToken):
                break
            word = str(word)
        parts.append(word)
        length += len(word)
        if length >= MAX_MATCH_CHARS:
            break
    return pattern.search("".join(parts)[:MAX_MATCH_CHARS])


def _extract_pin_cite(words: list, index: int, prefix: str = "") -> tuple[str | None, int | None, str | None]:
    """Read the page and parenthetical after a citation that refers back to another."""
    match = _match_forward(words, index + 1, _POST_SHORT_CITATION_RE, prefix, strings_only=True)
    if not match:
        return None, None, None
    pin_cite, length = None, 0
    if match["pin_cite"]:
        pin_cite, length = clean_pin_cite(match["pin_cite"]), len(match["pin_cite"].rstrip(", "))
    return pin_cite, words[index].end + length - len(prefix), process_parenthetical(match["parenthetical"])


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
    _find_case_name(case, document)
    add_pre_citation(case, document)
    case.guess_court()
    case.guess_edition()
    return case


def _add_post_citation(citation: CaseCitationMatch, document: Document) -> None:
    """Read what follows a case citation: pin cite, court, date and parenthetical."""
    match = _match_forward(document.words, citation.index + 1, _POST_FULL_CITATION_RE)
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


_YEAR_IN_BRACKETS_RE = re.compile(r"\(\d{4}\)")
_FIRST_CAPITALIZED_RE = regex.compile(r"\b([A-Z][a-zA-Z0-9]*)\b.*")
_SMALL_WORD_START_RE = regex.compile(r"^(of|the|an|and)\s+")
_SMALL_WORD_AT_START_RE = regex.compile(r"^(of|the|an|and)\b", regex.IGNORECASE)
_NUMBER_END_RE = regex.compile(r"\b\d+\b$")
_SMALL_WORDS = frozenset(["of", "the", "an", "and"])


def _find_case_name(citation: CaseCitation, document: Document, short: bool = False) -> None:
    """
    Find the case name before a citation, by the rules of ``eyecite.helpers.find_case_name``.

    eyecite goes back word by word and asks several questions about each. Here the cheap ones come first, and an
    ordinary capitalized word needs none of the others.
    """
    words = document.words
    title_end = citation.index - 1
    versus = start = name = year = None
    name_length = plaintiff_length = 0

    def read(first: int) -> str:
        return "".join(map(str, words[first:title_end]))

    for index in range(citation.index - 1, max(citation.index - BACKWARD_SEEK, -1), -1):
        word = words[index]
        if word == ",":
            continue
        name_length += 1
        is_text = type(word) is str
        written = word if is_text else str(word)
        is_blank = not written.strip()
        if versus is not None and not is_blank:
            plaintiff_length += 1
        if not is_text and isinstance(word, CitationToken):
            title_end = index - 1
            continue
        if written.endswith((";", "”", '"')):
            start = index + 2
            name = read(start)
            break
        if written.startswith("("):
            if _YEAR_IN_BRACKETS_RE.match(written):
                title_end = index - 1
                year = written[1:5]
                continue
            if name_length > 3:
                start = index + 2 if written == "(" or (written[1].isalpha() and written[1].islower()) else index
                name = read(start)
                break
        is_small = not is_blank and not written[0].isupper() and written not in _SMALL_WORDS
        if versus is not None and is_small:
            start = index + 2
            name = _SMALL_WORD_START_RE.sub("", read(start))
            break
        if not is_text:
            if isinstance(word, PlaceholderCitationToken):
                title_end = index - 1
                continue
            if isinstance(word, StopWordToken) and word.groups["stop_word"] == "v":
                versus = word
                start = index - 2
                name = read(start)
                continue
        is_sentence_end = (
            versus is not None
            and plaintiff_length > 1
            and len(written) > 4
            and written.endswith(".")
            and written[0].isupper()
        )
        if is_sentence_end or (not is_text and isinstance(word, StopWordToken)):
            start = index + 2
            name = read(start)
            break
        if versus is None and is_small and written[0].isalpha():
            if written in ("ex", "rel."):
                continue
            if isinstance(word, SupraToken):
                title_end = index - 1
                continue
            start = index + 2
            name = read(start)
            match = _FIRST_CAPITALIZED_RE.search(name)
            name = name[match.start() :] if match else None
            break
        if index == 0:
            start = 0
            name = _SMALL_WORD_AT_START_RE.sub("", read(0))
            if _NUMBER_END_RE.search(name):
                name = None

    if name:
        state = {"candidate_case_name": name, "v_token": versus, "start_index": start, "pre_cite_year": year}
        _process_case_name(citation, document, state, short)


def _get_short_citation(document: Document, index: int, token: CitationToken) -> ShortCaseCitation:
    pin_cite, span_end, parenthetical = _extract_pin_cite(document.words, index, prefix=token.groups["page"] or "")
    citation = ShortCaseCitation(
        token,
        index,
        exact_editions=token.exact_editions,
        variation_editions=token.variation_editions,
        span_end=span_end or 0,
        full_span_end=max(span_end or 0, token.end),
        metadata={"pin_cite": pin_cite, "parenthetical": parenthetical},
    )
    _find_case_name(citation, document, short=True)
    citation.guess_edition()
    citation.guess_court()
    return citation


def _get_supra(document: Document, index: int, token: SupraToken) -> SupraCitation:
    pin_cite, span_end, parenthetical = _extract_pin_cite(document.words, index)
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
