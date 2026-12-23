"""Citations of cases in every form, linked to what they refer to.

``get_case_citation_list`` finds full citations ("Roe v. Wade, 410 U.S. 113, 153 (1973)") and the forms that refer back
to them: short ("410 U.S. at 153"), supra, id. and by name ("Roe at 153"). Citations of laws and journals which eyecite
knows are reported too, because "id." may refer to them.

Finding is done by eyecite, which is optional: ``pip install lexnlp[citations]``. Linking is done here, with rules and
not with a model, and prefers no link to a doubtful one:

* A short citation needs one case of its volume and reporter whose first page is not after the cited page.
* Supra and a name need exactly one earlier case with a party of that name.
* Id. refers to the citation before it. Citations in its parenthetical ("citing ...") don't count. No link is made after
  a citation that was not linked itself or is part of a quotation, after several authorities cited together, after an
  unknown "§" reference or the usual forms of the record ("Dkt.", "Tr."), if the page lies before the case or more than
  150 pages into it, or if a law is cited by page or a case by section.
* "Aff'd" and "cert. denied" citations are authorities of their own, but id. after them means the case before them.

The rules can't see every other source: an "id." after a book or an unusual reference to the record is linked to the
citation before it.
"""

# eyecite is optional, and the annotations below name its classes
from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Generator, Iterable
from dataclasses import dataclass, field

from lexnlp.extract.common.annotations.case_citation_annotation import CaseCitationAnnotation
from lexnlp.extract.en.court_registry import resolve_court

try:
    from eyecite.models import (
        CitationBase,
        FullCaseCitation,
        FullCitation,
        FullLawCitation,
        IdCitation,
        ReferenceCitation,
        ShortCaseCitation,
        SupraCitation,
        UnknownCitation,
    )

    from lexnlp.extract.en import eyecite_engine

    EYECITE_INSTALLED = True
except ImportError:  # pragma: no cover - depends on the environment
    EYECITE_INSTALLED = False

# No opinion is longer than this, as in eyecite.
MAX_OPINION_PAGES = 150
MAX_PARALLELS = 20
MAX_PARENTHETICAL = 5000

# Whitespace other than a single space, which stays as it is
_WHITESPACE_RE = re.compile(r" \s+|[^\S ]\s*")
# Where a space is missing before a date: "(6th Cir.2003)", which eyecite reads as no date at all
_MISSING_SPACE_RE = re.compile(
    r"\.(?<=[A-Za-z]\.)(?=(?:(?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)[a-z]{0,6}\.? ?\d{1,2}, ?)?"
    r"(?:1[6-9]|20)\d\d[)\]])"
)
_NUMBER_RANGE_DASH_RE = re.compile(r"(?<=\d)[‐‑–—](?=\d)")
# A line which ends like this goes on in the next one; so does one that is followed by a small letter or a number.
_OPEN_LINE_END_RE = re.compile(r"(?:[\d,(\[&§-]|\b(?:v|vs|No|Nos|Inc|Co|Corp|Ltd|[A-Z]|[A-Z][a-z]{1,3})\.)$")
_SENTENCE_END_RE = re.compile(r"[.?!:;][\"'”’)\]]*$")

_VERSUS_RE = re.compile(r"\s+vs?\.?\s+")
_SIGNAL_RE = re.compile(
    r"^(?:id|(?:but\s+)?see(?:\s+(?:also|generally|e\.g\.))?|cf|accord|compare|contra|e\.g|quoting|citing|also|and|with|in"
    r"(?!\s+re\b)|under)\b[.,]*\s+",
    re.IGNORECASE,
)
_NAME_BEFORE_SUPRA_RE = re.compile(
    r"((?:[A-Z][\w.'’&-]*,? +(?:(?:of|the|and|&|v\.) +)*){0,5}[A-Z][\w.'’&-]*),? +(?:\d+ +)?$"
)
_NAME_WORD_RE = re.compile(r"\w+")
_PIN_CITE_RE = re.compile(
    r",?\s*(at (?:pp?\. ?)?\*? ?\d+(?:-\d+)?(?:,? (?:nn?|fn)\. ?\d+)?(?:, \*?\d+(?:-\d+)?(?! ?[A-Z]))*)(?!\w)"
)
_FIRST_NUMBER_RE = re.compile(r"\d+")
_BETWEEN_PARALLELS_RE = re.compile(r"[\s,\[\]]*")
_NOT_NAMES = frozenset(
    [
        "a",
        "an",
        "and",
        "co",
        "company",
        "corp",
        "corporation",
        "for",
        "in",
        "inc",
        "llc",
        "llp",
        "lp",
        "ltd",
        "of",
        "re",
        "see",
        "the",
        "v",
        "vs",
        "united",
        "states",
        "state",
        "people",
        "city",
        "county",
        "us",
        "id",
        "supra",
        "note",
        "at",
        "also",
        "ex",
        "rel",
        "et",
        "al",
    ]
)


class NormalizedText:
    """
    A text as eyecite expects it, and the way back to positions in the source.

    Whitespace is reduced to one space, or one line break between paragraphs, and lines of a wrapped paragraph are
    joined. A space is added in "(6th Cir.2003)". Dashes in number ranges become hyphens.
    """

    def __init__(self, source: str):
        parts, self._starts, self._shifts = [], [0], [0]
        position = length = 0
        line_start = 0
        gaps = [(match.start(), match.end()) for match in _WHITESPACE_RE.finditer(source)]
        if missing := [(match.end(), match.end()) for match in _MISSING_SPACE_RE.finditer(source)]:
            gaps = sorted(gaps + missing)
        for start, end in gaps:
            parts.append(source[position:start])
            length += start - position
            position = end
            replacement = " "
            space = source[start:end]
            if "\n" in space or "\r" in space:
                if self._ends_paragraph(source, line_start, start, end):
                    replacement = "\n"
                line_start = position
            parts.append(replacement)
            length += 1
            if self._shifts[-1] != position - length:
                self._starts.append(length)
                self._shifts.append(position - length)
        parts.append(source[position:])
        self.source = source
        self.text = _NUMBER_RANGE_DASH_RE.sub("-", "".join(parts))

    @staticmethod
    def _ends_paragraph(source: str, line_start: int, start: int, end: int) -> bool:
        if source.count("\n", start, end) > 1:
            return True
        line_end = source[max(line_start, start - 12) : start]
        next_character = source[end : end + 1]
        if next_character.islower() or next_character.isdigit() or next_character in "([§&":
            return False
        if _OPEN_LINE_END_RE.search(line_end):
            return False
        # a short line is a heading, or the last one of its paragraph
        return start - line_start < 40 or _SENTENCE_END_RE.search(line_end) is not None

    def to_source(self, start: int, end: int) -> tuple[int, int]:
        """Get the coordinates in the source, without whitespace at the ends."""
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        if start == end:
            return self._shift(start), self._shift(start)
        return self._shift(start), self._shift(end - 1) + 1

    def _shift(self, position: int) -> int:
        return position + self._shifts[bisect_right(self._starts, position) - 1]


@dataclass
class _Authority:
    """A document which the text cites."""

    number: int
    antecedent: int
    source_type: str
    has_paragraphs: bool = False
    first_pages: dict[tuple[str, str], int | None] = field(default_factory=dict)
    names: set[frozenset[str]] = field(default_factory=set)

    def has_page(self, pin_cite: str | None, volume_and_reporter: tuple[str, str] | None = None) -> bool:
        """Tell if a page can be part of the document. A page in any of its reporters will do."""
        pin_cite = pin_cite or ""
        if self.source_type == "law":
            return not pin_cite or "§" in pin_cite or self.has_paragraphs
        number = _FIRST_NUMBER_RE.search(pin_cite)
        if "§" in pin_cite or ("¶" in pin_cite and not self.has_paragraphs):
            return False
        if number is None or "¶" in pin_cite or "*" in pin_cite or self.source_type != "case":
            return True
        first_pages = (
            [self.first_pages.get(volume_and_reporter)] if volume_and_reporter else [*self.first_pages.values()]
        )
        page = int(number.group())
        return any(first is None or first <= page <= first + MAX_OPINION_PAGES for first in first_pages)


def get_case_citations(text: str, kinds: Iterable[str] | None = None) -> Generator[CaseCitationAnnotation]:
    """
    Get the citations in a text. See ``get_case_citation_list``.
    """
    yield from get_case_citation_list(text, kinds)


def get_case_citation_list(text: str, kinds: Iterable[str] | None = None) -> list[CaseCitationAnnotation]:
    """
    Get the citations in a text, each linked to the document it refers to where that is clear.

    Args:
        text (str):
            An input string.

        kinds (Iterable[str] | None):
            Kinds to return: "full", "short", "supra", "id", "reference". All by default. ``antecedent`` counts all
            kinds, so leave this out to follow it.

    Returns:
        A list of CaseCitationAnnotation in the order of the text.

    Raises:
        ImportError: If eyecite is not installed.
    """
    if not EYECITE_INSTALLED:
        raise ImportError("Case citations need eyecite: pip install lexnlp[citations]")
    normalized = NormalizedText(text)
    found = eyecite_engine.find_citations(normalized.text, sections=False)
    # overlapping citations are listed by where their case name starts, which isn't the order they are read in
    found.sort(key=lambda citation: (citation.span()[0], citation.span()[1]))
    for citation in found:
        _complete_pin_cite(normalized.text, citation)
    embedded = _find_embedded(normalized.text, found)
    citations = _Resolver(normalized, found, embedded).resolve()
    if kinds is not None:
        wanted = frozenset(kinds)
        citations = [citation for citation in citations if citation.kind in wanted]
    return citations


def _complete_pin_cite(text: str, citation: CitationBase) -> None:
    """
    Add the page that eyecite leaves out before some parentheticals: "Id. at 417 (quoting ...)".

    Without it, the parenthetical would not be seen as one of this citation.
    """
    if citation.metadata.pin_cite or isinstance(citation, UnknownCitation):
        return
    match = _PIN_CITE_RE.match(text, citation.span()[1])
    if match is not None:
        citation.metadata.pin_cite = match.group(1)
        citation.metadata.pin_cite_span_end = match.end()


def _get_cite_span(citation: CitationBase) -> tuple[int, int]:
    """Get the position of a citation with its pin cite."""
    start, end = citation.span()
    return start, max(end, citation.metadata.pin_cite_span_end or end)


def _find_embedded(text: str, citations: list[CitationBase]) -> list[bool]:
    """
    Tell which citations stand in a parenthetical that follows another citation.
    """
    result = []
    # for each open bracket: whether it follows a citation
    brackets: list[bool] = []
    last_end = -10
    position = 0
    for citation in citations:
        start, end = _get_cite_span(citation)
        for match in _BRACKET_RE.finditer(text, position, max(position, start)):
            if match.group() == "\n":
                brackets.clear()
                last_end = -10
            elif match.group() == "(":
                brackets.append(match.start() - last_end <= 2 or _QUOTING_RE.match(text, match.end()) is not None)
            elif brackets and brackets.pop():
                last_end = match.end()
        result.append(any(brackets))
        if not isinstance(citation, UnknownCitation):
            last_end = end
        position = max(position, end)
    return result


_BRACKET_RE = re.compile(r"[()\n]")
_QUOTING_RE = re.compile(
    r"(?:(?:internal|citations?|quotations?)[^()\n]{0,60}[;,] ?)?(?:quoting|citing)\b", re.IGNORECASE
)


class _Resolver:
    """Goes through the citations of a text once and links them."""

    def __init__(self, text: NormalizedText, found: list[CitationBase], embedded: list[bool]):
        self.text = text
        self.found = found
        self.embedded = embedded
        self.result: list[CaseCitationAnnotation] = []
        self.authorities: list[_Authority] = []
        self.by_citation: dict[tuple, _Authority] = {}
        self.by_volume: dict[tuple[str, str], list[_Authority]] = defaultdict(list)
        self.by_name_word: dict[str, list[_Authority]] = defaultdict(list)
        # what "id." refers to, or why it can't be told; outside and inside of a parenthetical
        self.last: _Authority | None = None
        self.last_problem = "nothing is cited before it"
        self.last_embedded: _Authority | None = None
        self.last_end = 0

    def resolve(self) -> list[CaseCitationAnnotation]:
        for citation, embedded in zip(self.found, self.embedded, strict=True):
            if isinstance(citation, ReferenceCitation) and not (citation.metadata.pin_cite or "").startswith("at "):
                # "Life of George Washington 69"
                continue
            if isinstance(citation, UnknownCitation):
                self._note_unknown(citation, embedded)
                continue
            annotation = self._annotate(citation)
            annotation.embedded = embedded
            if not embedded:
                self.last_embedded = None
            authority, problem = self._link(citation, annotation, embedded)
            if authority is not None:
                annotation.authority = authority.number
                annotation.source_type = authority.source_type
                if annotation.kind != "full":
                    annotation.antecedent = authority.antecedent
                    self._describe(annotation, authority)
            else:
                annotation.unresolved_reason = problem
            self.result.append(annotation)
            self._remember(citation, authority, embedded)
        return self.result

    def _note_unknown(self, citation: UnknownCitation, embedded: bool) -> None:
        start, end = citation.span()
        if not embedded and start >= self.last_end:
            # a section mark next to "id." belongs to it: "Id. § 5"
            if self.result and self.result[-1].kind == "id" and start - self.last_end <= 2:
                return
            self.last = None
            self.last_problem = 'an unknown "§" reference stands before it'
            self.last_end = end

    def _remember(self, citation: CitationBase, authority: _Authority | None, embedded: bool) -> None:
        start, end = _get_cite_span(citation)
        if embedded:
            self.last_embedded = authority
            return
        between = self.text.text[self.last_end : start] if start - self.last_end < 400 else ""
        if self.last is not None and _HISTORY_RE.search(between):
            # "aff'd" and "cert. denied" belong to the case before them, and "id." still means that case
            self.last_end = end
            return
        together = (
            self.last is not None
            and authority is not None
            and authority is not self.last
            and isinstance(citation, FullCitation | ShortCaseCitation | SupraCitation)
            and self.result[-1].kind != "id"
            and _is_string_citation(between)
        )
        if together:
            self.last = None
            self.last_problem = "several authorities are cited together before it"
        elif authority is None:
            self.last = None
            self.last_problem = "the citation before it isn't linked"
        elif not (self.last is None and self.last_problem.startswith("several") and _is_string_citation(between)):
            self.last = authority
        self.last_end = end

    def _link(
        self, citation: CitationBase, annotation: CaseCitationAnnotation, embedded: bool
    ) -> tuple[_Authority | None, str]:
        if isinstance(citation, FullCitation):
            return self._link_full(citation, annotation), ""
        if isinstance(citation, IdCitation):
            return self._link_id(citation, annotation, embedded)
        if isinstance(citation, ShortCaseCitation):
            return self._link_short(citation, annotation)
        return self._link_name(citation, annotation)

    def _link_full(self, citation: FullCitation, annotation: CaseCitationAnnotation) -> _Authority:
        key = self._get_key(citation, annotation)
        authority = self.by_citation.get(key)
        if authority is None and self._is_parallel(citation):
            authority = self.authorities[self.result[-1].authority or 0]
        if authority is None:
            authority = _Authority(len(self.authorities), len(self.result), annotation.source_type or "case")
            # "Fed. Reg." and "Stat." are laws with pages
            authority.has_paragraphs = "page" in citation.groups if authority.source_type == "law" else False
            self.authorities.append(authority)
        if any(edition.reporter.cite_type == "neutral" for edition in citation.all_editions):
            authority.has_paragraphs = True
        if key not in self.by_citation:
            self.by_citation[key] = authority
            if authority.source_type == "case" and annotation.volume and annotation.reporter:
                volume_and_reporter = annotation.volume, annotation.reporter
                page = annotation.page or ""
                authority.first_pages[volume_and_reporter] = int(page) if page.isdecimal() else None
                if authority not in self.by_volume[volume_and_reporter]:
                    self.by_volume[volume_and_reporter].append(authority)
        for party in (annotation.plaintiff, annotation.defendant):
            words = _get_name_words(party)
            if words and words not in authority.names:
                authority.names.add(words)
                for word in words:
                    if authority not in self.by_name_word[word][-1:]:
                        self.by_name_word[word].append(authority)
        return authority

    def _get_key(self, citation: FullCitation, annotation: CaseCitationAnnotation) -> tuple:
        if annotation.source_type == "case":
            if annotation.page is None:
                return (len(self.result),)  # "585 U.S. ___" can be any case
            return annotation.volume, annotation.reporter, annotation.page
        groups = {name: value for name, value in citation.groups.items() if value and name != "reporter"}
        return annotation.reporter, *sorted(groups.items())

    def _is_parallel(self, citation: FullCitation) -> bool:
        """Tell if only pages stand between two citations: "410 U.S. 113, 120, 93 S. Ct. 705"."""
        if not isinstance(citation, FullCaseCitation) or not self.result or self.result[-1].authority is None:
            return False
        previous = self.found[self._previous_index(citation)]
        if not isinstance(previous, FullCaseCitation | ShortCaseCitation):
            return False
        between = self.text.text[_get_cite_span(previous)[1] : citation.span()[0]]
        return bool(between.strip()) and _BETWEEN_PARALLELS_RE.fullmatch(between) is not None

    def _previous_index(self, citation: CitationBase) -> int:
        return self._indexes[id(citation)] - 1

    @property
    def _indexes(self) -> dict[int, int]:
        if not hasattr(self, "_index_by_id"):
            self._index_by_id = {id(citation): index for index, citation in enumerate(self.found)}
        return self._index_by_id

    def _link_id(
        self, citation: IdCitation, annotation: CaseCitationAnnotation, embedded: bool
    ) -> tuple[_Authority | None, str]:
        start, end = _get_cite_span(citation)
        inside = embedded and self.last_embedded is not None
        authority = self.last_embedded if inside else self.last
        if authority is None:
            return None, self.last_problem
        if not inside and _OTHER_SOURCE_RE.search(self.text.text, max(self.last_end, start - 2000), start):
            return None, "a source which isn't a case stands before it"
        if not inside and _QUOTATION_ENDS_RE.match(self.text.text, self.last_end, start):
            return None, "the citation before it stands in a quotation"
        if _RECORD_AFTER_ID_RE.match(self.text.text, end):
            return None, "it refers to the record"
        # eyecite leaves "§ 5" out of the pin cite
        mark = _SECTION_AFTER_ID_RE.match(self.text.text, end)
        if not authority.has_page((annotation.pin_cite or "") + (mark.group(1) if mark else "")):
            return None, "the page isn't in the case before it"
        return authority, ""

    def _link_short(
        self, citation: ShortCaseCitation, annotation: CaseCitationAnnotation
    ) -> tuple[_Authority | None, str]:
        volume_and_reporter = annotation.volume or "", annotation.reporter or ""
        candidates = self.by_volume.get(volume_and_reporter, [])
        if not candidates:
            return None, "no earlier case of this volume"
        in_range = [a for a in candidates if a.has_page(annotation.pin_cite or annotation.page, volume_and_reporter)]
        if len(in_range) > 1:
            words = _get_name_words(citation.metadata.antecedent_guess)
            in_range = [a for a in in_range if _matches_name(a, words)] if words else in_range
        if len(in_range) == 1:
            return in_range[0], ""
        return None, "several cases fit" if in_range else "the page isn't in an earlier case of this volume"

    def _link_name(self, citation: CitationBase, annotation: CaseCitationAnnotation) -> tuple[_Authority | None, str]:
        words = _get_name_words(annotation.case_name)
        if not words:
            return None, "it names no case"
        rarest = min((self.by_name_word.get(word, []) for word in words), key=len)
        fitting = [a for a in rarest if _matches_name(a, words)]
        unique = {a.number: a for a in fitting}
        if len(unique) != 1:
            return None, "several cases fit" if unique else "no earlier case of this name"
        authority = fitting[0]
        if not authority.has_page(annotation.pin_cite):
            return None, "the page isn't in the case of this name"
        return authority, ""

    def _describe(self, annotation: CaseCitationAnnotation, authority: _Authority) -> None:
        antecedent = self.result[authority.antecedent]
        annotation.case_name = antecedent.case_name or annotation.case_name
        annotation.name = annotation.case_name or ""
        annotation.plaintiff = antecedent.plaintiff
        annotation.defendant = antecedent.defendant
        annotation.court = antecedent.court
        annotation.court_id = antecedent.court_id
        annotation.year = antecedent.year
        annotation.citation = antecedent.citation

    def _annotate(self, citation: CitationBase) -> CaseCitationAnnotation:
        start, end = _get_cite_span(citation)
        coords = self.text.to_source(start, end)
        full_start, full_end = citation.full_span()
        metadata = citation.metadata
        if isinstance(citation, FullCaseCitation):
            full_end = self._read_date(citation)
        pin_cite = re.sub(r"^at ", "", metadata.pin_cite) if metadata.pin_cite else None
        annotation = CaseCitationAnnotation(
            coords=coords,
            full_coords=self.text.to_source(min(full_start, start), max(full_end, end)),
            text=self.text.source[slice(*coords)],
            pin_cite=pin_cite,
            parenthetical=metadata.parenthetical,
        )
        if isinstance(citation, IdCitation | SupraCitation | ReferenceCitation):
            annotation.source_type = None
            annotation.kind = _KINDS[type(citation)]
            if isinstance(citation, ReferenceCitation):
                annotation.case_name = metadata.plaintiff or metadata.defendant
            elif isinstance(citation, SupraCitation):
                name = _NAME_BEFORE_SUPRA_RE.search(self.text.text[max(0, start - 100) : start])
                annotation.case_name = (_strip_signals(name.group(1)) or None) if name else None
                if name:
                    annotation.full_coords = self.text.to_source(start - len(name.group()), max(full_end, end))
            return annotation

        annotation.kind = "short" if isinstance(citation, ShortCaseCitation) else "full"
        edition = citation.edition_guess or next(iter(citation.all_editions), None)
        annotation.volume = citation.groups.get("volume")
        annotation.reporter = edition.short_name if edition else citation.groups.get("reporter")
        annotation.reporter_full_name = edition.reporter.name if edition else None
        annotation.page = citation.groups.get("page")
        annotation.citation = citation.corrected_citation()
        annotation.year = citation.year
        if isinstance(citation, FullLawCitation):
            annotation.source_type = "law"
        elif not isinstance(citation, FullCaseCitation | ShortCaseCitation):
            annotation.source_type = "journal"
        if isinstance(citation, FullCaseCitation):
            annotation.court = citation.court_text
            annotation.court_id = metadata.court
            self._set_case_name(annotation, citation)
        elif isinstance(citation, ShortCaseCitation):
            annotation.court_id = metadata.court
            annotation.case_name = metadata.antecedent_guess or None
        return annotation

    def _read_date(self, citation: FullCaseCitation) -> int:
        """
        Read the court, date and parenthetical that follow a citation, and return where they end.

        Only pages and parallel citations can come between. eyecite looks further, and gives "528 U.S. 119 (2000), the
        dress, Doe v. Roe, 359 F.3d 71 (1st Cir. 2004)" the year 2004.
        """
        text = self.text.text
        metadata = citation.metadata
        start = end = _get_cite_span(citation)[1]
        index = self._indexes[id(citation)] + 1
        for other in self.found[index : index + MAX_PARALLELS]:
            other_start, other_end = _get_cite_span(other)
            if other_start < start:
                continue
            if not isinstance(other, FullCaseCitation) or not _BETWEEN_CITE_AND_DATE_RE.fullmatch(
                text, start, other_start
            ):
                break
            start = other_end
        between = _BETWEEN_CITE_AND_DATE_RE.match(text, start)
        date = _DATE_RE.match(text, between.end() if between else start)
        court_text = parenthetical = None
        if date is not None:
            citation.year = int(date["year"])
            court_text = date["court"].strip(" ,") or None
            end = date.end()
            parenthetical = _read_parenthetical(text, end)
            if parenthetical is not None:
                end += text[end : end + 2].index("(") + len(parenthetical) + 2
        elif not re.search(rf"\({citation.year}\)", text[citation.full_span()[0] : citation.span()[0]]):
            citation.year = None
        citation.court_text = court_text
        metadata.parenthetical = parenthetical or None
        metadata.court = _get_court_id(court_text, citation.year) if court_text else None
        if metadata.court is None and any(edition.reporter.is_scotus for edition in citation.all_editions):
            metadata.court = "scotus"
        return end

    def _set_case_name(self, annotation: CaseCitationAnnotation, citation: FullCaseCitation) -> None:
        metadata = citation.metadata
        if self._is_parallel(citation) and self.result[-1].case_name:
            previous = self.result[-1]
            annotation.case_name = previous.case_name
            annotation.plaintiff, annotation.defendant = previous.plaintiff, previous.defendant
            return
        if not metadata.defendant:
            annotation.case_name = metadata.antecedent_guess
            return
        # eyecite drops small words from names, so the name is read from the text
        name_start = citation.full_span()[0]
        before = self.text.text[max(0, name_start - 60) : name_start]
        cut_off = _NAME_CUT_OFF_RE.match(self.text.text, name_start) or _NAME_GOES_BACK_RE.search(before)
        cut = _NAME_START_CUT_RE.search(before) if cut_off else None
        cut = cut or _NAME_PREFIX_RE.search(before)
        if cut is not None:
            name_start -= len(before) - cut.start()
            annotation.full_coords = (
                self.text.to_source(name_start, citation.full_span()[1])[0],
                annotation.full_coords[1],
            )
        paragraph_start = self.text.text.rfind("\n", name_start, citation.span()[0]) + 1
        if paragraph_start:
            name_start = paragraph_start
            annotation.full_coords = self.text.to_source(name_start, name_start + 1)[0], annotation.full_coords[1]
        written = self.text.text[name_start : citation.span()[0]]
        if not metadata.plaintiff and written.endswith(". ") and not written.startswith(("In re", "Ex parte")):
            # the end of a sentence, not a name
            return
        written = _strip_signals(_NAME_END_RE.sub("", written).strip(" ,(["))
        written = re.sub(r"^(?:of|the|an?|and|in(?! re\b)) ", "", written)
        parties = _VERSUS_RE.split(written, maxsplit=1)
        if len(parties) == 2:
            annotation.plaintiff, annotation.defendant = (party.strip(" ,(") or None for party in parties)
        elif metadata.plaintiff and not paragraph_start:
            annotation.plaintiff, annotation.defendant = metadata.plaintiff, metadata.defendant
            written = f"{metadata.plaintiff} v. {metadata.defendant}"
        else:
            annotation.defendant = written or None
        annotation.case_name = written or None


# What can stand between a name and its citation: a docket number, a year
_NAME_END_RE = re.compile(
    r",?\s*(?:\(\d{4}\)|,\s*\d{4}|,\s*\d{1,2}(?:st|nd|rd|th|d)?\.? Cir\.(?:,? \d{4})?|\b(?:No|Nos|Docket)\.? [\w.,: -]{0,60}"
    r"|,?\s*supra)\s*,?\s*$"
)

# eyecite ends a name at "In re" and at an abbreviation: "[Dept.] of Revenue"
_NAME_PREFIX_RE = re.compile(r"\b(?:In re|Ex parte|(?:In the )?Matter of)\s+(?:the\s+)?$", re.IGNORECASE)
_NAME_CUT_OFF_RE = re.compile(r"[a-z]|(?:LLC|LLP|LP|L\.L\.C|L\.P|Inc|Corp|Co|Ltd|N\.A)\b")
_NAME_GOES_BACK_RE = re.compile(r"(?:&|\bof)\s+$")
_NAME_START_CUT_RE = re.compile(r"(?:[A-Z][\w.'’&-]*,?\s+(?:(?:of|the|&)\s+)*){1,5}$")
# The record, briefs and treatises
_OTHER_SOURCE_RE = re.compile(
    r"\b(?:ECF|Dkt|Doc|Docs|Docket|Tr|Compl|Countercl|Pls?|Defs?|Br|Decl|Aff|Dep|Exh?s?|J\.A|App|Mem|Mot|Opp|Resp|"
    r"Restatement|Am\. Jur|C\.J\.S|Wigmore|Prosser)\b\.?['’]?s?\s+(?:[A-Z(]|No\.|at\b|\d|¶)|¶"
)
_RECORD_AFTER_ID_RE = re.compile(r",?\s*(?:at\s+)?(?:Count|Exh?s?\.|Tr\.|Dkt|Doc\.|ECF)\s")
# The first quotation mark after a citation closes a quotation, so the citation is part of what is quoted
_QUOTATION_ENDS_RE = re.compile(r"[^“”\n]{0,1000}”")
_HISTORY_RE = re.compile(
    r"\b(?:cert(?:iorari|\.)? (?:denied|granted|dismissed)|aff(?:['’]d|irmed|irming|['’]g)|rev(?:['’]d|ersed|ersing|['’]g)"
    r"|vacated|vacating|(?:reh(?:['’]g|earing)|appeal|review|writ) (?:en banc )?(?:denied|dismissed|refused|granted)|enforced)"
    r"(?: (?:and|in part|per curiam|mem\.|on (?:other|different) grounds))*(?:,? sub nom\.[^;\n]{1,120})?[, ]*$",
    re.IGNORECASE,
)
_SECTION_AFTER_ID_RE = re.compile(r",?\s*(?:at\s+)?([§¶]+)")
_DATE_RE = re.compile(
    r"[(\[](?!(?:quoting|citing|see)\b)(?P<court>[^()\[\]\n]{0,100}?),? ?(?<![\d/-])"
    r"(?:\b(?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)[a-z]{0,6}\.? ?(?:\d{1,2})?,? ?)?"
    r"(?P<year>1[6-9]\d\d|20\d\d)(?:-\d\d)?[)\]]",
    re.IGNORECASE,
)
_BETWEEN_CITE_AND_DATE_RE = re.compile(r"(?:[\s\d,*&¶§_-]|\b(?:at|nn?|pp?|note|footnote|fn)\b\.?|\.\s?$)*")


def _get_court_id(court_text: str, year: int | None) -> str | None:
    """Get the id of the court, or None if the text fits several courts."""
    court = resolve_court(court_text, year).court
    return court.court_id if court is not None else None


def _read_parenthetical(text: str, start: int) -> str | None:
    """Get what stands between balanced brackets at a position."""
    if text[start : start + 1] != "(" and text[start : start + 2] != " (":
        return None
    depth = 0
    first = text.index("(", start)
    for bracket in _BRACKET_RE.finditer(text, first, first + MAX_PARENTHETICAL):
        if bracket.group() == "\n":
            return None
        depth += 1 if bracket.group() == "(" else -1
        if depth == 0:
            return text[first + 1 : bracket.start()]
    return None


def _strip_signals(name: str) -> str:
    name += " "
    while (match := _SIGNAL_RE.match(name)) is not None and match.end():
        name = name[match.end() :]
    return name.strip()


def _is_string_citation(between: str) -> bool:
    """Tell if two citations stand in one list, which semicolons separate."""
    return ";" in between and "\n" not in between and re.search(r"[a-z]{3}\. [A-Z]", between) is None


def _get_name_words(name: str | None) -> frozenset[str]:
    """Get the words which tell a party from others."""
    if not name:
        return frozenset()
    return frozenset(word.lower() for word in _NAME_WORD_RE.findall(name)) - _NOT_NAMES


def _matches_name(authority: _Authority, words: frozenset[str]) -> bool:
    return any(words <= name for name in authority.names) or words <= frozenset().union(*authority.names)


if EYECITE_INSTALLED:
    _KINDS = {IdCitation: "id", SupraCitation: "supra", ReferenceCitation: "reference"}
