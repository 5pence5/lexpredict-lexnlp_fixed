"""The clause structure of a contract.

:func:`get_outline` finds the numbered clauses, headings and attached schedules of an English
contract, how they nest, and where the title, table of contents and signature blocks are.

It reads the numbering as a sequence: "(i)" after "(h)" is a letter and before "(ii)" a Roman
numeral, and "Section 5.1" in running text is not a heading because it doesn't come next. This
also works where a file has lost its line breaks and many clauses share one line.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2026, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"

import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace

__all__ = ["Clause", "Outline", "Region", "get_clauses", "get_outline"]

Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Clause:
    """One numbered clause, list item, heading or attachment."""

    #: Position of the number, or of the heading when there is no number.
    start: int
    #: End of the clause, everything nested in it included.
    end: int
    #: End of the number and heading.
    heading_end: int
    #: "4.2", "IV", "(a)" or "Exhibit A", without words such as "Section". None without a number.
    marker: str | None
    heading: str | None
    #: Markers from the outermost clause to this one; the heading stands in for a missing number.
    path: tuple[str, ...]
    #: Whether it starts in the middle of a line, as "(a)" in "shall (a) pay and (b) deliver".
    inline: bool = False

    @property
    def level(self) -> int:
        return len(self.path)


@dataclass(frozen=True, slots=True)
class Region:
    start: int
    end: int
    marker: str | None = None


@dataclass(frozen=True, slots=True)
class Outline:
    title: Region | None = None
    clauses: tuple[Clause, ...] = ()
    contents: tuple[Region, ...] = ()
    signatures: tuple[Region, ...] = ()
    attachments: tuple[Region, ...] = ()


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    end: int
    text: str
    #: Whether a blank line, or an edge of the text, comes before and after.
    after_blank: bool
    before_blank: bool


@dataclass(frozen=True, slots=True)
class _Marker:
    start: int
    end: int
    label: str
    #: Possible readings: (style, value). "(i)" is a letter 9 or a Roman 1.
    readings: tuple[tuple[str, float], ...]
    #: Numbers before the last one: ("4",) for "4.2"
    parents: tuple[float, ...]
    inline: bool
    #: How sure the position alone makes us, from 0 (in running text) to 1 (on its own line)
    weight: float


@dataclass(frozen=True, slots=True)
class _Event:
    start: int
    end: int
    #: "marker", "heading", "attachment" or "operative" (the end of the recitals)
    kind: str
    label: str
    marker: _Marker | None = None
    #: An attachment named on the same line as the one which holds it
    nested: bool = False


@dataclass(frozen=True, slots=True)
class _Open:
    """A clause which can still get siblings or children."""

    style: str
    value: float
    label: str
    parents: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class _State:
    score: float
    stack: tuple[_Open, ...]
    #: What was accepted, as a linked list: (event, path, previous)
    trail: tuple | None = field(default=None, compare=False)


# Characters ---------------------------------------------------------------------------------

_SPACE = "[ \\t\\u00a0]"
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_ROMAN_RE = re.compile(r"(?:x[cl]|l?x{0,3})(?:i[xv]|v?i{0,3})", re.IGNORECASE)

_ATTACHMENT_WORDS = "schedule|exhibit|annex|annexure|appendix|attachment"
_ATTACHMENT = re.compile(
    rf"(?P<word>{_ATTACHMENT_WORDS}){_SPACE}+[\"“'(]?(?P<number>[A-Z]{{1,2}}(?:-?\d{{1,3}})?|\d{{1,3}}(?:[.-]\d{{1,2}})?[A-Za-z]?|[IVX]+)[\"”')]?(?![\w'’])",
    re.IGNORECASE,
)

_MARKER = re.compile(
    rf"""(?:(?P<word>article|section|sec\.|clause|part|chapter){_SPACE}+)?
    (?:
        (?P<decimal>\d{{1,3}}(?-i:[A-Z])?(?:(?:\.\d{{1,3}}(?-i:[A-Z])?)+|\.(?-i:[A-Z])(?=[.\s])))(?P<sub>(?:\([A-Za-z0-9]{{1,4}}\))*)\.?(?![\w%,/-]|\.\d)
      | (?P<paren>\((?:\d{{1,2}}|[A-Za-z]{{1,2}}|[ivxlc]{{1,6}}|[IVXLC]{{1,6}})\))(?![\w(-])
      | (?P<half>(?:\d{{1,2}}|[A-Za-z]|[ivx]{{1,5}})\))(?!\w)
      | (?P<dotted>(?:\d{{1,3}}(?-i:[A-Z])?|[A-Za-z]|[ivx]{{1,6}}|[IVXLC]{{1,7}})\.)(?![\w.])
      | (?P<bare>(?:\d{{1,2}}|[IVXLC]{{1,7}}))(?=[ \t\u00a0:–—-]|$)
    )""",
    re.IGNORECASE | re.VERBOSE | re.MULTILINE,
)
# "1.PROMOTION OFFER": the space after the number is lost
_TIGHT_MARKER = re.compile(r"(?P<number>\d{1,2}(?:\.\d{1,3})*)\.?(?=[A-Z][A-Za-z]+)")
_LEADING_PAGE_NUMBER = re.compile(
    r"\d{1,3}[ \t\u00a0]+(?=(?:article|section)[ \t\u00a0]+[\dIVX]|\d{1,2}\.\d|\([A-Za-z]{1,4}\)|(?:schedule|exhibit|annex|appendix)\b)",
    re.IGNORECASE,
)
# The same number words as in "ARTICLE ONE"
_NUMBER_WORDS: list[str] = [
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
_WORD_MARKER = re.compile(
    rf"(?P<word>article|section|part|chapter){_SPACE}+(?P<number>{'|'.join(sorted(_NUMBER_WORDS, reverse=True))})\b[.:]?",
    re.IGNORECASE,
)

# A number after one of these refers to a clause and doesn't start one
_REFERENCE = re.compile(
    r"(?:\b(?:articles?|sections?|sec\.|clauses?|sub-?clauses?|paragraphs?|sub-?paragraphs?|sub-?sections?|items?|rules?|"
    r"parts?|exhibits?|schedules?|annex|appendix|chapters?|nos?\.|number|§+|page|under|see|in|of|with|to|through|and|or)"
    r"|\d\)?|\([A-Za-z0-9]{1,4}\)(?:,|\s+(?:and|or|through|to))?)\s*$",
    re.IGNORECASE,
)
_ITEM_REFERENCE = re.compile(
    r"(?:\b(?:articles?|sections?|sec\.|clauses?|sub-?clauses?|paragraphs?|sub-?paragraphs?|sub-?sections?|items?|rules?|"
    r"parts?|exhibits?|schedules?|chapters?|§+)\s*[\w.]*(?:\([A-Za-z0-9]{1,4}\))*"
    r"|[\w)]\([A-Za-z0-9]{1,4}\)(?:,?\s+(?:and|or|through|to))?|\d)\s*$",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.;:!?][\"”’)\]]*\s+$|\s{3,}$|[;,]\s*(?:and|or|and/or)\s+$")

# Recitals end here, and the numbers start again
_OPERATIVE = re.compile(
    r"\bnow,?\s+therefore\b|\b(?:agree|covenant)s?\s+(?:with each other\s+)?as\s+follows|\bagreement\s+witnesses\b",
    re.IGNORECASE,
)

# Headings -----------------------------------------------------------------------------------

_VERBS = frozenset(
    [
        "shall",
        "will",
        "must",
        "may",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "has",
        "have",
        "had",
        "means",
        "agrees",
        "agree",
        "acknowledges",
        "represents",
        "warrants",
        "hereby",
        "can",
        "cannot",
        "does",
        "do",
        "did",
        "should",
        "would",
        "could",
        "includes",
        "include",
        "it",
        "they",
        "he",
        "she",
        "we",
        "you",
        "if",
    ]
)
_SMALL_WORDS = frozenset(
    [
        "is",
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "by",
        "with",
        "from",
        "as",
        "at",
        "under",
        "upon",
        "per",
        "not",
        "no",
        "between",
        "into",
        "its",
        "other",
        "than",
        "via",
        "vs",
    ]
)
_RECITALS = re.compile(
    r"(?:recitals?|background|whereas|preamble|w\s*i\s*t\s*n\s*e\s*s\s*s\s*e\s*t\s*h)(?!\w)", re.IGNORECASE
)
_INLINE_RECITALS = re.compile(
    r"\b(?:RECITALS?|BACKGROUND|W\s?I\s?T\s?N\s?E\s?S\s?S\s?E\s?T\s?H)(?=:?\s+(?:[A1]\.|\([A1]\)|WHEREAS)\s)"
)
_NOT_HEADING = re.compile(
    r"(?:and|between|by|by and between|among|by and among|or|to|page|continued|confidential|execution (?:copy|version)|"
    r"draft|exhibit|end|confidential.*|\[.*|the (?:rest|remainder) of.*|redacted|now,? therefore.*|in witness.*|whereas.*|.*\b(?:inc|llc|ltd|limited|corp|corporation|company|"
    r"l\.?l\.?c|l\.?p|plc|gmbh|n\.a|s\.a|co)\b\.?.*|.*https?:.*|.*signature.*|.*:.+)[.:,]?",
    re.IGNORECASE,
)
# "Upon termination of the Agreement, ..." starts a sentence
_LEAD_IN = re.compile(
    r"(?:upon|in|if|notwithstanding|subject to|for|during|when|where|any and all|except|unless|to the extent|prior to|"
    r"without|at|on|as|all|each|provided)\b(?-i:.*?[ \t][a-z]{4,})",
    re.IGNORECASE,
)
_RUN_IN = re.compile(r"(?P<title>[^\n.:]{2,110}?)\s*(?:[.:](?=\s|$)|(?:\s[–—-]|[–—])(?=\s))")
_CAPITALS = re.compile(r"[A-Z][A-Z&’'/,\-]*(?:[ \t\u00a0]+(?:[A-Z&][A-Z&’'/,\-]*|&))*(?=[ \t\u00a0]+[A-Z\"“(]|\s*$)")

# Regions ------------------------------------------------------------------------------------

_WITNESS = re.compile(
    r"\bIN\s+WITNESS\s+(?:WHERE|THERE|HERE)?OF\b|\bIN\s+WITNESS\s+WHERE\s+OF\b"
    r"|^(?:acknowledged,?\s+)?(?:agreed|accepted)\s+(?:to\s+)?(?:and|&)\s+(?:agreed|accepted)(?:\s+to)?\b"
    r"|^(?:wherefore,?\s+)?the\s+(?:undersigned|parties)(?:\s+hereto)?\s+(?:have|has)\s+(?:duly\s+)?(?:executed|signed|caused)\b",
    re.IGNORECASE,
)
_SIGNATURE_LINE = re.compile(
    r"(?:(?:By|Name|Title|Its|Signature|Signed|Print(?:ed)? Name|Authori[sz]ed Signat\w+|Date|Dated|Witness)\s*:)|/s/|_{5,}|-{12,}",
    re.IGNORECASE,
)
_SIGNATURE_STRONG = re.compile(r"\bBy(?:\s*:|\s+[-_]{5,})|/s/|\bSignature\s*:|\bSigned\b(?!\s+by\b)", re.IGNORECASE)
_CONTENTS_HEADING = re.compile(
    r"(?:table\s+of\s+contents|contents|index)\b(?:[\s.:]*(?:page|section)s?(?:\s+no\.?)?(?=\s|$))*[\s.:]*",
    re.IGNORECASE,
)
_CONTENTS_ENTRY = re.compile(r".*\S(?:[ \t\u00a0.]*[. \t\u00a0]{2,}|\s)(?:[A-Z]-?)?\d{1,3}\s*|.*\.{4,}.*")
_PAGE_NUMBER = re.compile(
    r"(?:page\s*)?[-–—\s]*(?:\d{1,3}|[ivx]{1,5}|[A-Z]-\d{1,3})[-–—\s]*(?:of\s+\d+)?|source:.*", re.IGNORECASE
)


def _roman(text: str) -> int | None:
    if not text or not _ROMAN_RE.fullmatch(text):
        return None
    values = [_ROMAN[c] for c in text.lower()]
    return sum(-v if v < max(values[i:]) else v for i, v in enumerate(values))


def _number(text: str) -> float:
    """The place of "3", "3A" or "C" among its siblings. "3A" comes between "3" and "4"."""
    digits = text.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    letter = ord(text[-1]) - 64 if text != digits else 0
    return int(digits) + letter / 100 if digits else letter


def _readings(text: str, wrap: str) -> tuple[tuple[str, float], ...]:
    if text[0].isdigit():
        return ((f"{wrap}1", _number(text)),)
    case = "A" if text.isupper() else "a"
    found = []
    roman = _roman(text)
    if roman:
        found.append((f"{wrap}{'I' if case == 'A' else 'i'}", roman))
    if len(text) == 1 or (len(text) == 2 and text[0].lower() == text[1].lower()):
        found.append((f"{wrap}{case}", ord(text[0].lower()) - 96 + 26 * (len(text) - 1)))
    return tuple(found)


def _lines(text: str) -> list[_Line]:
    raw = []
    start = 0
    for piece in text.splitlines(keepends=True):
        raw.append((start, start + len(piece.rstrip()), piece.strip()))
        start += len(piece)
    result = []
    for i, (begin, end, content) in enumerate(raw):
        if not content:
            continue
        lead = len(text[begin:end]) - len(text[begin:end].lstrip())
        result.append(
            _Line(
                begin + lead,
                end,
                content,
                i == 0 or not raw[i - 1][2],
                i + 1 == len(raw) or not raw[i + 1][2],
            )
        )
    return result


def _region_at(position: int, regions: Sequence[Region]) -> Region | None:
    """The region which holds a position. Regions come in the order of the text."""
    index = bisect_right(regions, position, key=lambda region: region.start) - 1
    return regions[index] if index >= 0 and position < regions[index].end else None


def _inside(position: int, regions: Sequence[Region]) -> bool:
    return _region_at(position, regions) is not None


# Headings -----------------------------------------------------------------------------------


def _looks_like_title(text: str, *, sentence_case: bool = False) -> bool:
    """Whether the words read as a heading and not as the start of a sentence."""
    words = re.findall(r"[^\W\d_][\w'’-]*", text)
    if not words or len(words) > 16 or not any(len(w) > 1 for w in words):
        return False
    if text.upper() == text:
        return True
    if not text.lstrip("\"“'(")[:1].isupper() and not text[:1].isdigit():
        return False
    lower = {w.lower() for w in words}
    main = [w for w in words if w.lower() not in _SMALL_WORDS]
    capitals = sum(w[0].isupper() for w in main)
    if main and capitals == len(main):
        return not lower & {"shall", "means", "hereby"}
    if lower & _VERBS:
        return False
    return bool(main) and (capitals >= 0.6 * len(main) or (sentence_case and len(words) <= 7))


def _heading_after(text: str, start: int, limit: int) -> Span | None:
    """The heading which follows a number, or None where the clause goes straight into its text."""
    while start < limit and text[start] in " \t\u00a0.:–—-":
        start += 1
    line_end = text.find("\n", start, limit)
    # A heading may stand on the line below its number
    if line_end == start or (line_end > 0 and not text[start:line_end].strip()):
        while start < limit and text[start].isspace():
            start += 1
        line_end = text.find("\n", start, limit)
    line_end = limit if line_end < 0 else line_end
    rest = text[start:line_end].rstrip()
    if not rest:
        return None
    cut = line_end == limit and limit < len(text)
    match = _RUN_IN.match(rest)
    if match and not _LEAD_IN.match(match["title"]):
        title = match["title"].rstrip()
        # "Obligations of Acme Inc. The Buyer": the full stop belongs to the name
        if _looks_like_title(title, sentence_case=True):
            return start, start + len(title)
    capitals = _CAPITALS.match(rest)
    words = capitals[0].split() if capitals else []
    # "THE Buyer" or "A Party" is no heading
    if (
        capitals
        and re.search(r"[a-z]", rest)
        and sum(len(word) for word in words) > 4
        and len(words) <= 12
        and rest[capitals.end() - 1] != ","
        and words[-1].lower() not in _SMALL_WORDS
    ):
        return start, start + len(capitals[0].rstrip(" -"))
    whole = rest.rstrip(" .:;,")
    if (
        len(whole) <= 160
        and not re.search(r"[,;](?:\s*(?:and|or))?$", rest)
        and not _LEAD_IN.match(whole)
        and _looks_like_title(whole, sentence_case=not cut and rest[-1] not in ".")
    ):
        return start, start + len(whole)
    return None


# Regions ------------------------------------------------------------------------------------


def _is_contents_row(line: str) -> bool:
    if _CONTENTS_ENTRY.fullmatch(line) and len(line) < 200:
        return True
    if _MARKER.match(line) or _TIGHT_MARKER.match(line) or _ATTACHMENT.match(line):
        # An entry, unless the clause goes on into its text
        if len(line) < 110:
            return not re.search(r"[a-z]{3,}[.;:,]\s*$", line)
    # Several entries on one line: "1.1 Definitions 2 1.2 Interpretation 8"
    return len(re.findall(r"[A-Za-z)]\W{0,3}[\s.]+\d{1,3}(?=\s|$)", line)) * 130 >= len(line)


def _entry_key(line: str) -> str:
    """The number and the first letters of an entry, which its clause repeats."""
    marker = _MARKER.match(line) or _ATTACHMENT.match(line)
    end = marker.end() if marker else 0
    return line[:end].strip(" .").casefold() + ":" + re.sub(r"\W+", "", line[end:])[:4].casefold()


def _attachment_name(match: re.Match[str]) -> str:
    return f"{match['word'].title()} {match['number'].upper()}"


def _find_contents(lines: list[_Line]) -> list[Region]:
    regions = []
    i = 0
    while i < len(lines):
        heading = _CONTENTS_HEADING.match(lines[i].text)
        if not heading or (heading.end() < len(lines[i].text) and "table" not in heading[0].lower()):
            i += 1
            continue
        after = lines[i].text[heading.end() :]
        if after and not _is_contents_row(after):
            i += 1
            continue
        last = i
        rows = int(bool(after))
        misses = 0
        first: str | None = after[:60] or None
        for j in range(i + 1, len(lines)):
            line = lines[j].text
            marker = _MARKER.match(line) or _ATTACHMENT.match(line)
            # The first entry again: the contract itself begins
            if first and rows > 2 and marker and _entry_key(line) == _entry_key(first):
                break
            if _PAGE_NUMBER.fullmatch(line):
                continue
            if _is_contents_row(line):
                last, misses, rows = j, 0, rows + 1
                if first is None and marker:
                    first = line
            elif len(line) < 90:
                misses += 1
                if misses > 6:
                    break
            else:
                break
        if rows > 2:
            # Page numbers may stand below their entries, but one alone belongs to the page
            end = last
            while (
                end + 2 < len(lines)
                and _PAGE_NUMBER.fullmatch(lines[end + 1].text)
                and _PAGE_NUMBER.fullmatch(lines[end + 2].text)
            ):
                end += 2
            regions.append(Region(lines[i].start, lines[end].end))
            i = end
        i += 1
    return regions


_THIS_IS = re.compile(rf"this\s+is\s+(?:{_ATTACHMENT_WORDS})\b", re.IGNORECASE)


def _attachment_at(line: _Line, signed: bool = False) -> re.Match[str] | None:
    """The heading of an attached schedule: "EXHIBIT A", "Schedule 1 - Fees"."""
    match = _ATTACHMENT.search(line.text) if _THIS_IS.match(line.text) else _ATTACHMENT.match(line.text)
    page = _LEADING_PAGE_NUMBER.match(line.text)
    if page:
        match = _ATTACHMENT.match(line.text, page.end())
    if match is None:
        return None
    if _THIS_IS.match(line.text):
        return match
    follows = line.text[match.end() :].lstrip(" \t\u00a0.:–—-")
    # After the signatures the whole attachment may run on in one line
    if signed and line.after_blank and len(follows.split()) > 2 and all(w[0].isupper() for w in follows.split()[:2]):
        return match
    if len(line.text) > 200:
        return None
    rest = line.text[match.end() :].strip(" \t\u00a0.:–—-")
    if rest and not _looks_like_title(rest[:120].split("  ")[0]):
        return None
    if rest.lower().startswith(("to ", "of ", "attached")) and not line.text.isupper():
        return None
    return match


def _find_signatures(text: str, lines: list[_Line], skip: list[Region]) -> list[Region]:
    regions: list[Region] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _inside(line.start, skip):
            i += 1
            continue
        start: int | None = None
        witness = _WITNESS.search(line.text)
        if witness:
            start = line.start + witness.start()
        elif _SIGNATURE_STRONG.match(line.text) or (
            len(line.text) < 250 and re.search(r"\bBy\s*:.*(?:/s/|_{4,})|/s/", line.text)
        ):
            start = line.start
            # The names of the parties stand above their signatures
            back = i - 1
            while (
                back >= 0
                and i - back <= 3
                and len(lines[back].text) < 90
                and not lines[back].text.endswith((".", ";"))
                and not _MARKER.match(lines[back].text)
                and not (regions and lines[back].start < regions[-1].end)
            ):
                start = lines[back].start
                back -= 1
        if start is None:
            i += 1
            continue
        last = i
        found = bool(witness)
        misses = 0
        for j in range(i, len(lines)):
            current = lines[j].text
            if j > i and (_attachment_at(lines[j]) or len(current) > 500):
                break
            clause = _MARKER.match(current) or _TIGHT_MARKER.match(current)
            if j > i and clause and clause[0].strip(" .").isdigit() is False and not _SIGNATURE_LINE.search(current):
                break
            if _SIGNATURE_LINE.search(current):
                last, misses, found = j, 0, True
            else:
                misses += 1
                if misses > 8:
                    break
        if found:
            regions.append(Region(start, lines[last].end))
        i = last + 1
    return regions


_DOCUMENT_KINDS = (
    r"(?:agreement|contract|lease|licen[sc]e|amendment|plan|deed|note|warrant|addendum|terms|policy|by-?laws|indenture|"
    r"guarant(?:y|ee)|charter|certificate|memorandum|statement|assignment|debenture|mortgage|undertaking|conditions|"
    r"waiver|supplement|articles)"
)
_DOCUMENT_KIND = re.compile(rf"\b{_DOCUMENT_KINDS}\b", re.IGNORECASE)
# "... Execution Copy MARKETING AGREEMENT This Marketing Agreement (this "Agreement") is made"
_RUN_ON_TITLE = re.compile(
    rf"(?<![\w.])(?=[A-Z])(?P<title>(?:(?!(?i:this)\b)(?:[A-Z][\w&’'/,\-]*|of|to|and|for|the|&|No\.|#\s?\d+|\d{{1,2}})[ \t\u00a0]+){{0,14}}(?i:{_DOCUMENT_KINDS}))"
    r"(?=[ \t\u00a0]*(?:$|\(|(?i:this|between|by\s+and|among|dated|whereas|recitals|made|in\s+connection)\b))"
)
_BEFORE_TITLE = re.compile(
    r"(?:.*\b(?:execution\s+(?:copy|version)|(?i:exhibit|contract\s+no)\.?:?\s*[\w.\-]+|confidential|draft|final|commission|\d{4}|inc|llc|ltd|limited|corporation|"
    r"company)\b[.,]*\s+(?:up\s+to\s+)?)?",
    re.IGNORECASE,
)


def _run_on_title(text: str, line: _Line) -> Region | None:
    content = line.text[:3000]
    for match in _RUN_ON_TITLE.finditer(content):
        title = match["title"]
        start = match.start()
        echo = re.match(
            rf"\s*this\s+(?P<name>[\w&’'/,\- \u00a0]{{3,100}}?\b{_DOCUMENT_KINDS})\b",
            content[match.end() :],
            re.IGNORECASE,
        )
        name = " ".join(echo["name"].lower().split()) if echo else ""
        if " " in name and title.lower().endswith(name):
            start = match.end() - len(name)
        else:
            lead = _BEFORE_TITLE.match(title)
            start += lead.end() if lead and lead.end() < len(title) else 0
        title = content[start : match.end()]
        if title.lower().startswith("this ") or len(title.split()) < 2 or not title[0].isupper():
            continue
        if len(title.split()) == 2 and title.split()[0].lower() in {"the", "an", "of", "such", "to", "and"}:
            continue
        return Region(line.start + start, line.start + match.end())
    return None


def _find_title(text: str, lines: list[_Line], before: int) -> Region | None:
    """The name of the document: the first heading near the top which names a kind of document."""
    for i, line in enumerate(lines[:40]):
        if line.start >= before:
            break
        words = line.text
        if not _DOCUMENT_KIND.search(words):
            continue
        plain = words.rstrip(" .:-_=")
        if (
            len(words) > 200
            or words.endswith((";", ","))
            or re.search(r"\b(?:shall|hereby|is made|dated as of|entered into|this)\b", words, re.IGNORECASE)
            or not _looks_like_title(plain)
        ):
            found = _run_on_title(text, line)
            if found:
                return found
            continue
        if re.search(r"confidential(?:ity)? treatment|\bexchange act\b", words, re.IGNORECASE):
            continue
        # The names of the parties may follow on the same line
        parties = re.search(r"\s{2,}(?:between|by and between|among|by and among)\b", plain, re.IGNORECASE)
        end = line.start + (parties.start() if parties else len(plain))
        lead = re.match(r"(?:\W+|execution\s+(?:copy|version)\s+)+(?=\w)", words, re.IGNORECASE)
        label = _ATTACHMENT.match(words)
        start = line.start + (lead.end() if lead and words[0] != "(" else 0)
        if label and _DOCUMENT_KIND.search(words, label.end()):
            start += label.end() + len(words[label.end() :]) - len(words[label.end() :].lstrip(" \t\u00a0.:–—-"))
        # A title may be spread over several lines in capitals
        first = last = i
        while first and words.isupper() and not lines[first].after_blank and _continues_title(lines[first - 1]):
            first -= 1
            start = lines[first].start
        while (
            last + 1 < len(lines)
            and words.isupper()
            and not lines[last].before_blank
            and _continues_title(lines[last + 1])
        ):
            last += 1
            end = lines[last].end
        return Region(start, end)
    return None


def _continues_title(line: _Line) -> bool:
    return (
        line.text.isupper()
        and len(line.text) < 90
        and not _NOT_HEADING.fullmatch(line.text)
        and not _ATTACHMENT.match(line.text)
    )


# Numbers ------------------------------------------------------------------------------------


def _marker_from(match: re.Match[str], offset: int, inline: bool, weight: float) -> _Marker | None:
    word = (match["word"] or "").lower().rstrip(".")
    if match["decimal"]:
        numbers = [_number(n) for n in match["decimal"].split(".")]
        # "1.0" stands for "1."
        style = f"dec{len(numbers)}{'A' if match['decimal'][-1].isalpha() and match['decimal'][-2] == '.' else ''}"
        label = match["decimal"] + match["sub"]
        return _Marker(
            offset + match.start(),
            offset + match.end(),
            label,
            ((style, numbers[-1]),),
            tuple(numbers[:-1]),
            inline,
            weight,
        )
    if match["paren"]:
        label, body, wrap = match["paren"], match["paren"][1:-1], "()"
    elif match["half"]:
        label, body, wrap = match["half"], match["half"][:-1], ")"
    elif match["dotted"]:
        label = body = match["dotted"][:-1]
        wrap = "."
    else:
        label = body = match["bare"]
        wrap = "."
        if not word:
            weight = min(weight, 0.4)
            if not body.isdigit():
                return None
    if word in {"article", "part", "chapter"}:
        wrap = word
    elif word and wrap == ".":
        wrap = "."
    readings = _readings(body, wrap)
    if not readings or (word and wrap in {"article", "part", "chapter"} and body.islower() and not body.isdigit()):
        return None
    return _Marker(offset + match.start(), offset + match.end(), label, readings, (), inline, weight)


def _line_markers(text: str, line: _Line) -> Iterator[_Marker]:
    """Numbers at the start of a line. "2. (a) Fees" and "Section 2(a)" hold two."""
    position = line.start
    page = _LEADING_PAGE_NUMBER.match(text, position, line.end)
    if page:
        position = page.end()
    first = True
    while position < line.end:
        spelled = _WORD_MARKER.match(text, position, line.end)
        if spelled:
            value = _NUMBER_WORDS.index(spelled["number"].lower()) + 1
            word = spelled["word"].lower()
            wrap = "." if word == "section" else word
            yield _Marker(position, spelled.end(), spelled["number"], ((f"{wrap}1", value),), (), False, 1.0)
            return
        match = _MARKER.match(text, position, line.end)
        tight = _TIGHT_MARKER.match(text, position, line.end) if first and match is None else None
        if tight:
            numbers = [int(n) for n in tight["number"].split(".")]
            style = f"dec{len(numbers)}" if len(numbers) > 1 else ".1"
            yield _Marker(
                position, tight.end(), tight["number"], ((style, numbers[-1]),), tuple(numbers[:-1]), False, 0.8
            )
            return
        if match is None or (not first and (match["bare"] or match["word"] or match["decimal"])):
            return
        following = text[match.end() : line.end].lstrip()
        weight = 1.0
        if match["bare"] and not match["word"]:
            heading = _heading_after(text, match.end(), line.end) if following[:1].isupper() else None
            if heading is None or heading[1] - heading[0] > 80:
                return
        # "Section 5.1 of this Agreement" where a line happens to break before it
        if match["word"] and following[:1].islower():
            return
        if (
            match["dotted"]
            and len(match["dotted"]) == 2
            and match["dotted"][0].isalpha()
            and re.match(r"[A-Z]\.", following)
        ):
            return  # initials
        marker = _marker_from(match, 0, not first, weight)
        if marker is None:
            return
        yield marker
        first = False
        position = match.end()
        while position < line.end and text[position] in " \t\u00a0":
            position += 1


# (the "Consultant") A. The Company is engaging
_BEFORE_RECITAL = re.compile(r"(?:[)\"”]|\b(?:RECITALS?|BACKGROUND|WITNESSETH))\s*$")
# "in the case of both (i) and (ii), where"
_AFTER_REFERENCE = re.compile(r"above\b|below\b|hereof\b|(?:and|or|through|to)\s+\(\w+\)")
# "three (3) days"
_NUMBER_BEFORE = re.compile(
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|teen|twenty|ty|hundred|percent|second|third|\w+th|first)\s*$",
    re.IGNORECASE,
)


def _inline_markers(text: str, line: _Line, begin: int) -> Iterator[_Marker]:
    last = begin
    for match in _MARKER.finditer(text, begin, line.end):
        if match.start() == begin or not text[match.start() - 1].isspace():
            continue
        if match["bare"] and (match["word"] or "").lower() not in {"article", "section"}:
            continue
        before = text[max(line.start, match.start() - 60) : match.start()]
        following = text[match.end() : match.end() + 40].lstrip()
        if not following or following[0] in ",;)" or _AFTER_REFERENCE.match(following):
            continue
        ends = bool(_SENTENCE_END.search(before))
        if match["paren"] or match["half"]:
            if (_ITEM_REFERENCE.search(before) and not ends) or (
                match["paren"] and match["paren"][1].isdigit() and _NUMBER_BEFORE.search(before)
            ):
                continue
            weight = 0.3 if ends else 0.0
        else:
            if not (following[0].isupper() or following[0] in '"“[(' or before.rstrip().endswith(":")):
                continue
            if _REFERENCE.search(before) and not ends:
                continue
            if (
                match["dotted"]
                and match["dotted"][0].isalpha()
                and not match["word"]
                and not ends
                and not _BEFORE_RECITAL.search(before)
            ):
                continue
            weight = 0.3 if ends else 0.1
        # "6. Use of Service. (a) Customer will"
        between = text[last : match.start()].strip()
        if last > line.start and ends and 0 < len(between) < 100 and _looks_like_title(between.rstrip(".:")):
            weight = 0.8
        marker = _marker_from(match, 0, True, weight)
        if marker:
            last = marker.end
            yield marker


#: How deep each kind of number usually sits
_RANK = {"part": 0, "chapter": 1, "article": 1, ".": 2, "dec2": 3, "dec3": 4, "dec4": 5, ")": 5, "()": 5}


def _rank(style: str) -> int:
    if style.startswith("dec"):
        return _RANK.get(style[:4], 5)
    wrap = style[:-1]
    rank = _RANK.get(wrap, 5)
    if wrap == "." and style[-1] in "ai":
        rank = 5
    return rank


def _steps(state: _State, marker: _Marker) -> Iterator[tuple[float, tuple[_Open, ...]]]:
    """Ways to fit a number into the open clauses, each with a score."""
    stack = state.stack
    loose = marker.inline
    for style, value in marker.readings:
        entry = _Open(style, value, marker.label, marker.parents)
        if marker.parents:
            # "4.2": next to "4.1", or below whatever has number 4
            for depth in range(len(stack) - 1, -1, -1):
                item = stack[depth]
                if item.style == style and item.parents == marker.parents:
                    step = value - item.value
                    if 0 < step <= 1:
                        yield 2.5 + marker.weight, (*stack[:depth], entry)
                    elif 1 < step <= 4 and not loose:
                        yield 0.8, (*stack[:depth], entry)
                    elif step == 0 and not loose:
                        yield -0.5, (*stack[:depth], entry)
                    break
                numbers = (*item.parents, item.value)
                if numbers == marker.parents and not item.style.startswith("()"):
                    if value <= 1 or not loose:
                        yield (2.0 if value <= 1 else 1.0) + marker.weight, (*stack[: depth + 1], entry)
                    break
            else:
                same = [d for d, item in enumerate(stack) if item.style == style]
                depth = (
                    same[0]
                    if same
                    else next(
                        (d for d, item in enumerate(stack) if item.style[:3] == "dec" or item.style[:2] == "()"),
                        len(stack),
                    )
                )
                while (
                    depth
                    and stack[depth - 1].style not in _HOLDERS
                    and not stack[depth - 1].style.startswith(("article", "part", "chapter"))
                ):
                    depth -= 1
                if not loose:
                    yield 0.6, (*stack[:depth], entry)
                elif value == 1 and same and marker.parents[-1] == stack[same[0]].parents[-1] + 1:
                    yield 1.0, (*stack[:depth], entry)
            continue
        nested = False
        for depth in range(len(stack) - 1, -1, -1):
            item = stack[depth]
            if item.style in {"attachment", "container"}:
                break
            if item.style != style:
                continue
            step = value - item.value
            if 0 < step <= 1:
                yield 2.0 + marker.weight, (*stack[:depth], entry)
            elif loose:
                pass
            elif 1 < step <= 3:
                yield 0.3, (*stack[:depth], entry)
            elif value == 1 or step == 0:
                yield -0.6, (*stack[:depth], entry)
            nested = True
        if nested:
            # "9." then "A." then "1.": the same kind of number again, further down
            if value == 1 and stack[-1].style != style and not loose:
                yield 0.3, (*stack, entry)
            continue
        rank = _rank(style)
        # Leave the open clauses which can't hold this kind of number
        depth = len(stack)
        while depth and stack[depth - 1].style not in _HOLDERS and _rank(stack[depth - 1].style) > rank:
            above = stack[depth - 2].style if depth > 1 else ""
            if stack[depth - 1].parents and above.startswith(("article", "part", "chapter")):
                break  # "Article II", "2.05" and then "1.": a list in 2.05
            depth -= 1
        if value == 1:
            score = 0.9 if not loose else -0.5 + marker.weight
        else:
            score = -0.4 - 0.1 * min(value, 10) if not loose else -4.0
        if stack[depth - 1 : depth] and stack[depth - 1].style == "heading" and rank <= 2 and style[-1] == "1":
            # "BACKGROUND" doesn't hold the clauses after it
            yield score, (*stack[: depth - 1], entry)
            continue
        yield score, (*stack[:depth], entry)
        if depth < len(stack):
            yield score - 0.7, (*stack, entry)


#: Holders of numbers which have none themselves. Lettered recitals leave a "heading" when the
#: clauses begin, but a "container" keeps them.
_HOLDERS = frozenset(["attachment", "heading", "container"])

#: How many readings of the numbers to keep at once
_BEAM = 24


def _path(stack: tuple[_Open, ...]) -> tuple[str, ...]:
    return tuple(item.label for item in stack)


def _offer(states: dict[tuple[_Open, ...], _State], state: _State) -> None:
    known = states.get(state.stack)
    if known is None or state.score > known.score:
        states[state.stack] = state


def _skip_cost(marker: _Marker) -> float:
    if marker.inline:
        return 0.0
    return -0.8 * marker.weight


# Everything together ------------------------------------------------------------------------


def _unnumbered_heading(line: _Line, repeats: Counter[str]) -> bool:
    content = line.text.rstrip(" .:")
    if _RECITALS.fullmatch(content):
        return True
    if not (line.after_blank and line.before_blank) or len(content) > 80 or repeats[line.text] > 2:
        return False
    if line.text[-1] in ".,;" or _NOT_HEADING.fullmatch(line.text) or any(c.isdigit() for c in content):
        return False
    words = re.findall(r"[^\W\d_]{2,}", content)
    return content.isupper() and 1 <= len(words) <= 9 and sum(map(len, words)) > 4 and "_" not in content


def _find_events(
    text: str, lines: list[_Line], contents: list[Region], signatures: list[Region], operative: Span | None
) -> list[_Event]:
    """Everything which may start a clause, in the order of the text."""
    events: list[_Event] = []
    repeats = Counter(line.text for line in lines)
    seen_marker = False
    last_attachment: str | None = None
    for index, line in enumerate(lines):
        if _inside(line.start, contents):
            continue
        attachment = _attachment_at(line, bool(signatures) and signatures[0].end <= line.start)
        if attachment:
            name = _attachment_name(attachment)
            # "Exhibit 10.5" above the title is the document's number in a filing
            filing = index < 5 and not seen_marker
            # Before "the parties agree as follows" there can only be a list of attachments
            filing = filing or (operative is not None and line.start < operative[0] < len(text) * 0.3)
            if not filing and name != last_attachment:
                start = line.start + (0 if _THIS_IS.match(line.text) else attachment.start())
                events.append(_Event(start, line.start + attachment.end(), "attachment", name))
                last_attachment = name
                second = _ATTACHMENT.match(line.text, attachment.end() + 1)
                if second:
                    last_attachment = _attachment_name(second)
                    start, end = line.start + second.start(), line.start + second.end()
                    events.append(_Event(start, end, "attachment", last_attachment, nested=True))
            if len(line.text) <= 200:
                continue
        if _inside(line.start, signatures):
            continue
        if operative is None or line.start <= operative[1]:
            for match in _INLINE_RECITALS.finditer(text, line.start, line.end):
                if match.start() > line.start:
                    events.append(_Event(match.start(), match.end(), "heading", match[0]))
        begin = line.start
        for marker in _line_markers(text, line):
            seen_marker = True
            events.append(_Event(marker.start, marker.end, "marker", marker.label, marker))
            begin = marker.end
        if begin == line.start and index > 0 and _unnumbered_heading(line, repeats):
            heading = line.text.rstrip(" .:")
            events.append(_Event(line.start, line.start + len(heading), "heading", heading))
            continue
        for marker in _inline_markers(text, line, begin):
            if not _inside(marker.start, signatures):
                events.append(_Event(marker.start, marker.end, "marker", marker.label, marker))
    if operative:
        # "Beta agrees as follows:" may also stand inside a clause
        earlier = (event.marker for event in events if event.marker and event.start < operative[0])
        if not any(marker.parents or marker.readings[0][0][-1] == "1" for marker in earlier):
            events.append(_Event(operative[1], operative[1], "operative", ""))
    return sorted(events, key=lambda event: event.start)


def _without_captions(text: str, events: list[_Event], title: Region | None, body: int) -> list[_Event]:
    """Leave out headings on the cover, and the line below "EXHIBIT A", which is its heading."""
    kept: list[_Event] = []
    for event in events:
        if event.kind == "heading" and title and title.start <= event.start < title.end:
            continue
        if event.kind == "heading" and not _RECITALS.match(event.label):
            if event.start < body:
                continue
            before = kept[-1] if kept else None
            if (
                before
                and before.kind in {"attachment", "marker"}
                and not text[before.end : event.start].strip(" \t\r\n\u00a0.:–—-")
            ):
                continue
        kept.append(event)
    return kept


def _fit(events: list[_Event]) -> list[tuple[_Event, tuple[str, ...]]]:
    """The most plausible reading of the numbers: the clauses, each with its path."""
    beam = [_State(0.0, ())]
    for event in events:
        following: dict[tuple[_Open, ...], _State] = {}
        for state in beam:
            attachments = tuple(item for item in state.stack if item.style == "attachment")
            if event.kind == "operative":
                _offer(following, _State(state.score, attachments, state.trail))
            elif event.kind == "attachment":
                # "Schedule 1 Exhibit AA-1" on one line, and then "Exhibit AA-2"
                same_word = len(attachments) == 2 and attachments[1].label.split()[0] == event.label.split()[0]
                outer = attachments[:1] if event.nested or same_word else ()
                stack = (*outer, _Open("attachment", 0, event.label))
                _offer(following, _State(state.score, stack, (event, _path(stack), state.trail)))
            elif event.kind == "heading":
                heading = _Open("heading", 0, event.label)
                trail = (event, _path((*attachments, heading)), state.trail)
                # Lettered recitals go below their heading
                recitals = _RECITALS.fullmatch(event.label) is not None
                if not recitals:
                    # The numbers go on after most other headings
                    stack = tuple(item for item in state.stack if item.style != "heading")
                    _offer(following, _State(state.score, stack, trail))
                if recitals or any(item.style not in _HOLDERS for item in state.stack):
                    # and start again after some
                    below = heading if recitals else replace(heading, style="container")
                    _offer(following, _State(state.score - (0 if recitals else 0.5), (*attachments, below), trail))
            elif event.marker:
                _offer(following, _State(state.score + _skip_cost(event.marker), state.stack, state.trail))
                for score, stack in _steps(state, event.marker):
                    _offer(following, _State(state.score + score, stack, (event, _path(stack), state.trail)))
        beam = sorted(following.values(), key=lambda state: -state.score)[:_BEAM]
    accepted = []
    trail = beam[0].trail
    while trail is not None:
        accepted.append((trail[0], trail[1]))
        trail = trail[2]
    return accepted[::-1]


def _build_clauses(text: str, accepted: list[tuple[_Event, tuple[str, ...]]]) -> Iterator[Clause]:
    ends = [len(text)] * len(accepted)
    open_items: list[int] = []
    for position, (event, path) in enumerate(accepted):
        while open_items and len(accepted[open_items[-1]][1]) >= len(path):
            ends[open_items.pop()] = event.start
        open_items.append(position)
    for position, (event, path) in enumerate(accepted):
        if event.kind == "heading":
            yield Clause(event.start, ends[position], event.end, None, event.label, path)
            continue
        limit = accepted[position + 1][0].start if position + 1 < len(accepted) else len(text)
        heading = _heading_after(text, event.end, limit)
        yield Clause(
            event.start,
            ends[position],
            heading[1] if heading else event.end,
            path[-1],
            text[slice(*heading)] if heading else None,
            path,
            event.marker is not None and event.marker.inline,
        )


def get_outline(text: str) -> Outline:
    """
    Find the clauses of a contract, how they nest, and its title, table of contents, signature
    blocks and attached schedules.

    :param text: the contract as plain text. Every position refers to this text.
    """
    lines = _lines(text)
    if not lines:
        return Outline()
    contents = _find_contents(lines)
    signatures = _find_signatures(text, lines, contents)
    match = _OPERATIVE.search(text)
    operative = match.span() if match else None
    events = _find_events(text, lines, contents, signatures, operative)
    first_clause = next((e.start for e in events if e.marker and not e.marker.inline), len(text))
    title = _find_title(text, lines, first_clause)
    events = _without_captions(text, events, title, operative[0] if operative else 0)
    clauses = tuple(_build_clauses(text, _fit(events)))
    attachments = []
    for clause in clauses:
        if clause.marker and _ATTACHMENT.fullmatch(clause.marker):
            last = bisect_right(lines, clause.end - 1, key=lambda line: line.start) - 1
            while lines[last].start > clause.start and _PAGE_NUMBER.fullmatch(lines[last].text):
                last -= 1
            attachments.append(Region(clause.start, min(clause.end, lines[last].end), clause.marker))
    return Outline(title, clauses, tuple(contents), tuple(signatures), tuple(attachments))


def get_clauses(text: str) -> Iterator[Clause]:
    """The clauses, headings and attached schedules of a contract, in the order of the text."""
    yield from get_outline(text).clauses
