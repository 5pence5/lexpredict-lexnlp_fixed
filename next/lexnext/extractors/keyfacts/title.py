# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading what a contract calls itself."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

_TOP: Final = 6000
_LONGEST: Final = 16
"""Words in a title."""
_STRONG: Final = frozenset(
    [
        "agreement",
        "agreements",
        "contract",
        "deed",
        "lease",
        "indenture",
        "undertaking",
        "guarantee",
        "guaranty",
        "memorandum",
        "addendum",
        "amendment",
        "mandate",
        "debenture",
        "settlement",
        "treaty",
    ]
)
# These name a paper only when the title ends with them.
_WEAK: Final = frozenset(
    [
        "license",
        "licence",
        "letter",
        "note",
        "warrant",
        "plan",
        "certificate",
        "endorsement",
        "supplement",
        "charter",
        "policy",
        "conditions",
        "protocol",
        "understanding",
        "terms",
        "sheet",
        "order",
        "work",
        "constitution",
    ]
)
_LINKS: Final = frozenset(
    [
        "and",
        "of",
        "for",
        "to",
        "the",
        "or",
        "in",
        "on",
        "with",
        "by",
        "as",
        "a",
        "an",
        "&",
        "/",
        "-",
        "–",
        "between",
        "regarding",
    ]
)
# A title does not reach across these.
_STOPS: Final = frozenset(
    [
        "this",
        "between",
        "among",
        "copy",
        "version",
        "draft",
        "confidential",
        "exhibit",
        "appendix",
        "annex",
        "attachment",
        "page",
        "whereas",
        "contents",
        "execution",
        "redacted",
        "requested",
        "commission",
        "inc",
        "inc.",
        "ltd",
        "ltd.",
        "llc",
        "l.l.c.",
        "corp",
        "corp.",
        "corporation",
        "company",
        "limited",
        "lp",
        "l.p.",
        "plc",
        "gmbh",
        "co.",
        "dated",
        "source:",
        "filed",
        "omitted",
        "disclosed.",
        "parties",
        "party:",
        "parties:",
        "entire",
        "whole",
        "recitals",
        "preamble",
        "introduction",
    ]
)
_PLACES: Final = frozenset(
    [
        "town",
        "city",
        "county",
        "state",
        "village",
        "district",
        "borough",
        "township",
        "municipality",
    ]
)
_BEFORE_NUMBER: Final = frozenset(["no", "number", "amendment", "addendum", "supplement"])
_FIRST_LINES: Final = 600
_TOKEN: Final = re.compile(r"\S+")
_EDGE: Final = "\"“”‘’'()[]*_-–:;,."
_NUMBER: Final = re.compile(
    r"[ \t]+(?:(?:No|NO|Number|NUMBER)\b\.?[ \t]*[\w-]{1,8}(?:/[\w.-]{1,12}){0,5}|#[ \t]?\w{1,8})"
)
# "This Co-Branding Agreement (the "Agreement") is made", "THIS SUPPLY AGREEMENT is"
_GOES_ON: Final = re.compile(r"[^\S\n]?[^\s\w]*[^\S\n]?\w")
_LABEL: Final = re.compile(
    r"\s*(?:(?:Exhibit|EXHIBIT|Annex|Appendix|Schedule)\s+[\w.()-]{1,14}\s+)?"
)
_OPENING: Final = re.compile(
    r"\b(?:THIS|This)\s+(?P<name>(?:[\w&’'/,-]{1,30}\s+){0,12}?"
    r"(?:(?i:agreement|contract|deed|lease|guarantee|guaranty|amendment|memorandum|addendum|indenture|undertaking)))\b"
    r"(?=\s{0,3}[,(\[\"“]|\s{1,3}(?i:is|was|dated|made|by|between|effective|entered|sets|shall|will|has|constitutes)\b)"
)


# "SECTION 2.04 SUSPENSION OF THE AGREEMENT", "2 ENTERING A CONTRACT", and rows with leader dots
_CLAUSE: Final = re.compile(
    r"^[ \t]*(?:(?:SECTION|ARTICLE|CLAUSE)[ \t]+[\dIVX]+[\d.]*\b"
    r"|\d{1,2}(?:\.\d{1,2})*\.?[ \t]+(?=[A-Z]))[^\n]*$"
    r"|^(?:[^\n.]|\.(?!\.{3}))*+\.{4,}+[ \t]*\d{0,3}[ \t]*$"
    r"|^[ \t]*(?:SIGNED|EXECUTED|Signed|Executed)\b[^\n]*$"
    r"|^[ \t]*(?:Meaning|Definitions?|MEANING|DEFINITIONS?)[ \t]+"
    r"(?:of|OF)[ \t]+[^\n]*$"
    r"|^[^\n]*\b(?:BEING A BY-LAW|A BY-LAW TO|AN ORDINANCE|A RESOLUTION)\b[^\n]*$",
    re.MULTILINE,
)
# Pages on which every line has a number, as courts and some offices use
_COUNTED: Final = re.compile(r"^[ \t]*\d{1,2}[ \t]+(?=\S)", re.MULTILINE)
_LINES_COUNTED: Final = 15
# "Agreement Between Norland and Palmera Regarding a Fund", "Deed of Variation (Lease of Wharf)"
_WHOLE_LINE: Final = re.compile(
    r"^[ \t]*(?P<name>(?:(?:[A-Z][\w-]+[ \t]+){0,3}?(?:Agreement|Contract|Treaty|Convention|"
    r"Memorandum[ \t]+of[ \t]+Understanding)[ \t]+"
    r"(?i:between|among|on|regarding|concerning)"
    r"|(?:Deed|Contract|Memorandum|Agreement|Articles)[ \t]+of)[ \t]+[A-Z][^\n.;:]{2,200}?)[ \t]*$",
    re.MULTILINE,
)
_VERBS: Final = re.compile(
    r"\b(?:shall|will|is|are|was|has|have|may|must|dated|agree|states?\s+that)\b|\bpage\s+\d|(?:,|\b(?:the|and|of|for|to|between))$",
    re.IGNORECASE,
)


_RUNS_ON: Final = re.compile(
    r"[ \t]*\n[ \t]*(?!(?:The|This|Whereas|Between|Dated|Preamble|Recitals|Article|Section)\b"
    r"|[A-Z]{2,}\b)[^\W\d_]"
)
_SIDES: Final = re.compile(r"\s+(?:among|between)\b", re.IGNORECASE)
# "IN RESPECT OF THE RAIL CONTRACT" is about another paper
_ABOUT: Final = frozenset(["respect", "relation", "accordance", "connection", "pursuant"])


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match[0])


def find_title(text: str) -> tuple[int, int, str] | None:
    """Return the title's position, and whether a heading or the opening sentence gives it."""
    top = text[:_TOP]
    if len(_COUNTED.findall(top)) < _LINES_COUNTED:
        top = _CLAUSE.sub(_blank, top)
    line = _WHOLE_LINE.search(top, 0, _FIRST_LINES)
    if line and _VERBS.search(line["name"]) is None and _strong_before(top, line.start()) is None:
        first, last = line.span("name")
        if not line["name"].isupper() and _RUNS_ON.match(top, line.end()):
            # "Memorandum of Agreement Among the Harbour", with more names on the next line
            sides = _SIDES.search(line["name"])
            last = first + sides.start() if sides else first
        if last > first:
            return first, last, "heading"
    # "1.1 This Agency Agreement (the "Agreement")" names the paper from inside a clause
    opening = _OPENING.search(text[:_TOP])
    said = _squash(opening["name"]) if opening else ""
    if " " not in said:
        said = ""  # "This Agreement" names nothing
    runs = list(_runs(top, opening.start() if opening else len(top)))
    for start, end in runs:
        heading = _squash(top[start:end])
        if said and heading.endswith(said):
            return (*_last_words(top, start, end, len(said.split())), "heading")
    if runs:
        start, end = max(runs, key=lambda run: (_strong(top[slice(*run)]), -run[0]))
        return start, end, "heading"
    if opening and said and "attached" not in said.split():
        return (*opening.span("name"), "opening")
    return None


def _strong_before(top: str, at: int) -> tuple[int, int] | None:
    return next((run for run in _runs(top, at) if _strong(top[slice(*run)])), None)


def _squash(words: str) -> str:
    return " ".join(re.findall(r"\w+", words.lower()))


def _strong(words: str) -> bool:
    return not _STRONG.isdisjoint(_squash(words).split())


def _last_words(text: str, start: int, end: int, count: int) -> tuple[int, int]:
    """Cut a heading down to its last words, which leaves out a company's name before them."""
    places = [m.start() for m in re.finditer(r"\w+", text[start:end])]
    before = text[start : start + places[-count]].lower().split() if len(places) > count else []
    if before and before[-1].strip(_EDGE) in ("of", "form", "and", "&", ""):
        return start, end
    return start + places[-count], end


def _runs(text: str, stop: int) -> Iterator[tuple[int, int]]:
    """Yield stretches of title words that end with a kind of paper."""
    run: list[re.Match[str]] = []
    caps = True
    last = 0
    for token in _TOKEN.finditer(text, 0, stop):
        word = token[0]
        bare = word.strip(_EDGE)
        gap = text[last : token.start()]
        last = token.end()
        upper = bare.isupper() and len(bare) > 1
        link = bare.lower() in _LINKS or not bare
        fits = (upper or link) if caps else (bare[:1].isupper() or link)
        broken = gap.count("\n") > 1 and not (run and run[-1][0].lower() in _LINKS and caps)
        if run and (broken or (not caps and "\n" in gap)):
            yield from _close(text, run, caps=caps)
            run = []
        if not run:
            caps = upper
            fits = bool(bare) and bare[0].isupper() and (upper or _line_start(text, token.start()))
        if bare.lower() in _STOPS or word.lower() in _STOPS:
            fits = False
        elif any(c.isdigit() for c in bare):  # only "AMENDMENT NO. 2 TO"
            fits = bool(run) and run[-1][0].lower().strip(_EDGE) in _BEFORE_NUMBER
        if not fits:
            yield from _close(text, run, caps=caps)
            run = []
            continue
        run.append(token)
        if word[-1] in ".:;" or len(run) > _LONGEST:
            yield from _close(text, run, caps=caps)
            run = []
    yield from _close(text, run, caps=caps)


def _own_lines(text: str, run: list[re.Match[str]]) -> list[re.Match[str]]:
    """Leave out the number of the paper above its title, and the word that opens the text below.

    "LOAN NUMBER 41 LM", "LOAN AGREEMENT" and "AGREEMENT, dated May 3" are three lines.
    """
    lines: list[list[re.Match[str]]] = []
    for token in run:
        if not lines or "\n" in text[lines[-1][-1].end() : token.start()]:
            lines.append([])
        lines[-1].append(token)
    words = [[token[0].strip(_EDGE).lower() for token in line] for line in lines]
    if (
        len(lines) > 1
        and len(words[-1]) == 1
        and words[-1][0] in _STRONG
        and words[-2][-1] in _STRONG
        and len(words[-2]) > 1
    ):
        del lines[-1], words[-1]
    if (
        len(lines) > 1
        and words[0][0] in _PLACES
        and "of" in words[0][1:2]
        and _STRONG.isdisjoint(words[0])
        and not _STRONG.isdisjoint(words[1])
        and words[1][0] not in _LINKS
    ):
        del lines[0], words[0]
    if (
        len(lines) > 1
        and not _BEFORE_NUMBER.isdisjoint(words[0][1:2])
        and _STRONG.isdisjoint(words[0])
        and _BEFORE_NUMBER.isdisjoint(words[0][:1])
        and words[1][0] not in _LINKS
    ):
        del lines[0]
    return [token for line in lines for token in line]


def _line_start(text: str, at: int) -> bool:
    return _LABEL.fullmatch(text, text.rfind("\n", 0, at) + 1, at) is not None


def _close(text: str, run: list[re.Match[str]], *, caps: bool) -> Iterator[tuple[int, int]]:
    run = _own_lines(text, run)
    while caps and run and run[-1][0].lower() in ("for", "of", "and"):
        run = run[:-1]
    words = [token[0].strip(_EDGE).lower() for token in run]
    ends = [i for i, word in enumerate(words) if word in _STRONG]
    if not ends and words and words[-1] in _WEAK:
        ends = [len(words) - 1]
    if not ends:
        return
    last = ends[-1]
    line = last
    while line + 1 < len(run) and "\n" not in text[run[line].end() : run[line + 1].start()]:
        line += 1
    rest = words[last + 1 : line + 1]
    if caps and rest:
        after = text[run[line].end() : run[line].end() + 3].lstrip(" \t")
        whole = (not after or after[0] == "\n") and _VERBS.search(" ".join(rest)) is None
        # "CONTRACT OF SERVICE", "MULTI AGREEMENT CROP INSURANCE POLICY"
        if whole and ((rest[0] == "of" and len(rest) > 1) or rest[-1] in _WEAK):
            last = line
    end = run[last].end()
    while text[end - 1] in _EDGE:
        end -= 1
    if not caps and _GOES_ON.match(text, end):
        return  # a sentence, not a line of its own
    if number := _NUMBER.match(text, end):
        end = number.end()
    first = 0
    while words[first] in _LINKS or not words[first]:
        first += 1
    # "NATIONAL CENTRE CONSORTIUM TITLE RESEARCH AND DEVELOPMENT AGREEMENT", from a form
    if "title" in words[first : last - 1] and words.index("title") + 2 < last:
        first = words.index("title") + 1
    if words[first] in _ABOUT:
        return
    start = run[first].start()
    while text[start] in _EDGE:
        start += 1
    yield start, end
