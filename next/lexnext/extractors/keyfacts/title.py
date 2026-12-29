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
_BEFORE_NUMBER: Final = frozenset(["no", "number", "amendment", "addendum", "supplement"])
_TOKEN: Final = re.compile(r"\S+")
_EDGE: Final = "\"“”‘’'()[]*_-–:;,."
_NUMBER: Final = re.compile(
    r"[ \t]+(?:(?:No|NO|Number|NUMBER)\b\.?[ \t]*[\w-]{1,8}|#[ \t]?\w{1,8})"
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


def find_title(text: str) -> tuple[int, int, str] | None:
    """Return the title's position, and whether a heading or the opening sentence gives it."""
    top = text[:_TOP]
    opening = _OPENING.search(top)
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
    if opening and said:
        return (*opening.span("name"), "opening")
    return None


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
    words = [token[0].strip(_EDGE).lower() for token in run]
    ends = [i for i, word in enumerate(words) if word in _STRONG]
    if not ends and words and words[-1] in _WEAK:
        ends = [len(words) - 1]
    if not ends:
        return
    end = run[ends[-1]].end()
    while text[end - 1] in _EDGE:
        end -= 1
    if not caps and _GOES_ON.match(text, end):
        return  # a sentence, not a line of its own
    if number := _NUMBER.match(text, end):
        end = number.end()
    first = 0
    while words[first] in _LINKS or not words[first]:
        first += 1
    start = run[first].start()
    while text[start] in _EDGE:
        start += 1
    yield start, end
