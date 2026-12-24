# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Terms that take their meaning from another document.

There are three ways to do it: ``"Fees" has the meaning given in the Fee Letter``,
``the Loans (as defined in the Facility Agreement)``, and one sentence for every
term, ``Terms defined in the Facility Agreement have the same meaning in this Deed``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lexnext.scanning import Scanner

from .model import Range

_G = r"[\s\xa0]+"
_WORD = r"[A-Z][\w’'&./-]*(?<![.’'])"
_NAME = (
    rf"(?:(?:Rule|Regulation){_G}\d[\w.-]*\w"
    rf"|(?:(?:19|20)\d\d{_G})?{_WORD}"
    rf"(?:,?{_G}(?:(?:of|and|for|the|on|in|to|&){_G}){{0,2}}{_WORD}){{0,9}}(?:{_G}(?:19|20)\d\d)?"
    rf"(?:{_G}(?:[a-z]+{_G})?(?:agreement|lease|deed|contract|mortgage|licen[cs]e)\b)?)"
)
# "Section 1.1 of the", "the recitals to that certain"
_PLACE = (
    rf"(?:(?:the{_G})?(?:sections?|articles?|clauses?|paragraphs?|part|schedule|exhibit|annex"
    rf"|appendix|recitals?|preamble){_G}(?:[\w.()-]+{_G})?(?:of|to|in){_G})?"
)
_WHICH = rf"(?P<which>(?:the|that|such|an?|its|their|our|your|any|each){_G}(?:certain{_G})?)?"
_FROM = re.compile(
    rf"\b(?:in|by|under|by{_G}reference{_G}to){_G}(?:or{_G}by{_G}reference{_G}(?:in|to){_G})?"
    rf"{_PLACE}{_WHICH}[\"“]?(?P<name>{_NAME})"
)
_MEANING = re.compile(
    r"\b(?:defined(?!\s+as\b)|definitions?|meanings?|assigned|ascribed|given|attributed)\b",
    re.IGNORECASE,
)
_SELF = re.compile(
    r"[IVX]+$|(?:Section|Article|Clause|Paragraph|Part|Schedule|Exhibit|Annex|Appendix|Recital|Preamble"
    r"|Definitions?|Attachment|Addendum|Condition|Background|Introduction)s?\b(?!.*\b(?:Agreement"
    r"|Deed|Contract|Lease)\b)",
    re.IGNORECASE | re.DOTALL,
)
# "instructions issued by the Commission" names who wrote it, not the document
_ISSUED = re.compile(
    rf"\b(?:promulgated|issued|adopted|published|made|prepared|given|provided|delivered|established)"
    rf"(?:{_G}by[^.;]{{1,60}})?{_G}$",
    re.IGNORECASE,
)
_TRADE = re.compile(
    r"\b(?:EXW|Ex[ -]Works|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DAT|DDP|DDU)\b", re.I
)
_ASIDE = re.compile(
    rf"(?<=[\s\xa0(\[,])(?:as{_G}(?:such{_G}(?:terms?|phrase|expression){_G}(?:is|are){_G})?"
    rf"|(?:each{_G})?as{_G}|(?<=[(\[]))defined(?={_G}(?:in|by|under)\b)"
)
_TERM_BEFORE = re.compile(
    rf"(?P<term>{_WORD}(?:{_G}(?:(?:of|and|for|to|in|of{_G}the|&){_G})?{_WORD}){{0,6}})[\"”]?$"
)
_ALL_TERMS = Scanner(
    rf"\b(?:capitali[sz]ed{_G}(?:terms?|words?|expressions?)"
    rf"|(?:terms?|words?|expressions?|definitions){_G}(?:and{_G}(?:expressions?|phrases?|terms?){_G})?"
    rf"(?:which{_G}are{_G}|that{_G}are{_G})?(?:used|defined|not|contained|in{_G}capital))\b",
    re.IGNORECASE,
)
_NOT_ALL = re.compile(rf"\b(?:such|following|the|that|this){_G}$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Source:
    """The document that a meaning comes from, by the name used here."""

    start: int
    end: int
    name: str


def source_in(text: str, start: int, end: int, own: frozenset[str]) -> Source | None:
    """Find "in the Facility Agreement" between two positions. ``own`` names this contract."""
    for m in _FROM.finditer(text, start, end):
        if m["which"] is None and " " not in m["name"] and not m["name"].isupper():
            continue  # "in Euros"
        name = " ".join(m["name"].split())
        if " " not in name and re.match(r"(?:such|any|each)\b", m["which"] or "", re.I):
            continue  # "as defined in such Phase"
        if m[0][:2] in {"by", "un"} and _ISSUED.search(text, max(start, m.start() - 80), m.start()):
            continue
        if name.lower() in own or _SELF.match(name) or not _MEANING.search(text, start, m.start()):
            continue
        return Source(*m.span("name"), name)
    return None


def asides(text: str, own: frozenset[str]) -> list[tuple[Range, Source, int]]:
    """Find "the Loans (as defined in the Facility Agreement)": the term, the source, the end."""
    out = []
    for m in _ASIDE.finditer(text):
        low = max(0, m.start() - 90)
        term = _TERM_BEFORE.search(text[low : m.start()].rstrip(" \t\r\n\xa0([,"))
        if term is None:
            continue
        start, end = low + term.start("term"), low + term.end("term")
        if article := re.match(rf"(?:The|A|An|Any|Each|All|No|Such){_G}", text[start:end]):
            start += article.end()
        stop = min(len(text), m.end() + 160)
        close = re.compile(r"[);\n]|\.\s").search(text, m.end(), stop)
        found = source_in(text, m.end() - 7, close.start() if close else stop, own)
        if found and found.name.lower().startswith("incoterms"):
            trade = _TRADE.search(text, start, end)  # "by Airspan CIP (as defined in ...)"
            start, end = trade.span() if trade else (start, start)
        if found is not None and start < end:
            out.append(((start, end), found, close.start() if close else found.end))
    return out


def blankets(text: str, own: frozenset[str]) -> list[tuple[Range, Source]]:
    """Find the sentences that take every term, or every undefined one, from another document."""
    out: list[tuple[Range, Source]] = []
    for m in _ALL_TERMS.finditer(text):
        if out and m.start() < out[-1][0][1]:
            continue
        if _NOT_ALL.search(text[max(0, m.start() - 12) : m.start()]) and "apital" not in m[0]:
            continue
        stop = re.compile(r"\.(?=\s+[A-Z(\d\"“]|\s*$)|\n\s*\n|;").search(
            text, m.end(), m.end() + 700
        )
        end = stop.start() if stop else min(len(text), m.end() + 700)
        sentence = text[m.start() : end]
        if not re.search(
            r"\bmeanings?\b|\b(?:are|is|as)\s+defined\b|\bdefinitions\b", sentence, re.I
        ):
            continue
        if found := source_in(text, m.start(), end, own):
            out.append(((m.start(), end), found))
    return out
