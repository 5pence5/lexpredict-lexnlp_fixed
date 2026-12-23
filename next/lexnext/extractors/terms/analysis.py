# SPDX-License-Identifier: MIT
"""Putting the steps together."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from typing import Any

from .definitions import Found, find_definitions
from .findings import find_faults
from .mentions import find_mentions
from .model import Analysis, Definition, Range, Reference, Use
from .outline import Outline, outline_document, outline_text
from .references import resolve_mentions
from .uses import find_uses, tokens

_DOCUMENT = re.compile(
    r"\b(?:agreement|contract|lease|licen[cs]e|deed|indenture|plan|policy|note|warrant"
    r"|guarantee|guaranty|mortgage|letter|amendment|addendum|memorandum|charter|by-?laws"
    r"|articles|confirmation|terms|conditions|definitions|order)s?$",
    re.IGNORECASE,
)
_INTRODUCED = re.compile(
    r"\b(?P<how>this|that\s+certain|the|an?|certain|such|existing|original|prior|each"
    r"|any)\s+(?:[\w’'&,-]+\s+){0,12}?(?:agreement|contract|lease|licen[cs]e|deed|indenture"
    r"|plan|policy|note|warrant|guarantee|guaranty|letter|amendment|addendum|memorandum"
    r"|confirmation|terms|order)\b",
    re.IGNORECASE,
)


_OWN_TITLE = re.compile(
    r"\b(?:This|this|THIS)\s+(?P<name>(?:[A-Z][\w’'&-]*\s+){1,6}"
    r"(?i:agreement|contract|lease|deed|licen[cs]e|indenture|guarant(?:ee|y)|plan|policy))\b"
)


def analyze(source: Any) -> Analysis:
    """Find and link the clauses, defined terms and references of one contract.

    ``source`` is a string, or a document from a reader: anything with ``text``
    and ``blocks``. With a document, clause numbers come from the file itself
    and bold type is used as evidence. With a string, both are worked out.
    """
    text: str = source if isinstance(source, str) else source.text
    mentions = find_mentions(text)
    outline = None if isinstance(source, str) else outline_document(source)
    if outline is None:
        outline = outline_text(text, mentions)
    emphasis = [] if isinstance(source, str) else _emphasis(source)
    found = find_definitions(text, outline, emphasis)
    own, foreign = _documents(text, found)
    definitions = _number(text, found, outline)

    names = {d.term.lower(): d for d in reversed(definitions)}
    references: list[Reference] = []
    for r in resolve_mentions(text, mentions, outline, own, foreign):
        term = None
        if r.term is not None:
            word = text[slice(*r.term)].strip("\"“”'‘’ ")
            term = names.get(word.lower())
            if term is None:
                term = next(
                    (d for name, d in names.items() if word.lower().startswith(name + " ")), None
                )
        references.append(
            Reference(
                id=f"r{len(references) + 1}",
                start=r.start,
                end=r.end,
                mention=r.mention,
                keyword=r.keyword,
                label=r.label,
                scope=r.scope,
                status="resolved" if term and r.term else r.status,
                targets=r.targets,
                target_definition=term.id if term else None,
                within=f"r{r.within + 1}" if r.within is not None else None,
                clause=r.clause,
                relation=r.relation,
                this=r.this,
                title=r.title,
                instrument=r.instrument,
                confidence=r.confidence,
            )
        )
    definitions = _sources(definitions, references)
    words = tokens(text)
    uses: list[Use] = []
    for hit in find_uses(text, words, definitions, outline):
        here = outline.at(hit.start)
        uses.append(
            Use(
                id=f"u{len(uses) + 1}",
                start=hit.start,
                end=hit.end,
                definition=hit.definition.id,
                clause=here.id if here else None,
                embedded=hit.embedded,
            )
        )
    faults = find_faults(text, outline, words, definitions, uses, references)
    return Analysis(
        text=text,
        clauses=tuple(outline.clauses),
        definitions=tuple(definitions),
        uses=tuple(uses),
        references=tuple(references),
        findings=tuple(dataclasses.replace(f, id=f"f{i}") for i, f in enumerate(faults, 1)),
    )


def _emphasis(document: Any) -> list[Range]:
    out: list[Range] = []
    for block in document.blocks:
        attrs = dict(getattr(block, "attrs", None) or {})
        for item in attrs.get("emphasis") or ():
            out.append((int(item[0]), int(item[1])))
    for note in getattr(document, "annotations", ()):
        if note.kind.split(".")[0] in {"emphasis", "bold", "underline"}:
            out.append((note.start, note.end))
    out.sort()
    return out


def _documents(text: str, found: Iterable[Found]) -> tuple[frozenset[str], frozenset[str]]:
    """Which defined names mean this contract, and which mean another document."""
    own = {
        " ".join(m["name"].lower().split())
        for m in _OWN_TITLE.finditer(text, 0, min(len(text), 6000))
    }
    foreign: set[str] = set()
    for d in found:
        name = " ".join(d.term.lower().split())
        acronym = d.kind == "inline" and re.fullmatch(r"[A-Z]{2,6}", d.term)
        if not (_DOCUMENT.search(name) or acronym):
            continue
        passage = text[d.body[0] : d.start] if d.kind == "inline" else text[d.end : d.body[1]][:200]
        hits = [m["how"].lower() for m in _INTRODUCED.finditer(passage)]
        if d.kind == "inline":
            this = bool(hits) and hits[-1] == "this"
            this = (
                this
                or bool(
                    re.search(r"\(\s*this\s+[\"“]?\s*$", text[max(0, d.start - 12) : d.start], re.I)
                )
                or not hits
            )
        else:
            this = bool(hits) and hits[0] == "this"
        if this and acronym and not hits:
            continue  # a company or a law, not a document
        (own if this else foreign).add(name)
    if not {"agreement", "contract"} & (own | foreign):
        own |= {"agreement", "contract"}
    return frozenset(own), frozenset(foreign - own)


_LIMIT = re.compile(
    r"\bthis\s+(?:sub-?)?(section|clause|article|paragraph|schedule|exhibit|annex|appendix|part)\b",
    re.IGNORECASE,
)


def _number(text: str, found: list[Found], outline: Outline) -> list[Definition]:
    groups: dict[int, list[str]] = {}
    for i, d in enumerate(found, 1):
        groups.setdefault(d.group, []).append(f"d{i}")
    out = []
    for i, d in enumerate(found, 1):
        here = outline.at(d.start)
        scope = None
        if d.scoped:
            near = text[max(0, d.start - 130) : d.end + 60]
            word = m[1].lower() if (m := _LIMIT.search(near)) else ""
            chain = outline.chain(here)
            if word in {"schedule", "exhibit", "annex", "appendix"}:
                scope = next((c.id for c in chain if c.kind == "attachment"), None)
            elif word == "article":
                scope = next((c.id for c in chain if c.kind == "article"), None)
            elif word:
                numbered = [c for c in chain if c.number and not c.marks]
                scope = numbered[0].id if numbered else None
        out.append(
            Definition(
                id=f"d{i}",
                term=d.term,
                start=d.start,
                end=d.end,
                kind=d.kind,
                body=d.body,
                clause=here.id if here else None,
                scope=scope,
                aliases=tuple(x for x in groups[d.group] if x != f"d{i}"),
                rule=d.rule,
            )
        )
    return out


def _sources(definitions: list[Definition], references: list[Reference]) -> list[Definition]:
    """Tie "has the meaning set out in Section 3" to that reference."""
    out = []
    k = 0
    for d in definitions:
        if d.kind != "pointer":
            out.append(d)
            continue
        while k < len(references) and references[k].start < d.end:
            k += 1
        ref = next(
            (
                r
                for r in references[k : k + 3]
                if d.end <= r.start < d.body[1] and (r.label or r.this)
            ),
            None,
        )
        out.append(dataclasses.replace(d, source=ref.id) if ref else d)
    return out
