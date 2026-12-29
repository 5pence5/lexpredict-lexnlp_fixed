# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Putting the steps together."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Sequence
from typing import Any

from lexnext.core.document import Intervals

from .borrowed import asides, blankets, source_in
from .definitions import Found, find_definitions, sentence_end, sentence_start
from .described import Describer
from .findings import find_faults
from .labels import number
from .mentions import Mention, find_mentions, mention_in
from .model import Analysis, Clause, Definition, Import, Range, Reference, Use
from .outline import Outline, outline_document, outline_text
from .parts import named_parts
from .reader import Reader, Settings, Sighting
from .references import resolve_mentions
from .uses import find_uses, key, tokens

_DOCUMENT = re.compile(
    r"\b(?:agreement|contract|lease|licen[cs]e|deed|indenture|plan|policy|note|warrant"
    r"|guarantee|guaranty|mortgage|letter|amendment|addendum|memorandum|charter|by-?laws"
    r"|articles|confirmation|terms|conditions|definitions|order)s?$",
    re.IGNORECASE,
)
_MARKS = tuple("\"“”„‘’'`")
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


def analyze(
    source: Any,
    reader: Reader | None = None,
    settings: Settings | None = None,
    *,
    uses: bool = True,
    faults: bool = True,
) -> Analysis:
    """Find and link the clauses, defined terms and references of one contract.

    ``source`` is a string, or a document from a reader: anything with ``text``
    and ``blocks``. With a document, clause numbers come from the file itself
    and bold type is used as evidence. With a string, both are worked out.

    ``reader`` is an optional small model, such as :class:`.reader.OnnxReader`,
    that also points out terms and references that the rules miss.

    Without ``faults`` no drafting faults are looked for, and without ``uses``
    neither those nor the uses of the terms. The rest stays the same.
    """
    text: str = source if isinstance(source, str) else source.text
    mentions = find_mentions(text)
    outline = None if isinstance(source, str) else outline_document(source)
    if outline is None:
        outline = outline_text(text, mentions)
    seen = reader.read(text) if reader else []
    limits = settings or Settings()
    described = _with_references(text, mentions, seen, limits)
    emphasis = [] if isinstance(source, str) else _emphasis(source)
    found = find_definitions(text, outline, emphasis)
    if reader:
        found = _with_terms(text, found, seen, limits)
    own, foreign = _documents(text, found)
    found = _with_asides(text, found, own)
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
    references += _described(described, outline, len(references))
    references.sort(key=lambda r: (r.start, r.end))
    definitions = _sources(text, definitions, references, own)
    imports = _imports(text, outline, own)
    words = tokens(text) if uses else []
    used: list[Use] = []
    for hit in find_uses(text, words, definitions, outline) if uses else ():
        here = outline.at(hit.start)
        used.append(
            Use(
                id=f"u{len(used) + 1}",
                start=hit.start,
                end=hit.end,
                definition=hit.definition.id,
                clause=here.id if here else None,
                embedded=hit.embedded,
            )
        )
    problems = (
        find_faults(text, outline, words, definitions, used, references, imports)
        if uses and faults
        else []
    )
    added, named = named_parts(text, outline, references, names)
    clauses = (
        sorted([*outline.clauses, *added], key=lambda c: c.start) if added else outline.clauses
    )
    if named:
        first = len(references) + 1
        named = [dataclasses.replace(r, id=f"r{i}") for i, r in enumerate(named, first)]
        references = sorted([*references, *named], key=lambda r: (r.start, r.end))
    return Analysis(
        text=text,
        clauses=tuple(clauses),
        definitions=tuple(definitions),
        uses=tuple(used),
        references=tuple(references),
        findings=tuple(dataclasses.replace(f, id=f"f{i}") for i, f in enumerate(problems, 1)),
        imports=tuple(imports),
    )


def _with_terms(
    text: str, found: list[Found], seen: Sequence[Sighting], limits: Settings
) -> list[Found]:
    """Drop doubtful terms that the model does not see, and add those it is sure of."""
    terms = [s for s in seen if s.kind == "term"]
    supported = Intervals(s for s in terms if s.score >= limits.keep)
    out = [
        d
        for d in found
        if text[max(0, d.start - 1) : d.start] in _MARKS or supported.overlapping(d.start, d.end)
    ]
    known = Intervals(out)
    for s in terms:
        if s.score >= limits.add and not known.overlapping(s.start, s.end):
            term = " ".join(text[s.start : s.end].split())
            body = (sentence_start(text, s.start), sentence_end(text, s.end, len(text)))
            out.append(Found(term, s.start, s.end, "inline", body, "model", (1 << 26) + s.start))
    out.sort(key=lambda d: (d.start, d.end))
    return out


def _with_references(
    text: str, mentions: list[Mention], seen: Sequence[Sighting], limits: Settings
) -> list[Sighting]:
    """Add the references that the model is sure of. Return those described in words."""
    sure = [s for s in seen if s.kind != "term" and s.score >= limits.add]
    if not sure:
        mentions.sort(key=lambda m: m.start)
        return []
    known = Intervals(mentions)
    pointed = Intervals(sure)
    for mention in mentions:
        if kinds := {s.kind for s in pointed.overlapping(mention.start, mention.end)}:
            mention.foreign = kinds == {"outside"}
    described = []
    for s in sure:
        if known.overlapping(s.start, s.end):
            continue
        if found := mention_in(text, s.start, s.end):
            found.foreign = s.kind == "outside"
            mentions.append(found)
        else:
            described.append(s)
    mentions.sort(key=lambda m: m.start)
    return described


def _described(seen: Sequence[Sighting], outline: Outline, count: int) -> list[Reference]:
    describer = Describer(outline)
    out = []
    for i, s in enumerate(seen, count + 1):
        outside = s.kind == "outside"
        targets = () if outside else describer.find(s.start, s.end)
        here = outline.at(s.start)
        out.append(
            Reference(
                id=f"r{i}",
                start=s.start,
                end=s.end,
                mention=(s.start, s.end),
                keyword="provision",
                label=" ".join(outline.text[s.start : s.end].split()),
                scope="external" if outside else "internal" if targets else "unknown",
                status="external" if outside else "resolved" if targets else "ambiguous",
                targets=tuple(c.id for c in targets),
                clause=here.id if here else None,
                confidence=round(s.score * 0.8, 3),
            )
        )
    return out


def _with_asides(text: str, found: list[Found], own: frozenset[str]) -> list[Found]:
    """Add "the Loans (as defined in the Facility Agreement)", if nothing here defines Loans."""
    known = {key(d.term) for d in found}
    out = list(found)
    for (start, end), _, stop in asides(text, own):
        term = text[start:end]
        if key(term) not in known:
            known.add(key(term))
            group = (1 << 24) + start
            out.append(Found(term, start, end, "pointer", (start, stop), "borrowed", group))
    out.sort(key=lambda d: (d.start, d.end))
    return out


def _imports(text: str, outline: Outline, own: frozenset[str]) -> list[Import]:
    out = []
    for i, ((start, end), source) in enumerate(blankets(text, own), 1):
        here = outline.at(start)
        box = outline.container(here)
        out.append(
            Import(
                id=f"i{i}",
                start=start,
                end=end,
                instrument=source.name,
                clause=here.id if here else None,
                within=box.id if box else None,
            )
        )
    return out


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
                or (not hits and (" " not in name or d.start < 1500))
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
    r"\b(?P<how>for\s+(?:the\s+)?purposes?\s+of|(?:as|when)\s+used\s+in|used\s+in|in)\s+"
    r"(?:(?P<this>this)\s+)?"
    r"(?P<sub>sub-?)?(?P<word>section|clause|article|paragraph|schedule|exhibit|annex|appendix|part)\b"
    r"(?:\s+(?P<mark>\([a-z0-9]{1,5}\)))?(?:\s+(?P<label>\d+(?:\.\d+)*(?:\([a-z0-9]+\))*))?(?(this)|(?<=[\d)]))",
    re.IGNORECASE,
)


_NO_LIMIT = re.compile(
    r"[^.:;]{0,12}\b(?:and|or)\s+(?:elsewhere|throughout|otherwise)\b"
    r"|[^.:;\"“]{0,60}\b(?:in|to|of|throughout|and)\s+this\s+(?:agreement|contract|deed|lease|licen[cs]e)\b",
    re.IGNORECASE,
)
# "For the purposes of clause 5, "Storm" means", and not "Section 11 of the Act"
_THEN_TERM = re.compile(r"\s*,?\s*(?:the\s+)?(?:(?:words?|terms?|expressions?)\s+)?[\"“‘']")


def _limit(text: str, start: int, end: int, *, opening: bool) -> re.Match[str] | None:
    """Find "for the purposes of this Section". A mere "in this Section" must open the sentence."""
    for m in _LIMIT.finditer(text, start, end):
        if m["this"] is None and not (
            m["how"].lower().startswith("for") and _THEN_TERM.match(text, m.end())
        ):
            continue  # "as used in Section 5" may be a pointer to that section
        if _NO_LIMIT.match(text, m.end()) or (
            not m["how"].lower().startswith("for")
            and re.search(
                r"\bthis\s+(?:agreement|contract|deed|lease)\b", text[start : m.start()], re.I
            )
        ):
            continue
        if m["how"].lower() != "in" or (opening and not text[start : m.start()].strip(" \t\xa0(")):
            return m
    return None


class _Scopes:
    """Works out which part of the contract a definition is limited to."""

    def __init__(self, text: str, outline: Outline) -> None:
        self.text = text
        self.outline = outline
        self._leads: dict[str, tuple[int, str | None]] = {}
        self._by_name: dict[str, list[Clause]] = {}
        for clause in outline.clauses:
            self._by_name.setdefault(clause.full.lower(), []).append(clause)

    def of(self, d: Found) -> str | None:
        """Return the id of the clause that limits ``d``, or ``None``."""
        text = self.text
        chain = self.outline.chain(self.outline.at(d.start))
        low = sentence_start(text, d.start, chain[0].label_end if chain else 0)
        near = max(low, d.start - 250)
        m = _limit(text, near, d.start, opening=near == low)
        if m is None:
            high = sentence_end(text, d.end, min(len(text), d.end + 70))
            m = _limit(text, d.end, high, opening=False)
        if m is not None and (found := self._named(m, chain)):
            return found
        if d.kind == "inline":
            return None  # (the "Products") names something, wherever it stands
        for clause in chain:
            after, scope = self._lead(clause)
            if scope and d.start >= after:
                return scope
        return None

    def _lead(self, clause: Clause) -> tuple[int, str | None]:
        """Read "For purposes of this Section 2:" at the top of a clause, for the list below it."""
        if clause.id not in self._leads:
            stop = min(clause.end, clause.label_end + 300)
            colon = self.text.find(":", clause.label_end, stop)
            m = _limit(self.text, clause.label_end, colon, opening=False) if colon > 0 else None
            if m is None and colon > 0:
                m = _LIMIT.search(self.text, clause.label_end, colon)
                if m and (m["this"] is None or _NO_LIMIT.match(self.text, m.end())):
                    m = None
                if m and not re.search(
                    r"\b(?:follow|mean|defin|terms?)", self.text[clause.label_end : colon], re.I
                ):
                    m = None
            opening = self.text[clause.start : max(colon, clause.start)]
            if m and re.search(
                r"\bthis\s+(?:agreement|contract|deed|lease|licen[cs]e)\b", opening, re.I
            ):
                m = None  # "Terms used in this Agreement have the meanings given in this Section:"
            self._leads[clause.id] = (
                colon,
                self._named(m, self.outline.chain(clause)) if m else None,
            )
        return self._leads[clause.id]

    def _named(self, m: re.Match[str], chain: list[Clause]) -> str | None:
        word, label = m["word"].lower(), m["label"]
        if m["this"] is None:
            boxed = word in {"schedule", "exhibit", "annex", "appendix"}
            named = self._by_name.get(f"{word} {label}" if boxed else label, [])
            return named[0].id if len(named) == 1 else None
        if word in {"schedule", "exhibit", "annex", "appendix"}:
            return next((c.id for c in chain if c.kind == "attachment"), None)
        if word in {"article", "part"}:
            if typed := next((c.id for c in chain if c.kind == word), None):
                return typed
            if word == "part" or not label:
                return None
        marked = [c for c in chain if c.marks]
        if m["mark"]:  # "this paragraph (c)"
            marked = [c for c in marked if c.marks[-1] == m["mark"].strip("()")]
        if marked and (m["mark"] or (m["sub"] and not label)):
            return marked[0].id
        numbered = [c for c in chain if c.number and not c.marks and c.kind == "clause"]
        if label:
            head = number(label.split("(")[0])
            exact = [c for c in chain if c.full == label] or [
                c for c in numbered if c.number == head
            ]
            if exact:
                return exact[0].id
        if not numbered:
            return None
        return (numbered[-1] if word == "clause" else numbered[0]).id


def _number(text: str, found: list[Found], outline: Outline) -> list[Definition]:
    groups: dict[int, list[str]] = {}
    for i, d in enumerate(found, 1):
        groups.setdefault(d.group, []).append(f"d{i}")
    out = []
    scopes = _Scopes(text, outline)
    for i, d in enumerate(found, 1):
        here = outline.at(d.start)
        out.append(
            Definition(
                id=f"d{i}",
                term=d.term,
                start=d.start,
                end=d.end,
                kind=d.kind,
                body=d.body,
                clause=here.id if here else None,
                scope=scopes.of(d),
                aliases=tuple(x for x in groups[d.group] if x != f"d{i}"),
                rule=d.rule,
            )
        )
    return out


def _sources(
    text: str, definitions: list[Definition], references: list[Reference], own: frozenset[str]
) -> list[Definition]:
    """Tie "has the meaning set out in Section 3" to that reference, or name the other document."""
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
        other = ref.instrument if ref and ref.scope == "external" else ""
        if not other and (ref is None or ref.scope == "external"):
            found = source_in(text, d.end, d.body[1], own)
            other = found.name if found else ""
        out.append(dataclasses.replace(d, source=ref.id if ref else None, instrument=other))
    return out
