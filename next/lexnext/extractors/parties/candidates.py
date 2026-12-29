# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Every name in a contract that could be a party, and what the text around it says.

The party picker (``picker.py``) learned from these figures. If one of them changes its
meaning, the picker has to be trained again with ``tools/parties/train_picker.py``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final

from .bodies import is_body
from .introduction import Draft
from .names import has_form, looks_organisational
from .roles import is_role, only_role

_HEAD: Final = 7000
_TAIL: Final = 2500
_FULL: Final = 90_000
_WORD: Final = re.compile(r"[A-Za-z0-9À-ÿ][\w.&'’/\-]*|&|\[[^\[\]\n]{2,60}\]|_{4,}|[,;:()\"“”.\n]")
# Words that end a name, words that may join two names, and words inside a name.
_HARD: Final = frozenset(
    [
        "between",
        "among",
        "by",
        "with",
        "to",
        "from",
        "is",
        "as",
        "at",
        "upon",
        "under",
        "that",
        "which",
        "whereas",
        "this",
        "these",
        "shall",
        "will",
        "may",
        "must",
        "agrees",
        "pursuant",
        "hereinafter",
        "and/or",
        "or",
    ]
)
_SOFT: Final = frozenset(["and", "&", ",", "for", "in", "on"])
_GLUE: Final = frozenset(["of", "the", "de", "la", "del", "y", "a", "an"])
_SHORT_FORM: Final = re.compile(
    r"(?:[A-Za-z]\.)+[A-Za-z]?\.?|(?:Inc|Corp|Co|Ltd|No|St|Dr|Mr|Mrs|Ms|Jr|Sr|Bros|Dept|Assn|Cir|Ft|Mt)\.",
    re.I,
)
_VERB: Final = (
    r"(?:shall|must|will|may|agrees?|warrants?|acknowledges?|undertakes?|represents?|accepts?"
    r"|certif(?:y|ies)|is responsible|is required|consents?|covenants?|has agreed)"
)
_SUBJECTS: Final = (
    re.compile(
        rf"\b(?:the|each|every|any|an?|The|THE|Each|An?)\s+((?:[A-Za-z][\w'’\-]*\s+){{0,3}}?[A-Za-z][\w'’\-]*)\s+(?={_VERB}\b)"
    ),
    re.compile(rf"\b(You|you|We|we|I)\b(?=\s+{_VERB})"),
)
_LABEL: Final = re.compile(
    r"\(\s*(?:[^()\"“”]{0,80}?)[\"“']{1,2}\s*(?:the\s+)?([^\"“”()]{1,60}?)\s*[\"”']{1,2}"
    r"|\(\s*(?:the\s+)?([A-Z][\w&.\- ]{1,30})\s*\)"
)
_BLANK: Final = re.compile(r"\[[^\[\]\n]{3,70}\]|<[A-Za-z][^<>\n]{3,60}>")
_NOT_A_ROLE: Final = frozenset(
    [
        "this",
        "that",
        "such",
        "which",
        "party",
        "parties",
        "other",
        "agreement",
        "contract",
        "it",
        "they",
        "he",
        "she",
        "who",
        "section",
        "provisions",
        "term",
        "terms",
        "same",
        "following",
        "person",
        "paragraph",
        "information",
        "data",
        "work",
        "services",
    ]
)
_THE: Final = r"(?:the\s+)?"
_BEFORE: Final[Mapping[str, re.Pattern[str]]] = {
    name: re.compile(pattern, 0 if name == "behalf" else re.I)
    for name, pattern in {
        "between": rf"\bbetween\s*:?\s*{_THE}$",
        "byand": rf"\bby\s+and\s+(?:between|among)\s*:?\s*{_THE}$",
        "among": rf"\b(?:among|amongst)\s*:?\s*{_THE}$",
        "and": rf"(?:\band|&)\s*:?\s*{_THE}$",
        "comma": rf",\s*{_THE}$",
        "num": rf"\(?(?:\d|[a-c]|i{{1,3}})[).]\s*{_THE}$",
        "line": rf"(?:\n|^)\s*{_THE}$",
        "of": rf"\bof\s+{_THE}$",
        "by": rf"\bby\s*:?\s*{_THE}$",
        "with": rf"\bwith\s+{_THE}$",
        "to": rf"\bto\s+{_THE}$",
        "for": rf"\bfor\s+{_THE}$",
        "under": rf"\b(?:under|pursuant to|in accordance with|see|per)\s+{_THE}$",
        "behalf": rf"\b(?:behalf of|FOR|For)\s*:?\s*{_THE}$",
        "in": rf"\b(?:in|at|from)\s+{_THE}$",
        "colon": rf":\s*{_THE}$",
        "whereas": rf"\bwhereas,?\s+{_THE}$",
        "the": r"\bthe\s+$",
        "quote": rf"[\"“'(]\s*{_THE}$",
        "hash": rf"[*#_|]\s*{_THE}$",
    }.items()
}
_AFTER: Final[Mapping[str, re.Pattern[str]]] = {
    name: re.compile(pattern, 0 if name in {"acro", "by"} else re.I)
    for name, pattern in {
        "label": r"\s*,?\s*\((?:[^()]{0,60})[\"“']",
        "acro": r"\s*\([A-Z][\w&.\-]{1,12}\)",
        "and": r"\s*,?\s*(?:and|&)\b",
        "comma": r"\s*,",
        "line": r"\s*\n",
        "dot": r"\s*\.",
        "kind": r"\s*,?\s*(?:\([^)]*\)\s*)?(?:an?|the)\s+[\w ,\-]{0,40}(?:corporation|company|partnership|agency|body|tribe|bank|municipality|district|association|state|organi[sz]ation|entity|individual|government)\b",
        "hereinafter": r"[^.]{0,80}?\b(?:hereinafter|hereafter|herein called|referred to as)",
        "acting": r"[^.]{0,20}?\b(?:acting|represented|through its|by its|on behalf)\b",
        "addr": r"[^.;]{0,30}?\b(?:whose|having (?:its|a)|located at|with offices|of \d|registered)\b",
        "verb": rf"\s*(?:\([^)]{{0,50}}\)\s*)?,?\s*{_VERB}\b",
        "are": r"\s+(?:are|enter|have|wish|desire|recogni[sz]e|is entering|hereby)\b",
        "by": r"\s*(?:\n\s*)*(?:By|BY|Signed|Signature|Name|/s/)\b",
        "of": r"\s+(?:of|for)\b",
        "act": r"\s+(?:Act|Regulations?|Code|Order|Agreement|Form|Policy|Program|Plan|Schedule|Section|Clause)\b",
        "poss": r"\s*['’]s\b",
        "digit": r"\s+\d",
    }.items()
}
_KINDS: Final[Mapping[str, frozenset[str]]] = {
    kind: frozenset(words.split())
    for kind, words in {
        "gov": "department agency bureau commission administration office authority board council ministry service secretary government comptroller corps institute division directorate treasury crown state united county city town tribe tribes nation band district university school college borough",
        "org": "inc llc ltd limited corporation corp company bank association trust foundation partnership plc lp society union fund group club hospital centre center institute laboratory",
        "doc": "agreement contract act section article appendix exhibit schedule form memorandum understanding terms conditions policy plan program programme regulations code order amendment page title part clause annex attachment number date notice statement guide guidance version effective purpose background introduction recitals witnesseth settlement license licence lease grant services",
        "per": "mr mrs ms dr director president chairman chief secretary-general officer counsel attorney esq manager administrator commissioner",
        "place": "street avenue road washington suite floor building york california texas virginia ohio london drive p.o.",
        "date": "january february march april may june july august september october november december monday",
    }.items()
}
FEATURES: Final[tuple[str, ...]] = (
    *[
        "pos",
        "rpos",
        "len",
        "chars",
        "cnt",
        "low",
        "subj",
        "subjs",
        "lsubj",
        "lsubjs",
        "caps",
        "form",
        "org",
        "body",
        "isrole",
        "onlyrole",
        "ph",
        "digit",
        "and",
    ],
    *[
        "comma",
        "the",
        "lowstart",
        "haslab",
        "labrole",
        "btw",
        "title",
        "insig",
        "length",
        "rule",
        "ralias",
        "nrule",
        "nintro",
        "nform",
        "nunnamed",
        "ntot",
    ],
    *(f"l_{k}" for k in _BEFORE),
    *(f"r_{k}" for k in _AFTER),
    *(f"{p}_{k}" for k in _KINDS for p in "kfz"),
    *[
        "docforms",
        "hform",
        "lnear",
        "lmark",
        "seps",
        "segstop",
        "andnext",
        "nsup",
        "nsub",
        "islab",
        "supcnt",
        "subcnt",
        "suprule",
        "subrule",
    ],
    *["samestart", "order", "ncand", "pref", "suff"],
)


def key_of(name: str | None) -> str:
    """Return a name without its spaces, marks, capitals and leading "the"."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"(?i)^the\s", "", name or "").lower())


@dataclass(slots=True)
class Candidate:
    """A name, role or blank that may be a party."""

    key: str
    name: str
    start: int
    end: int
    label: str
    label_span: tuple[int, int] | None
    places: int
    figures: dict[str, float] = field(default_factory=dict)
    draft: Draft | None = None

    @property
    def label_key(self) -> str:
        """The key of the short name printed behind the name."""
        return key_of(self.label)

    def row(self) -> list[float]:
        """Return the figures in the order of ``FEATURES``."""
        return [float(self.figures[name]) for name in FEATURES]


def _words(text: str, start: int, end: int) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    breaks = 0
    for match in _WORD.finditer(text, start, end):
        word, (a, b) = match[0], match.span()
        if word == "\n":
            breaks += 1
            continue
        if breaks:
            out.append(("|" if breaks > 1 else "/", a, a))
        breaks = 0
        if len(word) > 1 and word[-1] == "." and not _SHORT_FORM.fullmatch(word):
            out += [(word[:-1], a, b - 1), ("|", b - 1, b)]
        else:
            out.append((word, a, b))
    return out


def _names(text: str, start: int, end: int) -> set[tuple[int, int]]:
    """Return where names with capitals stand, whole and cut at "and" and commas."""
    runs: list[list[tuple[int, int] | None]] = [[]]
    current: tuple[int, int] | None = None
    for word, a, b in _words(text, start, end):
        low = word.lower()
        plain = low in _HARD or low in _SOFT or low in _GLUE
        if not plain and (word[0].isupper() or word[0].isdigit() or word[0] == "["):
            current = (current[0], b) if current else (a, b)
            continue
        if low in _GLUE or word == "/":
            continue  # stays open, and the end moves only when a capital follows
        if current:
            runs[-1].append(current)
            current = None
        if low in _SOFT:
            runs[-1].append(None)
        else:
            runs.append([])
    if current:
        runs[-1].append(current)
    out: set[tuple[int, int]] = set()
    for run in runs:
        parts = [part for part in run if part]
        for i, first in enumerate(parts):
            for last in parts[i : i + 4]:
                if last[1] - first[0] <= 160:
                    out.add((first[0], last[1]))
    return out


def _subjects(text: str) -> tuple[Counter[str], dict[str, tuple[int, int]]]:
    """Count who "shall", "must" or "agrees" to do something."""
    counts: Counter[str] = Counter()
    first: dict[str, tuple[int, int]] = {}
    for pattern in _SUBJECTS:
        for match in pattern.finditer(text):
            words = match[1].split()
            for size in range(1, min(3, len(words)) + 1) if len(words) > 1 else (1,):
                said = " ".join(words[-size:])
                key = key_of(said)
                if (
                    not key
                    or said.split()[0].lower() in _NOT_A_ROLE
                    or (len(words) > 1 and words[-1].lower() in _NOT_A_ROLE)
                ):
                    continue
                counts[key] += 1
                end = match.end(1)
                span = match.span(1) if said == match[1] else (end - len(said), end)
                first.setdefault(key, span)
    return counts, first


def _gather(
    text: str, drafts: list[Draft], subjects: Counter[str], first: dict[str, tuple[int, int]]
) -> tuple[dict[str, list[tuple[int, int]]], dict[str, Draft]]:
    length = len(text)
    head = min(_HEAD, length)
    tail = max(head, length - _TAIL)
    spans = _names(text, 0, head)
    if tail < length:
        spans |= _names(text, tail, length)
    places: dict[str, list[tuple[int, int]]] = {}
    for start, stop in sorted(spans):
        end = stop
        if text[end - 2 : end] in {"'s", "’s", "'S", "’S"}:
            end -= 2
        elif text[end - 1] in "'’-/":
            end -= 1
        places.setdefault(key_of(text[start:end]), []).append((start, end))
    for key, count in subjects.items():
        span = first[key]
        if key not in places and (
            count >= 2 or (length < 4000 and span[0] < _HEAD) or is_role(text[slice(*span)])
        ):
            places[key] = [span]
    for match in _BLANK.finditer(text, 0, head):
        places.setdefault(key_of(match[0]), []).append(match.span())
    for match in _LABEL.finditer(text, 0, head):
        group = 1 if match[1] else 2
        key = key_of(match[group])
        if key and key not in places and (is_role(match[group]) or subjects[key]):
            places[key] = [match.span(group)]
    ruled: dict[str, Draft] = {}
    for draft in drafts:
        said = draft.name or next((a.text for a in draft.aliases), None)
        if key := key_of(said):
            ruled[key] = draft
            places.setdefault(key, [(draft.start, draft.end)])
    return places, ruled


def _label_at(text: str, end: int) -> tuple[str, tuple[int, int]] | None:
    """Return the short name in brackets behind a name."""
    after = text[end : end + 160].lstrip(" ,\n")
    match = _LABEL.match(after)
    if match:
        start = end + text[end : end + 160].index(after)
    else:
        match, start = _LABEL.search(text[end : end + 220]), end
    if not match or "." in text[end : end + max(1, match.start())]:
        return None
    group = 1 if match[1] else 2
    return match[group] or "", (start + match.start(group), start + match.end(group))


def _describe(
    text: str,
    low: str,
    spans: list[tuple[int, int]],
    candidate: Candidate,
    subjects: Counter[str],
    total: int,
    drafts: list[Draft],
    ruled: dict[str, Draft],
    also: set[str],
) -> None:
    before: Counter[str] = Counter()
    after: Counter[str] = Counter()
    for start, end in spans[:8]:
        left, right = text[max(0, start - 40) : start], text[end : end + 140]
        for name, pattern in _BEFORE.items():
            before[name] += bool(pattern.search(left))
        for name, pattern in _AFTER.items():
            after[name] += bool(pattern.match(right))
        if not candidate.label and (after["label"] or after["acro"]):
            found = _label_at(text, end)
            if found:
                candidate.label, candidate.label_span = found
    name, start, key, label = candidate.name, candidate.start, candidate.key, candidate.label
    words = re.findall(r"[A-Za-z]+", name.lower())
    sentence = text[max(0, start - 400) : start]
    sentence = sentence[max(sentence.rfind(". "), sentence.rfind("\n\n")) + 1 :]
    opens = [m.start() for m in re.finditer(r"(?i)\b(?:between|among|amongst|by and)\b", sentence)]
    length = len(text)
    tail = max(min(_HEAD, length), length - _TAIL)
    by_label = subjects[key_of(label)] if key_of(label) else -1
    figures: dict[str, float] = {
        "pos": start,
        "rpos": start / length,
        "len": len(words),
        "chars": len(name),
        "cnt": len(spans),
        "low": min(low.count(name.lower()), 50),
        "subj": subjects[key],
        "subjs": subjects[key] / total,
        "lsubj": by_label,
        "lsubjs": by_label / total if by_label >= 0 else -1,
        "caps": name.isupper(),
        "form": has_form(name),
        "org": looks_organisational(name),
        "body": is_body(name),
        "isrole": is_role(name),
        "onlyrole": only_role(name),
        "ph": name[0] in "[<",
        "digit": any(c.isdigit() for c in name),
        "and": " and " in name.lower(),
        "comma": "," in name,
        "the": text[max(0, start - 4) : start].lower() == "the ",
        "lowstart": name[0].islower(),
        "haslab": bool(label),
        "labrole": is_role(label) if label else False,
        "btw": len(sentence) - opens[-1] if opens else 999,
        "title": "\n" in text[max(0, start - 3) : start] and start < 1500,
        "insig": any(tail <= a < length for a, _ in spans)
        if tail < length
        else start > length * 0.8,
        "length": length,
        "rule": key in ruled,
        "ralias": key in also,
        "nrule": len(drafts),
        "nintro": sum(d.source == "introduction" for d in drafts),
        "nform": sum(bool(d.name) and has_form(d.name or "") for d in drafts),
        "nunnamed": sum(not d.name for d in drafts),
        "ntot": total,
    }
    figures |= {f"l_{name}": before[name] for name in _BEFORE}
    figures |= {f"r_{name}": after[name] for name in _AFTER}
    for kind, known in _KINDS.items():
        figures[f"k_{kind}"] = sum(w in known for w in words)
        figures[f"f_{kind}"] = words[0] in known
        figures[f"z_{kind}"] = words[-1] in known
    candidate.figures = figures


def _in_lists(text: str, candidates: list[Candidate]) -> None:
    """Add how each name stands in a list of names."""
    marks: dict[str, str | None] = {}
    for c in candidates:
        lead = text[text.rfind("\n", 0, c.start) + 1 : c.start].strip()
        marks[c.key] = re.sub(r"[\dA-Za-z]+", "1", lead)[:4] if len(lead) < 6 else None
    lines = [(c.start, marks[c.key]) for c in candidates if marks[c.key] is not None]
    for c in candidates:
        mark = marks[c.key]
        near = {at for at, m in lines if m == mark and abs(at - c.start) < 900}
        before = text[max(0, c.start - 700) : c.start]
        opens = [m.end() for m in re.finditer(r"(?i)\b(?:between|among|amongst)\b", before)]
        since = before[opens[-1] :] if opens else ""
        joins = re.findall(r",|;|\band\b|\(\d\)|•|\n\s*\n", since)
        follows = re.search(r"\band\b|&|AND", text[c.end : c.end + 300])
        c.figures |= {
            "lnear": len(near) if mark is not None else 0,
            "lmark": bool(mark),
            "seps": len(joins) if opens else -1,
            "segstop": len(re.findall(r"\.\s+[A-Z]", since)) if opens else -1,
            "andnext": follows.start() if follows else 300,
        }


def _among_others(candidates: list[Candidate]) -> None:
    """Add how each name stands to the names around it."""
    keys = sorted({c.key for c in candidates})
    labels = {c.label_key for c in candidates if c.label_key}
    forms = sum(bool(c.figures["form"]) for c in candidates if c.start < 3000)
    ordered = sorted(candidates, key=lambda c: (c.start, -c.end))
    for i, c in enumerate(ordered):
        around = [d for d in ordered[max(0, i - 25) : i + 25] if d is not c]
        over = [d for d in around if d.start <= c.start and d.end >= c.end]
        under = [d for d in around if d.start >= c.start and d.end <= c.end]
        c.figures |= {
            "docforms": forms,
            "hform": bool(c.figures["form"]) and c.start < 3000,
            "nsup": len(over),
            "nsub": len(under),
            "islab": c.key in labels,
            "supcnt": max((d.figures["cnt"] for d in over), default=0),
            "subcnt": max((d.figures["cnt"] for d in under), default=0),
            "suprule": any(d.figures["rule"] for d in over),
            "subrule": any(d.figures["rule"] for d in under),
            "samestart": sum(d.start == c.start for d in over + under),
            "order": i,
            "ncand": len(ordered),
            "pref": sum(k != c.key and k.startswith(c.key) for k in keys),
            "suff": sum(len(k) > 3 and k != c.key and c.key.startswith(k) for k in keys),
        }


def find_candidates(text: str, drafts: Iterable[Draft]) -> list[Candidate]:
    """Return every name in ``text`` that could be a party, described in figures."""
    drafts = list(drafts)
    subjects, first = _subjects(text[:_FULL])
    places, ruled = _gather(text, drafts, subjects, first)
    total = sum(n for key, n in subjects.items() if is_role(text[slice(*first[key])])) or 1
    low = text[:60_000].lower()
    also = {key_of(a.text) for d in drafts for a in d.aliases if d.name}
    out: list[Candidate] = []
    for key, found in places.items():
        spans = sorted(set(found))
        start, end = spans[0]
        name = re.sub(r"\s+", " ", text[start:end]).strip()
        if not 2 <= len(key) <= 150 or not re.search(r"[A-Za-z]", name):
            continue
        candidate = Candidate(key, name, start, end, "", None, len(spans), draft=ruled.get(key))
        _describe(text, low, spans, candidate, subjects, total, drafts, ruled, also)
        out.append(candidate)
    _in_lists(text, out)
    _among_others(out)
    return out
