# SPDX-License-Identifier: MIT
"""The rules that decide whether a candidate span is a correct extraction."""

from __future__ import annotations

import re

from common import DATE_RE, InkCounter, parse_date

Span = tuple[int, int]

MIN_CLAUSE_SHARE = 0.5
MIN_VALUE_IOU = 0.5
VALUE_EQUALITY_KINDS = frozenset({"parties", "document_name", "agreement_date", "effective_date"})
DATE_VALUE_KINDS = frozenset({"agreement_date", "effective_date"})

_CORPORATE = re.compile(
    r"(?: (?:inc|incorporated|corp|corporation|co|company|ltd|limited|llc|llp|lp|plc|gmbh|ag|sa|bv|"
    r"na))+$"
)

_NOT_A_PLACE = re.compile(
    r"\b(?:the|this|of|and|in|state|country|province|governing|governed|applicable|laws?|courts?|"
    r"jurisdictions?|agreement|venue|section)\b|[\W\d_]+",
    re.I,
)


def normal_text(text: str, kind: str) -> str:
    """Lower-case letters and digits; for parties, no leading 'the' and no legal suffix."""
    plain = re.sub(r"(?<=\w)\.(?=\w\b)", "", text.lower())  # l.l.c. -> llc
    plain = " ".join(re.sub(r"[\W_]+", " ", plain).split())
    if kind in {"parties", "document_name"}:
        plain = re.sub(r"^(?:the|this|form of) ", "", plain)
    if kind == "parties":
        plain = _CORPORATE.sub("", plain)
    return plain


def _shared(ink: InkCounter, a: Span, b: Span) -> int:
    return ink.count(max(a[0], b[0]), min(a[1], b[1]))


def clause_overlap(ink: InkCounter, a: Span, b: Span) -> bool:
    """Return whether the overlap covers at least half of the shorter span (white space ignored)."""
    if a[1] <= b[0] or b[1] <= a[0]:
        return False
    shorter = min(ink.count(*a), ink.count(*b))
    return shorter > 0 and _shared(ink, a, b) >= MIN_CLAUSE_SHARE * shorter


def value_overlap(ink: InkCounter, a: Span, b: Span) -> bool:
    """Return whether two short spans have a character IoU of at least one half."""
    shared = _shared(ink, a, b)
    return shared > 0 and shared >= MIN_VALUE_IOU * (ink.count(*a) + ink.count(*b) - shared)


def is_value(kind: str, source: str, text: str) -> bool:
    """Return whether a candidate is a short value rather than a whole clause."""
    if kind in VALUE_EQUALITY_KINDS:
        return True
    if source == "model:clause_tfidf":
        return False
    return kind == "governing_law" or (
        kind == "expiration_date" and DATE_RE.fullmatch(text) is not None
    )


def same_value(kind: str, left: str, right: str) -> bool:
    """Return whether two texts give the same value after normalisation."""
    if kind not in VALUE_EQUALITY_KINDS:
        return False
    a, b = normal_text(left, kind), normal_text(right, kind)
    if a and a == b:
        return True
    if kind in DATE_VALUE_KINDS:
        dates = [DATE_RE.findall(left), DATE_RE.findall(right)]
        if len(dates[0]) == len(dates[1]) == 1:
            parsed = parse_date(dates[0][0])
            return parsed is not None and parsed == parse_date(dates[1][0])
    return False


def is_correct(
    ink: InkCounter, text: str, kind: str, source: str, candidate: Span, gold: Span
) -> bool:
    """Apply the clause rule or the value rule, depending on what the candidate is."""
    piece = text[slice(*candidate)]
    if kind == "governing_law" and not _NOT_A_PLACE.sub("", piece):
        return False  # names no place, e.g. a heading "Governing Law" inside the gold span
    if not is_value(kind, source, piece):
        return clause_overlap(ink, candidate, gold)
    if value_overlap(ink, candidate, gold):
        return True
    inside = gold[0] <= candidate[0] and candidate[1] <= gold[1]
    if inside and kind in DATE_VALUE_KINDS | {"governing_law", "expiration_date"}:
        return True
    return same_value(kind, piece, text[slice(*gold)])


def agrees(ink: InkCounter, text: str, kind: str, a: Span, b: Span) -> bool:
    """Return whether two candidates of one kind point at the same thing (uses no gold)."""
    if kind in VALUE_EQUALITY_KINDS:
        return value_overlap(ink, a, b) or same_value(kind, text[slice(*a)], text[slice(*b)])
    return clause_overlap(ink, a, b)
