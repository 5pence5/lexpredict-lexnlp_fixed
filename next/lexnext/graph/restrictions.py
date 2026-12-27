# SPDX-License-Identifier: MIT
"""Explicit qualifications immediately following a prohibition."""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Final

from .model import ContractGraph, Node
from .timing import read_date

_EXCLUSION: Final = re.compile(
    r"\b(?:(?:is|are)\s+not|(?:does|do|shall|will)\s+not\s+constitute)\s+"
    r"(?:an?\s+)?(?:breach|violation)\s+of\s+(?:this|the\s+(?:above|foregoing))\s+"
    r"(?:restriction|prohibition|covenant|ban)[.;]?\s*$",
    re.I,
)
_BEFORE: Final = re.compile(r"\b(?:before|until|prior\s+to)\s+$", re.I)
_PRICE: Final = re.compile(
    r"\b(?:increase|raise)\s+(?:(?:the|its|our|agreed|unit|base|service|monthly|annual)\s+){0,3}"
    r"(?:price|rate|fee|charge)(s?)\b",
    re.I,
)
_LATER: Final = re.compile(
    r"^\s*(?:after|following|from)\s+(?:that|such)\s+date\s*,?\s+"
    r"(?:[\w&.-]+\s+){1,6}?(?:may|can|is\s+entitled\s+to)\s+"
    r"(?:increase|raise)\s+(it|them)\b",
    re.I,
)


def _next(graph: ContractGraph, first: Node, second: Node) -> bool:
    """Accept a sentence or semicolon boundary in one clause, with no intervening words."""
    a, b = first.spans[0], second.spans[0]
    if a.doc != b.doc or not 0 <= b.start - a.end <= 16:
        return False
    if first.attrs.get("joined") or second.attrs.get("joined"):
        return False
    text = graph.documents[a.doc]
    gap = text[a.end : b.start]
    if gap.count("\n") > 1 or (gap.strip() or text[a.end - 1]) not in {".", ";"}:
        return False
    return graph.clause_of(first.id) == graph.clause_of(second.id)


def _change_after(graph: ContractGraph, first: Node, second: Node) -> bool:
    """Check that a dated freeze and a later increase refer to the same price or prices."""
    if not (later := _LATER.match(graph.quote(second.spans[0]))):
        return False
    if not (price := _PRICE.search(first.label)):
        return False
    if bool(price[1]) != (later[1].lower() == "them"):
        return False
    source = graph.quote(first.spans[0])
    dated = read_date(source)
    if not dated:
        return False
    start, end = dated[1]
    return bool(_BEFORE.search(source[:start]) and not source[end:].strip(" .;"))


def qualifications(graph: ContractGraph) -> dict[str, tuple[str, str]]:
    """Map one ban to the next duty only when the latter expressly refers back."""
    ordered = sorted(graph.nodes("duty"), key=lambda n: (n.spans[0], n.id))
    out: dict[str, tuple[str, str]] = {}
    for ban, other in pairwise(ordered):
        if ban.attrs["kind"] != "prohibition" or other.attrs["kind"] not in {
            "exemption",
            "permission",
            "right",
        }:
            continue
        if not _next(graph, ban, other):
            continue
        bound = {e.target for e in graph.out(ban.id, "bound")}
        who = {e.target for e in graph.out(other.id, "bound")}
        if not bound or (who and who != bound):
            continue
        if other.attrs["kind"] == "exemption":
            if not who and other.attrs.get("bearer"):
                continue
            if _EXCLUSION.search(graph.quote(other.spans[0])):
                out[ban.id] = other.id, "Read this exception with the preceding restriction."
        elif who and _change_after(graph, ban, other):
            out[ban.id] = other.id, "Read this permission with the preceding price restriction."
    return out
