# SPDX-License-Identifier: MIT
"""Match a repair or a claim to an express warranty on the same product."""

from __future__ import annotations

import re
from typing import Final

from .facts import Range

_PRODUCT: Final = r"(?:the\s+)?(?P<item>[\w-]+(?:\s+[\w-]+){0,3}?)"
_WARRANTED: Final = re.compile(
    rf"\b(?:warrants?|guarantees?)\s+(?:that\s+)?{_PRODUCT}\s+"
    r"(?:(?:will|shall|must|to)\s+be|is|are)\s+free\s+(?:of|from)\s+"
    r"(?:all\s+|any\s+)?defects?\b",
    re.I,
)
_INDEMNIFY: Final = re.compile(
    r"\b(?:(?:shall|will|must|agrees?\s+to)\s+(?:defend(?:,\s*|\s+and\s+))?"
    r"indemnify|indemnifies)\b",
    re.I,
)
_DEFECT: Final = re.compile(
    r"\b(?:caused\s+by|arising\s+(?:from|out\s+of)|resulting\s+from|due\s+to)\s+"
    rf"(?:(?:a|any|the)\s+)?defects?\s+in\s+{_PRODUCT}(?=\s*[,.;)]|\s*$)",
    re.I,
)
_QUALIFIED: Final = re.compile(
    r"\b(?:not|never|unless|except|excluding|subject\s+to|provided\s+that|other\s+than"
    r"|save\s+for|where|neither|no|may|notwithstanding)\b|n['\u2019]t\b",
    re.I,
)
_DENIED: Final = re.compile(
    r"(?:\b(?:not|no|never|without|cannot)|n['\u2019]t)\s+"
    r"(?:(?:be|any|to|obliged|required|responsible|for)\s+){0,4}"
    r"(?:warrant|guarantee|free|replac|repair|correct|remed|refund|credit|re-?perform)",
    re.I,
)
_REPAIRED: Final = re.compile(
    rf"\bdefects?\s+in\s+{_PRODUCT}(?=\s*[,.;)]|\s*$|\s+(?:within|by|must|shall|will)\b)",
    re.I,
)


def _item(match: re.Match[str]) -> str:
    return " ".join(match["item"].casefold().split())


def warranted(said: str) -> str | None:
    """Find what a party expressly warrants to be free of defects."""
    match = _WARRANTED.search(said)
    return _item(match) if match and not _QUALIFIED.search(said) else None


def claim(said: str) -> tuple[str, Range] | None:
    """Return the subject and trigger of an indemnity for harm caused by a defect."""
    grant = _INDEMNIFY.search(said)
    return harm(said, grant.end()) if grant else None


def harm(said: str, after: int) -> tuple[str, Range] | None:
    """Identify the product blamed for harm after an explicit promise of indemnity."""
    if _QUALIFIED.search(said):
        return None
    cause = _DEFECT.search(said, after)
    if not cause:
        return None
    item = _item(cause)
    if item in {"it", "them", "this", "that", "these", "those"}:
        return None
    return item, cause.span()


def compatible(warranty: str, remedy: str) -> bool:
    """Reject a denial or a repair expressly concerning another product."""
    if _DENIED.search(warranty) or _DENIED.search(remedy):
        return False
    repair = _REPAIRED.search(remedy)
    return not repair or warranted(warranty) == _item(repair)
