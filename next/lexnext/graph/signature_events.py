# SPDX-License-Identifier: MIT
"""Recognise the document signed or executed in an action or its trigger."""

from __future__ import annotations

import re
from typing import Final

# In "sign the contract amendment" the amendment is the object. A new
# clause or a modifier can follow it, but not a further unrecognised noun.
_LABEL: Final = (
    r"(?>(?:[ivxl]{2,8}|[a-z](?:-?[0-9]+)?|[0-9]+(?:\.[0-9]+)*[a-z]?)"
    r"(?:\s*\([a-z0-9]{1,4}\)){0,3})"
)
_DOCUMENT: Final = re.compile(
    r"\s+(?:(?:the|this|that|an?)\s+)?"
    r"(?:(?:agreement|contract)\b|(?:(?:agreement|contract)\s+)?"
    r"(?P<attachment>annex|amendment|addendum|schedule)\b"
    r"(?:\s+(?:(?:no\.?|number)\s+|#\s*)?"
    rf"(?P<id>{_LABEL}))?)"
    r"(?=\s*(?:$|[.,;:?!()])|\s+(?:and|or|with|without|on|by|before|after|within|under|in|at|"
    r"for|to|if|unless|when|upon|as|no|immediately|alone|promptly|following|today|now|"
    r"using|electronically)\b)",
    re.I,
)
_JOIN: Final = re.compile(
    r"\s*+(?:(?:,\s*+)?(?P<word>and(?:/or)?|or)\b(?:\s+(?:signs?|executes?))?|(?P<comma>,))",
    re.I,
)
_ANOTHER: Final = re.compile(
    rf"\s+{_LABEL}(?=\s*(?:$|[.,;:?!()])|\s+(?:and|or|before|by|after|within)\b)", re.I
)
_MODAL: Final = r"(?:shall|must|may|can|could|will|should)"
_UNDONE: Final = (
    r"(?:(?:(?:has|have|had)\s+)?(?:fails?|failed|failure|refuses?|refused)\s+to|"
    r"(?:do|does|did|will)(?:\s+not|n['\u2019]t)|cannot|never)"
)
_HOW: Final = r"(?:(?:also|promptly|immediately|jointly|electronically)\s+){0,2}"
# “Sign and return the agreement” commands signing. “Send the signed
# agreement” can be done without ever signing it.
_ACT: Final = rf"{_HOW}(?:signs?|executes?)\b(?:\s+and\s+(?:returns?|delivers?|sends?)\b)?"
_SIGNED: Final = rf"{_HOW}(?:signed|executed)\b(?:\s+and\s+(?:returned|delivered|sent)\b)?"
_MISSED: Final = re.compile(
    rf"\b(?:{_UNDONE}\s+{_ACT}|(?:has|have|had)(?:\s+not|n['\u2019]t)\s+{_SIGNED})", re.I
)
_SIGN: Final = re.compile(rf"\b(?:{_ACT}|(?:has|have|had)(?:\s+not)?\s+{_SIGNED})", re.I)
_DONE: Final = re.compile(rf"{_ACT}|(?:(?:has|have|had)\s+)?{_SIGNED}", re.I)
_DIRECT: Final = re.compile(
    rf"^\W*(?:(?:{_MODAL}|not|(?:is|are)\s+(?:required|entitled|obliged)\s+to)\s+){{0,2}}{_ACT}",
    re.I,
)
_CONTEXT: Final = re.compile(
    rf"\b(?:{_MODAL}(?:\s+(?:(?:the\s+)?it|I|we|they|you))?(?:\s+not)?|"
    rf"(?:agrees?|required|obliged|entitled)\s+to|{_UNDONE})\s+{_ACT}",
    re.I,
)


def document_at(text: str, pos: int) -> str | None:
    """Read the document immediately after a signing verb ending at pos."""
    if not (item := _DOCUMENT.match(text, pos)):
        return None
    name = (item["attachment"] or "contract").lower()
    label = "".join(item["id"].split()).lower() if item["id"] else ""
    return f"{name}:{label}" if label else name


def _document(text: str, verb: re.Match[str] | None) -> str | None:
    return document_at(text, verb.end()) if verb else None


def single_action(text: str, start: int, end: int, document: str) -> bool:
    """Require the same single document in the action span and its source."""
    action = text[start:end]
    verb = _DIRECT.match(action)
    return bool(
        verb
        and document_at(action, verb.end()) == document == document_at(text, start + verb.end())
        and not several(text, start, end)
    )


def direct(text: str) -> str | None:
    """Identify the signed document in an action stripped of its actor.

    Both “contract” and “agreement” yield “contract”. An explicit identifier
    stays with an attachment, as in “annex:a” and “schedule:2.1”.
    """
    return _document(text, _DIRECT.match(text))


def requested(text: str) -> str | None:
    """Recognise an express request or omission, after masking party names."""
    return direct(text) or _document(text, _CONTEXT.search(text))


def several(text: str, start: int = 0, end: int | None = None, *, allow_pair: bool = False) -> bool:
    """Detect competing readings of the document after a single signing request.

    A tagged span can stop at "sign Annex A" in "sign Annex A or B".
    Allow the list to continue past its end, but never start a new
    signing request in the following text. For a direct duty to sign
    both A and B, A is mandatory. It need not be enough for a remedy.
    """
    for verb in _SIGN.finditer(text, start, len(text) if end is None else end):
        item = _DOCUMENT.match(text, verb.end())
        # A shortened "Schedule 2.1" can look like a different document.
        if (
            end is not None
            and (seen := _DOCUMENT.match(text, verb.end(), end))
            and (not item or item.end() != seen.end())
        ):
            return True
        if not item or not (join := _JOIN.match(text, item.end())):
            continue
        other = _DOCUMENT.match(text, join.end())
        if not other and item["id"]:
            other = _ANOTHER.match(text, join.end())
        if not other:
            continue
        # A comma can simply introduce the consequence of a failure.
        # Only count it as a list separator in "Annex A, B and C".
        more = _JOIN.match(text, other.end())
        if join["comma"] and not more:
            continue
        if allow_pair and not more and join["word"].lower() == "and":
            continue
        return True
    return False


def signed_attachment(text: str, pos: int) -> bool:
    """Check whether the named attachment at this offset is being signed."""
    for verb in _SIGN.finditer(text, 0, pos):
        item = _DOCUMENT.match(text, verb.end())
        if item and item.start("attachment") == pos and item["id"]:
            return True
    return False


def omission(text: str) -> re.Match[str] | None:
    """Locate a failure to sign, including a reported or nested one."""
    return _MISSED.search(text)


def failed(text: str) -> bool:
    """Detect even a nested failure to sign, including an unknown document."""
    return bool(omission(text))


def actor(text: str, known: str) -> re.Match[str] | None:
    """Find a leading actor using the caller's escaped party alternatives."""
    return re.match(
        rf"^\s*(?:(?:if|when|unless)\s+)?(?:the\s+)?"
        rf"(?P<name>{known or r'(?!)'}|I|we|it|they|you)\s+",
        text,
        re.I,
    )


def event(text: str, known: str, *, missed: bool | None = None) -> str | None:
    """Recognise the actor's own signing event or omission.

    Pass an escaped alternation of known party names with longer names first.
    Setting `missed` limits the search to a failure (True) or performance (False).
    """
    lower = text.lower()
    if "sign" not in lower and "execut" not in lower:
        return None
    signer = actor(text, known)
    if not signer:
        return None
    if missed is not False and (verb := _MISSED.match(text, signer.end())):
        return _document(text, verb)
    return None if missed else _document(text, _DONE.match(text, signer.end()))
