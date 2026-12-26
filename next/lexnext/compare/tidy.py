"""Recognises differences that only tidy a document up."""

from __future__ import annotations

import re

from lexnext import Span

_LABEL = re.compile(
    r"(?i)^(?:article|section|clause)\s+(?:\d+(?:\.\d+)*|[ivx]+)[.:]?(?=\s|$)\s*"
    r"|^\d+(?:\.\d+)+\.?(?=\s|$)\s*"
    r"|^\(?(?:[A-Z]|[a-z]|\d{1,2}|[ivx]{1,5})[.)](?=\s|$)[\s\-\u2013]*"
)
_FORMAL = re.compile(
    r"(?i)\b(?:whereas|now,? therefore|now|therefore|witnesseth|in witness whereof|aforesaid|"
    r"(?:second |third |fourth |fifth )?amended\s*(?:and|&)\s*restated|agreement|and|the|of|this)\b"
)
_SIGNATURE = re.compile(
    r"(?i)signature page|balance of (?:this )?page|left blank|^\W*in witness whereof"
)
_RESTATES = re.compile(
    r"(?is)^\W*(?:\(?\w{1,3}[.)]\s*)?whereas\b.*\bamend(?:ed)?\s+and\s+restate"
    r"|^\W*[\"\u201c](?:Original|Existing|Prior)\s+(?:\w+\s+)?Agreement[\"\u201d]"
)
_ALIAS = re.compile(
    r"\s*\(?\s*(?:the|each,? an?|an?|collectively,?(?: the)?|together,?(?: the)?)?\s*"
    r"[\"\u201c][A-Z][^\"\u201c\u201d]{1,40}[\"\u201d]?\)?\s*"
)
_POINTER = re.compile(r"(?i)\W*(?:as )?defined (?:below|above|herein)\W*")
_VERSION_LINE = re.compile(
    r"(?i)\s*(?:(?:last\s+)?(?:updated|revised|modified)|version(?:\s+date)?)"
    r"(?:\s+(?:on|as\s+of|dated))?\s*[:\-\u2013\u2014]?\s*"
)
_LOUD = re.compile(
    r"(?i)\b(?:no|not|never|without|shall|must|may|will|only|unless|except|if|waiv\w*|exclusive)\b|[$%\u00a3\u20ac]"
)
# A figure, a date or a company says more than a heading does.
_FACT = re.compile(
    r"\d|\b(?:Ltd|Limited|LLC|L\.L\.C|Inc|plc|PLC|LLP|L\.P|GmbH|Corp|LTD|LIMITED|INC)\b"
)
_STARTS = re.compile(r"(?:^|[\n.;:])[\s]*(?:\(?\w{1,4}[.)]\s*)?$")
_LEAD_IN = re.compile(
    r"(?i)\b(?:follows|following|whereas|terms|conditions|agreement|clauses|items|version):\s*$"
)


def _bare(text: str) -> str:
    return re.sub(r"[\W_]", "", text).lower()


def _core(text: str) -> str:
    """Return a passage without its formal words, spaces and punctuation, but with other signs."""
    return re.sub(r"[\s_.,;:'\"\u2018-\u201d()-]", "", _FORMAL.sub(" ", text)).lower()


def _unlabelled(passage: str, text: str, at: int | None) -> str:
    """Drop the number or letter that a passage starts with as an item of a list."""
    if at is None or not _STARTS.search(text[max(0, at - 60) : at]):
        return passage
    full = passage + text[at + len(passage) : at + len(passage) + 2]
    match = _LABEL.match(full)
    return passage[match.end() :] if match else passage


def item_number(text: str, span: Span) -> bool:
    """Recognise an inline list item before ignoring a change between two numbers."""
    words = text[span.start : span.end]
    if _unlabelled(words, text, span.start):
        return False
    # A decimal count at the start of a sentence or after a colon can also
    # look like a section number. Require evidence of a following item.
    after = text[span.end : span.end + 40]
    before = text[max(0, span.start - 60) : span.start]
    if before.rstrip().endswith(":") and not after.startswith(")") and not _LEAD_IN.search(before):
        return False
    if re.match(r"[.)]\s+\S", after):
        return True
    return "." in words and bool(re.match(r'\s+["“A-Z]', after))


def _misspelt(old: str, new: str, old_text: str, new_text: str) -> bool:
    """Return whether two words are one word, once with a slip or another accepted spelling."""
    a, b = _bare(old), _bare(new)
    if " " in old.strip() or " " in new.strip() or min(len(a), len(b)) < 6:
        return False
    if re.sub(r"(.)\1", r"\1", a) == re.sub(r"(.)\1", r"\1", b):
        return True
    short, long = sorted((a, b), key=len)
    if len(long) - len(short) != 1 or short[:2] != long[:2] or short[-2:] != long[-2:]:
        return False
    slip = any(long[:n] + long[n + 1 :] == short for n in range(len(long)))
    # The slip is a word that the other version does not know, although it knows the right one.
    return slip and (a not in _bare(new_text) or b not in _bare(old_text))


def tidied(
    old: str, new: str, old_text: str, new_text: str, old_at: int | None, new_at: int | None
) -> str | None:
    """Return the name of the rule by which a difference changes nothing, or ``None``.

    ``old_at`` and ``new_at`` say where the passages start in the two texts.
    """
    text, at, only = (new_text, new_at, new) if not old else (old_text, old_at, old)
    if only.strip() == "-" and at is not None and text[at + len(only) :][:1] in "$\u00a3\u20ac":
        return None
    if _core(_unlabelled(old, old_text, old_at)) == _core(_unlabelled(new, new_text, new_at)):
        return "tidy.form"
    if any(_SIGNATURE.search(t) and len(t) < 400 for t in (old, new)) and not (old and new):
        return "tidy.signature"
    if old and new:
        return "tidy.spelling" if _misspelt(old, new, old_text, new_text) else None
    if at is None:
        return None
    if _RESTATES.search(only):
        return "tidy.restated"
    if _ALIAS.fullmatch(only) or _POINTER.fullmatch(only):
        return "tidy.alias"
    before, after = text[max(0, at - 60) : at], text[at + len(only) : at + len(only) + 3]
    words = re.findall(r"[A-Za-z][\w'\u2019\-]*", _LABEL.sub("", only.strip()))
    titled = all(w[0].isupper() or len(w) <= 4 for w in words)
    if (
        0 < len(words) <= 6
        and titled
        and not _LOUD.search(only)
        and not _FACT.search(_LABEL.sub("", only.strip()))
        and _STARTS.search(before)
        and re.match(r"\s*(?:[.:]|\n|$)", after)
    ):
        return "tidy.heading"
    return None


def version_date(text: str, span: Span) -> bool:
    """Recognise a revision stamp on its own line, leaving effective dates alone."""
    start = text.rfind("\n", 0, span.start) + 1
    end = text.find("\n", span.end)
    end = len(text) if end < 0 else end
    return (
        start < 1500
        and end - start <= 70
        and bool(_VERSION_LINE.fullmatch(text, start, span.start))
        and text[span.end : end].strip() in {"", "."}
    )
