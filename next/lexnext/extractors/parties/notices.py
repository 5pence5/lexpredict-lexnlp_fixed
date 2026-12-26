# SPDX-License-Identifier: MIT

"""Reading party addresses from the notices clause."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from lexnext.scanning import may_have_words

from .identity import CompanyNames
from .introduction import Draft, clean
from .legal_forms import strip_form
from .names import longer_name_end
from .places import PLACE
from .records import Alias, Value
from .roles import is_role

_NOTICE = re.compile(
    r"(?i)\bnotices?\b(?:\s*:|[^.]{0,250}?(?:address|writing|written|deliver|sent|mail))"
)
_LEAD = r"(?:if\s+to|to|for|in\s+the\s+case\s+of)\s+"
_SIDE = re.compile(rf"(?i)[ \t]*:[ \t]*(?:{_LEAD})?(?:the\s+)?")
_COPIES = r"cop(?:y|ies)\b(?:\s*\([^()]{0,80}\))?\s+to\b"
_COPY = re.compile(rf"(?i)\b(?:with\s+(?:a\s+)?cop(?:y|ies)\b|{_COPIES}|cc\s*:)")
_COPY_TO = re.compile(rf"(?i)\b(?:{_COPIES}|cc)\s*:?\s*(?:the\s+)?$")
_END = re.compile(
    r"(?i)\s{0,6}(?:\n\s{0,6}\n|\b(?:attn|attention|att|tel|telephone|phone|fax|facsimile|telecopy|telecopier|telex|e-?mail|with\s{1,6}(?:a\s{1,6})?(?:copy|copies)|copy\s{1,6}to|if\s{1,6}to|and\s{1,6}(?:if\s{1,6})?to|to\s{0,6}:|or\s{1,6}to|contact|princip(?:al|le)\s{1,6}contact)\b|;(?!\s{0,6}(?:suite|floor|unit|room|[A-Z][a-z]+,\s[A-Z]{2}\s))|\n\s{0,6}\(?[a-z0-9]{1,3}[).]\s)"
)
_ZIP = re.compile(
    r"\b[A-Z]{2}\.?,?\s+\d{5}(?:-\d{4})?\b|\b\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d[\dA-Z]?\s?\d[A-Z]{2}\b|\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b|"
    + PLACE
)


@dataclass(frozen=True, slots=True)
class _Recipient:
    start: int
    end: int
    parties: frozenset[int]


def _words(name: str) -> tuple[str, ...]:
    return tuple(word.casefold() for word in re.split(r"[\s,]+", name) if word)


def _labels(
    text: str, drafts: list[Draft], shorts: list[list[Alias]]
) -> dict[tuple[str, ...], set[int]]:
    labels: dict[tuple[str, ...], set[int]] = {}
    for i, draft in enumerate(drafts):
        names = [a.text for a in (*draft.aliases, *shorts[i])]
        if draft.name:
            names.extend((draft.name, strip_form(draft.name)))
        for name in names:
            words = _words(name)
            if words and may_have_words(text, words):
                labels.setdefault(words, set()).add(i)
    return labels


def _recipients(
    text: str,
    matches: Iterable[re.Match[str]],
    labels: dict[tuple[str, ...], set[int]],
    companies: CompanyNames,
) -> list[_Recipient]:
    """Keep headings in order, including those that only mark the end of a block."""
    recipients: list[_Recipient] = []
    for match in matches:
        start, end = match.span(1)
        candidates = frozenset(labels.get(_words(match[1]), ()))
        owners = candidates
        if resolved := companies.resolve(text, start, end):
            owners = frozenset(resolved.parties)
            end = resolved.end
        # "If to Alder Holdings LLC" is not addressed to "Alder".
        if (
            end == match.end()
            and text.startswith((" ", "\t"), end)
            and not is_role(match[1])
            and (tail := longer_name_end(text, end, match[1]))
        ):
            owners = frozenset()
            end = tail
        # A heading can give an affiliate as the mailing contact, e.g.
        # "If to Seller:\nBirch Holdings LLC\n...". Keep the stated recipient
        # unless a new heading or intervening text starts a different block.
        if (
            not owners
            and recipients
            and not recipients[-1].parties.isdisjoint(candidates)
            and text[recipients[-1].end : start].strip() == ":"
            and not text[end : end + 8].lstrip(" \t").startswith(":")
        ):
            continue
        if _COPY_TO.search(text, max(match.pos, start - 140), start):
            owners = frozenset()
        recipients.append(_Recipient(start, end, owners))
    return recipients


def _side_by_side(text: str, left: _Recipient, right: _Recipient) -> bool:
    """Two headings on one line may precede interleaved columns of addresses."""
    return (
        left.parties != right.parties
        and "\n" not in text[left.end : right.start]
        and _SIDE.fullmatch(text, left.end, right.start) is not None
        and text[right.end : right.end + 8].lstrip(" \t").startswith(":")
    )


def notice_addresses(text: str, drafts: list[Draft], shorts: list[list[Alias]]) -> dict[int, Value]:
    """Return notice addresses, by position in the list of drafts."""
    out: dict[int, Value] = {}
    cues = [m.start() for m in _NOTICE.finditer(text)]
    if not cues or not (labels := _labels(text, drafts, shorts)):
        return out
    # Read all recipients together so that a blank address cannot take the next one's place.
    alternatives = [r"[\s,]+".join(map(re.escape, words)) for words in labels]
    forms = "|".join(sorted(alternatives, key=len, reverse=True))
    pattern = re.compile(rf"(?i)(?:\b{_LEAD}|[\n:;)]\s*)(?:the\s+)?({forms})(?!\w)")
    companies = CompanyNames(drafts)
    for at in reversed(cues):
        region_end = min(len(text), at + 2600)
        recipients = _recipients(text, pattern.finditer(text, at, region_end), labels, companies)
        ambiguous = {
            item.start
            for left, right in pairwise(recipients)
            if _side_by_side(text, left, right)
            for item in (left, right)
        }
        for i, recipient in enumerate(recipients):
            if not recipient.parties or recipient.start in ambiguous:
                continue
            limit = min(region_end, recipient.end + 420)
            for j in range(i + 1, len(recipients)):
                following = recipients[j]
                if following.start >= limit:
                    break
                # A joint addressee can name a member as the contact.
                if not following.parties or not following.parties <= recipient.parties:
                    limit = following.start
                    break
            if value := _read(text, recipient.end, limit):
                for party in sorted(recipient.parties):
                    out.setdefault(party, value)
        if len(out) == len(drafts):
            break
    return out


def _read(text: str, start: int, end: int) -> Value | None:
    if copy := _COPY.search(text, start, end):
        end = copy.start()
    first = re.compile(
        r"(?:\d{1,6}[A-Z]?(?:-\d+)?,?\s+(?:[A-Z]|\d+(?:st|nd|rd|th))|(?:One|Two|Three|Suite|Room|Unit|Floor|P\.?\s?O\.?\s+Box|Building|c/o)\s+[\w#])"
    ).search(text, start, end)
    if not first or first.start() - start > 220:
        return None
    if re.search(r"(?i)\bif\s+to\b|\bshall\b|days?\b", text[start : first.start()]):
        return None
    stop = _END.search(text, first.start() + 8, end)
    limit = stop.start() if stop else end
    # Lines of an address can be separated by blank lines, so read up to the postcode or country.
    marks = [
        m.end() for m in _ZIP.finditer(text, first.start() + 6, min(limit, first.start() + 220))
    ]
    if not marks:
        return None
    finish = marks[0]
    for mark in marks[1:]:
        if mark - finish <= 16:
            finish = mark
    return Value(clean(text[first.start() : finish]), first.start(), finish, "notices")
