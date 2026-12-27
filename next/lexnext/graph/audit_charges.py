# SPDX-License-Identifier: MIT
"""Keep an audit finding with the payment audited and preserve any threshold."""

from __future__ import annotations

import re
from typing import Final

from .facts import Norm, Range
from .who import Parties

_DEBT: Final = r"(?P<debt>(?:[\w-]+\s+){0,3}?(?:fees?|royalt(?:y|ies)|commissions?|premiums?))\b"
FINDING: Final = re.compile(
    r"\s*(?:if|when|where|in\s+the\s+event\s+that)\s+(?:(?:any|the|an|such)\s+){0,2}"
    r"(?:financial\s+)?audit\s+(?:reveals?|shows?|finds?|establishes?|determines?)\s+that\s+"
    r"(?P<payer>[\w-]+(?:\s+[\w-]+){0,4}?)\s+(?:(?:has|have|had)\s+)?"
    r"(?P<negative>(?:not|never)\s+)?under-?paid\s+(?:(?:an?|the|its|any)\s+)?"
    rf"{_DEBT}",
    re.I,
)
_THRESHOLD: Final = re.compile(
    r"\s+(?:by|to\s+the\s+(?:value|amount)\s+of)\s+"
    r"(?:(?:more\s+than|at\s+least|over)\s+)?"
    r"(?:[$£€]\s*\d[\d,.]*|(?:\w+\s+)?\(?\d+(?:\.\d+)?\)?\s*(?:%|percent|dollars?|pounds?|euros?))"
    r"(?:\s+or\s+more)?(?:\s+of\s+(?:the\s+)?(?:total\s+)?(?:amount\s+of\s+)?(?:fees|payments))?"
    r"(?:\s+for\s+the\s+(?:audit\s+period|period\s+covered\s+by\s+the\s+audit))?",
    re.I,
)
_LIMIT: Final = re.compile(
    r"\b(?:not|never|no|except|unless|without|other|another|different|separate|waiv\w*)\b", re.I
)
_COST: Final = re.compile(
    r"\s*(?:pay|bear|cover)\s+(?:(?:all|the|reasonable)\s+){0,3}"
    r"(?:audit\s+(?:expenses|costs?)|(?:expenses|costs?)\s+of\s+(?:(?:the|such)\s+)?audit)\b",
    re.I,
)
_PAY: Final = re.compile(r"\s*pay\s+(?:to\s+)?(?:the\s+)?", re.I)
_SHORTFALL: Final = re.compile(
    r"\b(?:(?:the|any|all|such|full|value\s+of|amount\s+of)\s+){0,5}"
    rf"\b(?:under-?paid\s+{_DEBT}|under-?payment|shortfall|deficienc(?:y|ies))\b",
    re.I,
)
_ARTICLE: Final = re.compile(r"\s*(?:(?:the|an?|its|each|all)\s+)?", re.I)
_SHARE: Final = re.compile(
    r"\s*(?:a|its|the)\s+(?:share|percentage)\s+of\s+(?:(?:its|the)\s+)?"
    r"(?:(?:net|gross)\s+)?revenues?\b",
    re.I,
)


def follows(text: str, norm: Norm, finding: re.Match[str]) -> bool:
    """Require an affirmative finding with no other qualification than a threshold."""
    place = norm.conditions[0]
    if (
        finding["negative"]
        or norm.kind != "obligation"
        or not norm.action
        or norm.exceptions
        or not (norm.start <= place[0] and place[1] <= norm.action[0])
        or _LIMIT.search(text, *norm.range)
    ):
        return False
    tail = text[finding.end() : place[1]].rstrip(",.; \t\r\n")
    return not tail or bool(_THRESHOLD.fullmatch(tail))


def _payee(text: str, action: Range, parties: Parties) -> tuple[str | None, int]:
    """Read a recipient immediately after 'pay' or 'pay to'."""
    if not (pay := _PAY.match(text, *action)):
        return None, action[0]
    line = text.find("\n", pay.end(), action[1])
    names = parties.named_in(pay.end(), line if line >= 0 else action[1])
    if names and names[0][0] == pay.end():
        return names[0][2], names[0][1]
    return None, pay.end()


def adjustment(text: str, remedy: Norm, source: Norm, parties: Parties) -> bool:
    """Require audit costs or an express correction without a conflicting payee."""
    if not remedy.action or not source.action:
        return False
    if _COST.match(text, *remedy.action):
        return True
    recipient, start = _payee(text, remedy.action, parties)
    correction = _SHORTFALL.search(text, start, remedy.action[1])
    return bool(
        start > remedy.action[0]
        and correction
        and not text[start : correction.start()].strip()
        and not text[correction.end() : remedy.action[1]].strip(" \n\r\t,.;")
        and (not correction["debt"] or same_sum(text, source, parties, correction["debt"]))
        and (not recipient or _payee(text, source.action, parties)[0] == recipient)
    )


def _singular(word: str) -> str:
    return "royalty" if word == "royalties" else word.removesuffix("s")


def same_sum(text: str, source: Norm, parties: Parties, debt: str) -> bool:
    """Match the fee being paid, excluding a deposit merely measured by that fee."""
    action = source.action
    if not action or _LIMIT.search(text, *source.range):
        return False
    _, start = _payee(text, action, parties)
    article = _ARTICLE.match(text, start, action[1])
    if start == action[0] or not article:
        return False
    name = debt.lower().split()
    words = re.findall(r"[\w-]+", text[article.end() : action[1]].lower())
    if len(words) > len(name) and words[len(name)] in {"deposit", "schedule", "account"}:
        return False
    words = words[: len(name)]
    return bool(words and words[:-1] == name[:-1] and _singular(words[-1]) == _singular(name[-1]))


def same_recipient(text: str, source: Norm, remedy: Norm, payment: Norm, parties: Parties) -> bool:
    """Check that a revenue share and a correction name the same recipient."""
    if (
        not source.action
        or not remedy.action
        or not payment.action
        or _LIMIT.search(text, *source.range)
        or (payment != remedy and not _COST.match(text, *remedy.action))
    ):
        return False
    recipient, start = _payee(text, source.action, parties)
    other, after = _payee(text, payment.action, parties)
    return bool(
        recipient
        and other == recipient
        and _SHARE.match(text, start, source.action[1])
        and _SHORTFALL.search(text, after, payment.action[1])
    )
