"""Defined terms and parties, and terms that were only renamed."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from lexnext.compare.hunks import Hunk
from lexnext.compare.lexicon import OPERATORS, PARTY_ROLES
from lexnext.compare.structure import Unit
from lexnext.compare.tokens import Token, stem, term_key

_QUOTED = re.compile(
    r"\((?:[^()\"\u201c\u201d]{0,60}?)[\"\u201c](?P<term>[^\"\u201c\u201d]{2,60}?)[,.]?[\"\u201d]"
    r"(?:[^()\"\u201c]{0,30}?[\"\u201c](?P<also>[^\"\u201c\u201d]{2,60}?)[,.]?[\"\u201d])?[^()]{0,20}\)"
)
_PLAIN = re.compile(r"\((?:the\s+)?(?P<term>[A-Z][\w&\-]+(?: [A-Z][\w&\-]+){0,3})\)(?=[\s.;,]|$)")
_DUTY = r"\s+(?:shall|will|must|may|agrees|warrants|acknowledges|represents)\b"


def defined_terms(text: str, units: Sequence[Unit]) -> set[str]:
    """Return the terms a contract defines, as written."""
    found = {u.defines for u in units if u.defines}
    for m in _QUOTED.finditer(text):
        found.update(t for t in (m["term"], m["also"]) if t)
    head = text[: max(4000, len(text) // 8)]
    found.update(m["term"] for m in _PLAIN.finditer(head) if text.count(m["term"]) >= 2)
    clean = {re.sub(r"^(?:the|a|an)\s+", "", " ".join(t.split())) for t in found}
    return {t for t in clean if t and t[0].isupper() and t.lower() not in {"agreement", "contract"}}


def party_terms(text: str, terms: set[str]) -> set[str]:
    """Return the terms that name somebody who owes or holds something, in lower case."""
    found = {"party"}
    for term in terms:
        words = term.lower().split()
        acts = len(re.findall(rf"(?i:\b{re.escape(term)}){_DUTY}", text))
        name = term_key(term).removeprefix("term:")
        introduced = re.search(
            rf"(?:limited|ltd|llp|plc|inc|corp|gmbh|company number|registered office|incorporated)"
            rf"\b[^\n]{{0,300}}\((?:the )?[\"\u201c]?{re.escape(term.lower())}[\"\u201d]?\)",
            text[:6000].lower(),
        )
        acting = words[-1] in PARTY_ROLES and (acts or len(words) == 1)
        thing = re.search(r"(?i)(agreement|date|term|services?|products?)$", term)
        if introduced or acting or (acts >= 2 and not thing):
            found.add(name)
    for role in PARTY_ROLES:
        if re.search(rf"\b(?:{role.capitalize()}|{role.upper()}){_DUTY}", text):
            found.add(stem(role))
    return found


def renames(
    pairs: Sequence[tuple[Sequence[Token], Sequence[Token]]],
    old_all: Counter[str],
    new_all: Counter[str],
    old_terms: set[str],
    new_terms: set[str],
) -> dict[str, str]:
    """Return new term keys that stand in for an old term everywhere, and that old key.

    ``old_terms`` and ``new_terms`` hold token keys. A term counts as renamed
    only if the old one is gone, the new one is new, and they fill the same places.
    """
    gone = {k for k in old_terms if old_all[k] >= 2 and not new_all[k]}
    fresh = {k for k in new_terms if new_all[k] >= 2 and not old_all[k]}
    votes: Counter[tuple[str, str]] = Counter()
    for old, new in pairs:
        _vote(old, new, gone, fresh, votes)
    result: dict[str, str] = {}
    used: set[str] = set()
    for (a, b), count in votes.most_common():
        expected = min(old_all[a], new_all[b])
        close = 0.4 * old_all[a] <= new_all[b] <= 2.5 * old_all[a]
        if a in used or b in result or not close:
            continue
        if count >= 2 and count >= 0.3 * expected:
            result[b] = a
            used.add(a)
    return result


def word_renames(
    hunks: Sequence[Hunk], old_all: Counter[str], new_all: Counter[str]
) -> dict[str, str]:
    """Return words that replaced another word everywhere, such as "Blended" for "Finished".

    This finds renamed terms that were never formally defined. It needs three
    replacements, and no trace of the old word in the new text or the reverse.
    """
    votes: Counter[tuple[str, str]] = Counter()
    for hunk in hunks:
        a, b = hunk.before, hunk.after
        if len(a) == len(b) == 1 and a[0].kind in _NAMES and b[0].kind in _NAMES:
            votes[a[0].key, b[0].key] += 1
    return {
        b: a
        for (a, b), count in votes.items()
        if count >= 3
        and not new_all[a]
        and not old_all[b]
        and count >= 0.6 * old_all[a]
        and not (a in OPERATORS or b in OPERATORS)
    }


_NAMES = frozenset({"word", "term"})


def _vote(
    old: Sequence[Token],
    new: Sequence[Token],
    gone: set[str],
    fresh: set[str],
    votes: Counter[tuple[str, str]],
) -> None:
    """Count places where a vanished and a new term sit between the same neighbours."""

    def places(tokens: Sequence[Token], wanted: set[str]) -> dict[tuple[str, str], list[str]]:
        found: dict[tuple[str, str], list[str]] = {}
        keys = ["^", *(t.key for t in tokens), "$"]
        for n, key in enumerate(keys[1:-1], 1):
            if key in wanted:
                found.setdefault((keys[n - 1], ""), []).append(key)
                found.setdefault(("", keys[n + 1]), []).append(key)
        return found

    before, after = places(old, gone), places(new, fresh)
    seen: Counter[tuple[str, str]] = Counter()
    for spot, olds in before.items():
        for a, b in zip(olds, after.get(spot, ()), strict=False):
            seen[a, b] += 1
    votes.update({pair: (count + 1) // 2 for pair, count in seen.items()})
