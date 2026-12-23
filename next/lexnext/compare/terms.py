"""Defined terms and parties, and terms that were only renamed."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace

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


type Phrase = tuple[str, ...]


def phrase_renames(
    hunks: Sequence[Hunk], old_side: Iterable[Sequence[Token]], new_side: Iterable[Sequence[Token]]
) -> dict[Phrase, Phrase]:
    """Return phrases that replaced another everywhere, new to old.

    This finds renamed terms that no rule for defined terms sees, such as
    "Hosted Site" for "Customer Site". The old phrase must be gone from the new
    text, and the new one absent from the old text, apart from a rare slip.
    """
    votes: Counter[tuple[Phrase, Phrase]] = Counter()
    for hunk in hunks:
        a, b = hunk.before, hunk.after
        named = all(t.kind in _NAMES for t in (*a, *b))
        if not (0 < len(a) <= 3 and 0 < len(b) <= 3 and named and _capital(a) and _capital(b)):
            continue
        x: Phrase = tuple(t.key for t in a)
        y: Phrase = tuple(t.key for t in b)
        votes[x, y] += 1
        if hunk.i2 < len(hunk.old) and _capital(hunk.old[hunk.i2 : hunk.i2 + 1]):
            after = hunk.old[hunk.i2].key
            votes[(*x, after), (*y, after)] += 1
        if hunk.i1 and _capital(hunk.old[hunk.i1 - 1 : hunk.i1]):
            before = hunk.old[hunk.i1 - 1].key
            votes[(before, *x), (before, *y)] += 1
    likely = {pair: n for pair, n in votes.items() if n >= 2}
    if not likely:
        return {}
    old_counts = _phrase_counts(old_side, {p for pair in likely for p in pair})
    new_counts = _phrase_counts(new_side, {p for pair in likely for p in pair})
    found: dict[Phrase, Phrase] = {}
    for (gone, came), n in sorted(likely.items(), key=lambda v: (len(v[0][0]), -v[1])):
        slips = 0.1 * n
        if new_counts[gone] > slips or old_counts[came] > slips or n < 0.5 * old_counts[gone]:
            continue
        if set(OPERATORS) & {*gone, *came} or came in found or gone in found.values():
            continue
        if not any(_holds(came, known) for known in found):
            found[came] = gone
    return found


_NAMES = frozenset({"word", "term"})


def _capital(tokens: Sequence[Token]) -> bool:
    return bool(tokens) and all(t.capital for t in tokens)


def _holds(phrase: Phrase, part: Phrase) -> bool:
    return any(phrase[n : n + len(part)] == part for n in range(len(phrase) - len(part) + 1))


def _phrase_counts(side: Iterable[Sequence[Token]], wanted: set[Phrase]) -> Counter[Phrase]:
    sizes = {len(p) for p in wanted}
    found: Counter[Phrase] = Counter()
    for tokens in side:
        keys = tuple(t.key for t in tokens)
        for size in sizes:
            for n in range(len(keys) - size + 1):
                if keys[n : n + size] in wanted and _capital(tokens[n : n + size]):
                    found[keys[n : n + size]] += 1
    return found


def apply_phrases(tokens: Sequence[Token], table: dict[Phrase, Phrase]) -> list[Token]:
    """Give renamed phrases the keys of the phrase they replaced."""
    sizes = sorted({len(p) for p in table}, reverse=True)
    result: list[Token] = []
    n = 0
    while n < len(tokens):
        for size in sizes:
            part = tokens[n : n + size]
            old = table.get(tuple(t.key for t in part)) if len(part) == size else None
            if old is not None:
                last = size - 1
                result.extend(
                    replace(part[min(k, last)], key=key)
                    if k < len(old) - 1
                    else replace(part[min(k, last)], key=key, end=part[last].end)
                    for k, key in enumerate(old)
                )
                n += size
                break
        else:
            result.append(tokens[n])
            n += 1
    return result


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
