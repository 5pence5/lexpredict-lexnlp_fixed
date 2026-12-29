# SPDX-License-Identifier: MIT
"""Putting a model's list of parties together with what the rules know about each."""

from __future__ import annotations

from .introduction import Draft
from .legal_forms import same_name


def _labels(draft: Draft) -> set[str]:
    return {a.text.lower() for a in draft.aliases}


def _same(a: Draft, b: Draft) -> bool:
    if a.name and b.name:
        return same_name(a.name, b.name)
    return bool(_labels(a) & _labels(b))


def join(said: list[Draft], ruled: list[Draft]) -> list[Draft]:
    """Keep the model's list, with what the rules know about each party on it."""
    out: list[Draft] = []
    left = list(ruled)
    for draft in said:
        if any(_same(draft, d) for d in out):
            continue
        known = next((d for d in left if _same(draft, d)), None) or next(
            # The model names the minister, and the text says that the State is bound.
            (d for d in left if d.sure and _labels(d) & _labels(draft)),
            None,
        )
        draft.rules_agree = known is not None
        if known is None:
            out.append(draft)
            continue
        left.remove(known)
        have = {a.text for a in known.aliases}
        known.aliases += [a for a in draft.aliases if a.text not in have and a.text != known.name]
        if known.name is None and draft.name:
            known.name, known.start, known.end = draft.name, draft.start, draft.end
            known.kind = draft.kind
        known.sure = known.rules_agree = True
        out.append(known)
    return sorted(out, key=lambda d: d.start)
