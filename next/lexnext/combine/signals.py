# SPDX-License-Identifier: MIT
"""What is known about a group of finds, as numbers for the chooser."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from lexnext import Span

from .pool import Find, Group, share

type Signals = dict[str, float]

NEAR = 8
"""How many groups on each side are looked at."""
_EDGE = 1e-3


def _log_odds(score: float) -> float:
    p = min(max(score, _EDGE), 1 - _EDGE)
    return math.log(p / (1 - p))


def pattern(group: Group) -> str:
    """Return which sources agree, such as ``x.model+x.rules``."""
    return "+".join(sorted(group.sources))


def signals(
    groups: Sequence[Group],
    text: str,
    checks: Mapping[tuple[int, int, str], float] | None = None,
) -> list[Signals]:
    """Describe each group by itself, by how its sources agree, and by its rivals nearby.

    ``checks`` may hold a second model's verdict on a find, by start, end and kind.
    """
    mains = [group.first.main for group in groups]
    best = [_best(group) for group in groups]
    return [
        _alone(group, text, checks or {}) | _around(i, mains, best)
        for i, group in enumerate(groups)
    ]


def _best(group: Group) -> float | None:
    scores = [f.candidate.raw_score for f in group.finds if f.candidate.raw_score is not None]
    return _log_odds(max(scores)) if scores else None


def _alone(group: Group, text: str, checks: Mapping[tuple[int, int, str], float]) -> Signals:
    first, who = group.first, pattern(group)
    c = first.candidate
    out: Signals = {
        f"sources={who}": 1.0,
        f"kind={c.kind}": 1.0,
        f"kind={c.kind}|sources={who}": 1.0,
        "length": math.log1p(len(first.main)),
    }
    for find in group.finds:
        out[f"rule={find.source}:{find.candidate.rule_id}"] = 1.0
        if find.candidate.raw_score is not None:
            score = _log_odds(find.candidate.raw_score)
            out[f"score:{find.source}"] = score
            out[f"score:{find.source}|sources={who}"] = score
    if first.cue is not None:
        words = " ".join(text[first.cue.start : first.cue.end].lower().split())
        out[f"cue={words}"] = 1.0
    if len(group.finds) > 1:
        out |= _agreement(group.finds)
    for part in {part.role for part in c.parts}:
        out[f"has={part}"] = 1.0
    verdict = checks.get((c.start, c.end, c.kind))
    if verdict is not None:
        out["check"] = _log_odds(verdict)
    return out


def _agreement(finds: tuple[Find, ...]) -> Signals:
    first, others = finds[0], finds[1:]
    c = first.candidate
    out = {
        "same_kind": sum(o.candidate.kind == c.kind for o in others) / len(others),
        "same_main": sum(share(first.main, o.main) for o in others) / len(others),
    }
    valued = [o for o in others if o.candidate.value is not None and c.value is not None]
    if valued:
        out["same_value"] = sum(o.candidate.value == c.value for o in valued) / len(valued)
    return out


def _around(i: int, mains: list[Span], best: list[float | None]) -> Signals:
    near = [k for k in range(max(0, i - NEAR), min(len(mains), i + NEAR + 1)) if k != i]
    if not near:
        return {"alone": 1.0}
    me = mains[i]
    scores = [s for k in near if abs(k - i) <= 3 and (s := best[k]) is not None]
    return {
        "rivals": float(sum(mains[k].overlaps(me) for k in near)),
        "inside": float(sum(mains[k].contains(me) for k in near)),
        "gap": math.log1p(min(abs(mains[k].start - me.start) for k in near)),
        "neighbours": sum(scores) / len(scores) if scores else 0.0,
    }
