"""Finds which clause became which, by content first and by position second."""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from lexnext.compare.structure import Unit
from lexnext.compare.tokens import Token

_KEEP = 8
"""Candidates considered per clause."""
_COMMON = 200
"""Clauses a word may occur in before it stops helping to find candidates."""
_ROUNDS = 3
_GOOD = 0.42
_POSSIBLE = 0.18
_SHARED = 0.25
_CERTAIN = 0.3


@dataclass(slots=True)
class Side:
    """One version, ready to be matched."""

    text: str
    units: list[Unit]
    tokens: list[list[Token]]
    headings: list[str] = field(default_factory=list)

    def content(self, n: int) -> list[Token]:
        """Return the tokens to match a clause by. "EXHIBIT A" alone goes by what is below it."""
        unit = self.units[n]
        if self.tokens[n] or not unit.children:
            return self.tokens[n]
        return self.tokens[unit.children[0].index]


@dataclass(slots=True)
class Alignment:
    """Pairs of unit numbers, with split and merged pieces attached."""

    pairs: dict[int, int]
    """Old unit to new unit, one to one."""
    similarity: dict[tuple[int, int], float]
    splits: dict[int, list[int]]
    """Old unit to further new units that hold part of its text."""
    merges: dict[int, list[int]]
    """New unit to further old units whose text it holds."""
    moved: set[int]
    """Old units whose place among the other clauses changed."""


def _features(tokens: Sequence[Token]) -> Counter[str]:
    found: Counter[str] = Counter()
    # A changed heading can turn a percentage into a price in precisely the same cell.
    keys = ["cell:" if t.cell else t.key for t in tokens if not t.light]
    # Values and labels are what negotiators change, so they count by type only.
    keys = [k.split(":")[0] + ":" if k.startswith(_TYPED) else k for k in keys]
    found.update(keys)
    found.update(f"{a} {b}" for a, b in pairwise(keys))
    return found


_TYPED = ("money:", "percent:", "duration:", "date:", "number:", "ref:")


def _vectors(bags: list[Counter[str]], weight: dict[str, float]) -> list[dict[str, float]]:
    result = []
    for bag in bags:
        raw = {k: (1 + math.log(n)) * weight[k] for k, n in bag.items()}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        result.append({k: v / norm for k, v in raw.items()})
    return result


def _dot(a: dict[str, float], b: dict[str, float]) -> float:
    if len(b) < len(a):
        a, b = b, a
    return sum(value * b[key] for key, value in a.items() if key in b)


def _candidates(
    old: list[dict[str, float]], new: list[dict[str, float]]
) -> dict[tuple[int, int], float]:
    """Return the likely pairs with their similarity.

    Clauses with equal content are compared once, and paired in order: the
    third "Yes" in a table goes with the third "Yes" of the other version.
    """
    groups: list[dict[tuple[tuple[str, float], ...], list[int]]] = [defaultdict(list) for _ in "ab"]
    for side, table in zip((old, new), groups, strict=True):
        for n, vector in enumerate(side):
            table[tuple(sorted(vector.items()))].append(n)
    members = [list(table.values()) for table in groups]
    firsts = [[side[m[0]] for m in own] for side, own in zip((old, new), members, strict=True)]
    found: dict[tuple[int, int], float] = {}
    for (a, b), score in _similar(*firsts).items():
        ours, theirs = members[0][a], members[1][b]
        if len(ours) * len(theirs) <= _KEEP * _KEEP:
            found.update({(i, j): score for i in ours for j in theirs})
            continue
        for rank, i in enumerate(ours):
            for near in (rank, len(theirs) - len(ours) + rank):
                for j in theirs[max(0, near - 3) : max(0, near + 4)]:
                    found[i, j] = score
    return found


def _similar(
    old: list[dict[str, float]], new: list[dict[str, float]]
) -> dict[tuple[int, int], float]:
    index: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for j, vector in enumerate(new):
        for key, value in vector.items():
            index[key].append((j, value))
    by_new: dict[int, list[tuple[float, int]]] = defaultdict(list)
    kept: dict[tuple[int, int], float] = {}
    for i, vector in enumerate(old):
        scores: dict[int, float] = defaultdict(float)
        for key, value in vector.items():
            places = index.get(key, ())
            if len(places) <= _COMMON:
                for j, other in places:
                    scores[j] += value * other
        if len(new) > _COMMON:
            # Words found nearly everywhere were left out above. The best few get a full score.
            near = range(i * len(new) // len(old) - _KEEP, i * len(new) // len(old) + _KEEP)
            best = heapq.nlargest(3 * _KEEP, scores, key=scores.__getitem__)
            scores = {j: _dot(vector, new[j]) for j in (*best, *near) if 0 <= j < len(new)}
        ranked = sorted(scores.items(), key=lambda item: (-item[1], abs(item[0] - i)))
        for rank, (j, score) in enumerate(ranked):
            if score < _POSSIBLE / 2:
                break
            by_new[j].append((score, i))
            if rank < _KEEP:
                kept[i, j] = min(1.0, score)
    for j, options in by_new.items():
        options.sort(key=lambda option: (-option[0], abs(option[1] - j)))
        for score, i in options[:_KEEP]:
            kept[i, j] = min(1.0, score)
    return kept


def _assign(scores: dict[tuple[int, int], float]) -> dict[int, int]:
    """Pick one-to-one pairs with a high total: greedy, then improved by swaps."""
    ordered = sorted(scores.items(), key=lambda item: (-item[1], abs(item[0][0] - item[0][1])))
    forward: dict[int, int] = {}
    backward: dict[int, int] = {}
    for (i, j), _ in ordered:
        if i not in forward and j not in backward:
            forward[i], backward[j] = j, i
    for _ in range(5):
        better = False
        for (i, j), score in ordered:
            current, rival = forward.get(i), backward.get(j)
            if current == j or current is None or rival is None:
                continue
            crossed = scores.get((rival, current))
            if crossed is None:
                continue
            if score + crossed > scores[i, current] + scores[rival, j] + 1e-9:
                forward[i], forward[rival] = j, current
                backward[j], backward[current] = i, rival
                better = True
        if not better:
            break
    return forward


def _parent(unit: Unit) -> int | None:
    return unit.parent.index if unit.parent else None


def _context(old: Side, new: Side, i: int, j: int, pairs: dict[int, int]) -> float:
    """Return how far the surroundings of two clauses agree, from 0 to 1."""
    agree = seen = 0.0
    a, b = _parent(old.units[i]), _parent(new.units[j])
    if a is not None or b is not None:
        seen += 2
        agree += 2 * (a is not None and pairs.get(a) == b)
    for step in (-1, 1):
        if 0 <= i + step < len(old.units) and 0 <= j + step < len(new.units):
            seen += 1
            agree += pairs.get(i + step) == j + step
    return agree / seen if seen else 0.0


def _shared_children(a: Unit, b: Unit, pairs: dict[int, int]) -> float:
    """Return the share of clauses under two headings that are matched to each other."""
    size = max(len(a.children), len(b.children))
    inside = {u.index for u in b.children}
    return sum(pairs.get(u.index) in inside for u in a.children) / size if size else 0.0


def align(old: Side, new: Side, known: Mapping[tuple[int, int], float] | None = None) -> Alignment:
    """Match the clauses of two versions.

    ``known`` says which part of two clauses is certainly the same text.
    """
    known = known or {}
    bags_old = [_features(old.content(n)) for n in range(len(old.units))]
    bags_new = [_features(new.content(n)) for n in range(len(new.units))]
    spread: Counter[str] = Counter()
    for bag in (*bags_old, *bags_new):
        spread.update(bag.keys())
    total = len(bags_old) + len(bags_new)
    weight = {k: math.log(1 + total / n) * (0.6 if " " in k else 1.0) for k, n in spread.items()}
    similar = _candidates(_vectors(bags_old, weight), _vectors(bags_new, weight))
    for i, j in _label_pairs(old, new):
        similar.setdefault((i, j), 0.0)

    for pair, share in known.items():
        if share >= _CERTAIN:
            similar[pair] = max(similar.get(pair, 0.0), share)

    pairs: dict[int, int] = {}
    for _ in range(_ROUNDS):
        for i, j in pairs.items():
            # Sections whose clauses match are candidates whatever their headings say.
            above = _parent(old.units[i]), _parent(new.units[j])
            if above[0] is not None and above[1] is not None:
                similar.setdefault((above[0], above[1]), 0.0)
        scores: dict[tuple[int, int], float] = {}
        for (i, j), similarity in similar.items():
            same_head = bool(old.headings[i]) and old.headings[i] == new.headings[j]
            a, b = old.units[i], new.units[j]
            near = _context(old, new, i, j, pairs)
            below = _shared_children(a, b, pairs)
            if a.title_only != b.title_only and similarity < 0.8:
                continue
            if (a.body == a.end) != (b.body == b.end):
                continue
            defined = bool(a.defines and b.defines)
            if (a.defines is None) != (b.defines is None) and similarity < 0.6:
                continue
            same_term = defined and (a.defines or "").lower() == (b.defines or "").lower()
            bare = a.body == a.end and a.full == b.full and a.family == b.family
            enough = (
                similarity >= _GOOD
                or bare
                or below >= 0.5
                or same_term
                or (same_head and (similarity >= 0.1 or near >= 0.5))
                or (similarity >= _POSSIBLE and near >= 0.5 and not defined)
            )
            if not enough:
                continue
            scores[i, j] = (
                similarity
                + 0.15 * same_head
                + 0.3 * same_term
                + 0.04 * (a.full is not None and a.full == b.full)
                + 0.2 * near
                + 0.3 * below
                + 2.0 * known.get((i, j), 0.0)
            )
        pairs = _assign(scores)
    _fill_gaps(old, new, bags_old, bags_new, pairs)
    result = Alignment(pairs, {p: similar.get(p, 0.0) for p in pairs.items()}, {}, {}, set())
    _attach_pieces(old, new, weight, bags_old, bags_new, result)
    result.moved = _moved(old, new, pairs)
    return result


def _fill_gaps(
    old: Side,
    new: Side,
    bags_old: list[Counter[str]],
    bags_new: list[Counter[str]],
    pairs: dict[int, int],
) -> None:
    """Match two clauses that are each alone between the same neighbours and share some words."""
    taken = set(pairs.values())
    ends = {**pairs, -1: -1, len(old.units): len(new.units)}
    for i in range(len(old.units)):
        j = ends.get(i - 1, -2) + 1
        if i in pairs or j <= -1 or j in taken or ends.get(i + 1) != j + 1:
            continue
        a, b = old.units[i], new.units[j]
        most = max(bags_old[i].total(), bags_new[j].total())
        common = (bags_old[i] & bags_new[j]).total()
        if a.defines or b.defines or a.title_only or b.title_only or common < _SHARED * most:
            continue
        pairs[i] = j


def _label_pairs(old: Side, new: Side) -> list[tuple[int, int]]:
    """Pairs that share a number or heading, so that a rewritten clause stays a candidate."""
    found: list[tuple[int, int]] = []

    def named(side: Side, unit: Unit, key: str) -> str | None:
        if key == "term":
            return unit.defines.lower() if unit.defines else None
        return unit.full if key == "full" else side.headings[unit.index]

    for key in ("full", "heading", "term"):
        groups: dict[str, list[int]] = defaultdict(list)
        for unit in new.units:
            name = named(new, unit, key)
            if name:
                groups[f"{unit.family}{name}"].append(unit.index)
        for unit in old.units:
            name = named(old, unit, key)
            matches = groups.get(f"{unit.family}{name}", []) if name else []
            if len(matches) <= 3:
                found.extend((unit.index, j) for j in matches)
    return found


def _attach_pieces(
    old: Side,
    new: Side,
    weight: dict[str, float],
    bags_old: list[Counter[str]],
    bags_new: list[Counter[str]],
    result: Alignment,
) -> None:
    """Attach leftover clauses that hold text missing from an already matched clause."""
    backward = {j: i for i, j in result.pairs.items()}

    def share(piece: Counter[str], whole: Counter[str]) -> float:
        size = sum(weight[k] * n for k, n in piece.items())
        return sum(weight[k] * min(n, whole[k]) for k, n in piece.items()) / size if size else 0.0

    def attach(
        units: list[Unit],
        bags: list[Counter[str]],
        other: list[Counter[str]],
        partner: dict[int, int],
        store: dict[int, list[int]],
        matched: dict[int, int],
    ) -> None:
        missing = {k: rest for k, p in partner.items() if (rest := other[k] - bags[p]).total() > 3}
        for unit in units:
            bag = bags[unit.index]
            if unit.index in matched or sum(bag.values()) < 7 or unit.title_only:
                continue
            best = max(
                missing, key=lambda k: (share(bag, missing[k]), -abs(k - unit.index)), default=None
            )
            if best is not None and share(bag, missing[best]) >= 0.55:
                store.setdefault(best, []).append(unit.index)

    attach(new.units, bags_new, bags_old, result.pairs, result.splits, backward)
    attach(old.units, bags_old, bags_new, backward, result.merges, result.pairs)


def _moved(old: Side, new: Side, pairs: dict[int, int]) -> set[int]:
    """Return old units outside the heaviest order-preserving set of pairs."""
    order = sorted(pairs)
    values = [pairs[i] for i in order]
    ranks = sorted(values)
    size = len(values)
    # Fenwick tree over new positions holding the best (weight, position) so far.
    tree: list[tuple[int, int]] = [(0, -1)] * (size + 1)
    back = [-1] * size
    totals = [0] * size
    for n, (i, j) in enumerate(zip(order, values, strict=True)):
        rank = bisect_left(ranks, j)
        best = (0, -1)
        k = rank
        while k > 0:
            best = max(best, tree[k])
            k -= k & -k
        totals[n] = best[0] + len(old.tokens[i]) + 1
        back[n] = best[1]
        k = rank + 1
        while k <= size:
            tree[k] = max(tree[k], (totals[n], n))
            k += k & -k
    stay: set[int] = set()
    n = max(range(size), key=totals.__getitem__, default=-1)
    while n >= 0:
        stay.add(order[n])
        n = back[n]
    moved = {i for i in order if i not in stay}
    for i, j in pairs.items():
        a, b = _parent(old.units[i]), _parent(new.units[j])
        if a is not None and b is not None and a in pairs and pairs[a] != b:
            moved.add(i)
    # A clause that travels with its parent is not reported on its own.
    return {
        i
        for i in moved
        if not (
            (parent := _parent(old.units[i])) in moved
            and parent is not None
            and pairs[parent] == _parent(new.units[pairs[i]])
        )
    }
