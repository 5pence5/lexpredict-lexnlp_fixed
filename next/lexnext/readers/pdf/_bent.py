# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
"""Flattens pages whose lines are curved, because the paper was bent when it was scanned.

Letters that follow each other show how each line runs. One smooth surface is
fitted to all lines of the page, and the picture is moved back by its height.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from ._page import Affine, Box

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    type Picture = NDArray[np.uint8]

_KNOTS: Final = 9
_LEAST_CHAIN: Final = 12
_LEAST_LINES: Final = 6
_BENT: Final = 0.3
"""How far a line must leave a straight one, in line heights, for the page to count as bent."""


@dataclass(frozen=True, slots=True)
class Bend:
    """How far down the picture each point of a page was moved."""

    weights: Any
    wide: float
    high: float
    most: float

    def drop(self, x: Any, y: Any) -> Any:
        """Return the distance at some points of the flat page."""
        return _surface(x, y, self.wide, self.high) @ self.weights


@dataclass(frozen=True, slots=True)
class Unbent:
    """The map from a flattened page to the page as displayed. It stands in for an ``Affine``."""

    before: Affine
    bend: Bend
    after: Affine

    def box(self, x0: float, y0: float, x1: float, y1: float) -> Box:
        """Map a rectangle to the smallest upright rectangle around its image."""
        import numpy as np  # noqa: PLC0415

        corners = [self.before.point(x, y) for x in (x0, x1) for y in (y0, y1)]
        xs, ys = np.array(corners).T
        moved = zip(xs.tolist(), (ys + self.bend.drop(xs, ys)).tolist(), strict=True)
        points = [self.after.point(x, y) for x, y in moved]
        return Box(
            min(p[0] for p in points),
            min(p[1] for p in points),
            max(p[0] for p in points),
            max(p[1] for p in points),
        )

    def then(self, other: Affine) -> Unbent:
        """Return the map that applies this one first and ``other`` second."""
        return Unbent(self.before, self.bend, self.after.then(other))


def flatten(picture: Picture, bend: Bend) -> Picture:
    """Return the picture with straight lines."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    high, wide = picture.shape[:2]
    # The surface is smooth, so a coarse grid is enough.
    xs, ys = np.linspace(0, wide - 1, 80), np.linspace(0, high - 1, 80)
    grid_x, grid_y = np.meshgrid(xs, ys)
    drop = bend.drop(grid_x.ravel(), grid_y.ravel()).reshape(grid_x.shape).astype(np.float32)
    across, down = np.meshgrid(np.arange(wide, dtype=np.float32), np.arange(high, dtype=np.float32))
    down += cv2.resize(drop, (wide, high), interpolation=cv2.INTER_LINEAR)
    flat: Picture = cv2.remap(picture, across, down, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return flat


def find_bend(boxes: Any, usual: float, wide: float, high: float) -> Bend | None:
    """Fit a surface to the lines of letters, or return ``None`` if they are straight.

    Args:
        boxes: Left, top, width and height of each letter.
        usual: The height of a line of text.
        wide: Width of the picture.
        high: Height of the picture.
    """
    import numpy as np  # noqa: PLC0415

    chains = _chains(boxes, usual)
    if len(chains) < _LEAST_LINES:
        return None
    places = np.concatenate(chains)
    owner = np.repeat(np.arange(len(chains)), [len(c) for c in chains])
    x, y = places[:, 0], places[:, 1]
    middles = np.array([c[:, 1].mean() for c in chains])
    rows = _surface(x, middles[owner], wide, high)
    weight = np.ones(len(x))
    solution = np.zeros(rows.shape[1])
    ridge = 1e-3 * len(x) * np.eye(rows.shape[1])
    for _ in range(6):  # letters such as "g" and commas are not on the line
        total = np.bincount(owner, weight)
        centre = np.stack([np.bincount(owner, weight * c) for c in rows.T], axis=1) / total[:, None]
        flat = rows - centre[owner]
        level = y - (np.bincount(owner, weight * y) / total)[owner]
        solution = np.linalg.solve(
            flat.T @ (flat * weight[:, None]) + ridge, flat.T @ (weight * level)
        )
        off = np.abs(level - flat @ solution)
        weight = 1 / np.maximum(1.0, off / (0.06 * usual)) ** 2
    # Compare each line with the straight one through it.
    most = 0.0
    leaves = []
    for chain in chains:
        if np.ptp(chain[:, 0]) < 0.3 * wide:
            continue
        run = np.linspace(chain[0, 0], chain[-1, 0], 12)
        curve = _surface(run, np.full(12, chain[:, 1].mean()), wide, high) @ solution
        leaves.append(float(np.ptp(curve - np.polyval(np.polyfit(run, curve, 1), run))))
    if leaves:
        most = sorted(leaves)[int(0.8 * (len(leaves) - 1))] / usual
    return Bend(solution, wide, high, most) if most > _BENT else None


def _surface(x: Any, y: Any, wide: float, high: float) -> Any:
    """Return the terms of the surface at some points: tents along the lines, times 1, y and y²."""
    import numpy as np  # noqa: PLC0415

    at = np.clip(np.asarray(x) / wide, 0, 1) * (_KNOTS - 1)
    tents = np.maximum(0, 1 - np.abs(at[:, None] - np.arange(_KNOTS)))
    down = np.asarray(y)[:, None] / high * 2 - 1
    return np.concatenate([tents, tents * down, tents * down**2], axis=1)


def _chains(boxes: Any, usual: float) -> list[Any]:
    """Link letters to their right neighbours. A chain has the foot of each letter."""
    import numpy as np  # noqa: PLC0415

    order = np.argsort(boxes[:, 0])
    letters = boxes[order].astype(float)
    ends: list[list[Any]] = []
    open_ends: list[int] = []
    for x, y, w, h in letters:
        foot = y + h
        best, least = -1, 0.35 * usual
        still = []
        for index in open_ends:
            last = ends[index][-1]
            if x - last[2] > 1.6 * usual:
                continue
            still.append(index)
            off = min(abs(foot - last[1]), abs(y + h / 2 - last[3]))
            if off < least:
                best, least = index, off
        open_ends = still
        if best < 0:
            ends.append([])
            best = len(ends) - 1
            open_ends.append(best)
        ends[best].append((x + w / 2, foot, x + w, y + h / 2))
    return [np.array(c)[:, :2] for c in ends if len(c) >= _LEAST_CHAIN]


__all__: Sequence[str] = ("Bend", "Unbent", "find_bend", "flatten")
