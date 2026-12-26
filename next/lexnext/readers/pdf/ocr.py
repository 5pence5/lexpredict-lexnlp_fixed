# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
"""Reads pages from their picture.

What recognises the letters can be exchanged. Anything with a ``read`` method
that returns ``OcrWord`` objects works. The rest of this module turns the page
upright, takes out the slant, finds bold print and finds printed lines, so that
a scan goes through the same steps as a digital page afterwards.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable
from unicodedata import combining, normalize

from lexnext.core.model import Issue

from ._amounts import mend
from ._bent import Bend, Unbent, find_bend, flatten
from ._digital import _joined, _underline, open_page
from ._page import Affine, Box, Page, Rule, Word, middle
from .doubt import checked_rating

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    type Picture = NDArray[np.uint8]

_UNREAD: Final = 0.12
_FEW_LETTERS: Final = 40
_DPI: Final = 200
_MOST_STRIPS: Final = 40
_MAX_SIDE: Final = 4000
_MARKS: Final = ".,;:()[]\"'"
_POOR: Final = 0.8
"""Below this mean confidence, the page may be upside down."""


type Corners = tuple[tuple[float, float], ...]


class OcrMissingError(RuntimeError):
    """No OCR engine is installed."""


@dataclass(frozen=True, slots=True)
class OcrWord:
    """A word in a picture. Positions are in pixels from the top left."""

    text: str
    confidence: float
    corners: tuple[tuple[float, float], ...]
    """Top left, top right, bottom right, bottom left, as the word is read."""
    line: int
    """Words that were read as one line share this number."""
    other: str | None = None
    """What a second reader wrote here, if it differs."""

    def __post_init__(self) -> None:
        # Engines often return NumPy scalars. Origins must stay JSON-compatible
        # and their confidence must be recognised by the reading-risk checks.
        object.__setattr__(self, "confidence", checked_rating(self.confidence))
        points = tuple((float(x), float(y)) for x, y in self.corners)
        if len(points) != 4 or not all(math.isfinite(n) for p in points for n in p):
            raise ValueError("an OCR word needs four corners with finite coordinates")
        object.__setattr__(self, "corners", points)


class OcrEngine(Protocol):
    """Recognises the text in a picture."""

    name: str

    def read(self, picture: Picture) -> list[OcrWord]:
        """Return the words of an RGB picture, line by line."""
        ...


@runtime_checkable
class Reviewer(Protocol):
    """What an engine may offer as well: a second look, once the page is upright."""

    def review(self, picture: Picture, words: Sequence[OcrWord]) -> Sequence[OcrWord]:
        """Return the words, corrected."""
        ...


class RapidOcr:
    """PP-OCRv6 through RapidOCR and ONNX Runtime. Both are Apache-2.0 or MIT."""

    name = "rapidocr"

    def __init__(self, *, threads: int | None = None) -> None:
        try:
            from rapidocr import RapidOCR  # noqa: PLC0415
        except ImportError as error:
            raise OcrMissingError("install the extra 'ocr' to read scanned pages") from error
        settings: dict[str, Any] = {
            "Global.log_level": "error",
            "Global.use_cls": False,
            "Global.max_side_len": _MAX_SIDE,
        }
        if threads:
            settings["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        try:
            self._engine = RapidOCR(params=settings)
        except ImportError as error:  # ONNX Runtime is a package of its own
            raise OcrMissingError("install the extra 'ocr' to read scanned pages") from error

    def read(self, picture: Picture) -> list[OcrWord]:
        """Return the words of a picture."""
        words = self._read(picture, 0.5)
        if _unread_share(picture, words) > _UNREAD:
            # A less strict search finds the faint or bent lines of old typescripts. It also
            # finds letters in dirt and rules, so it is not the first choice.
            again = self._read(picture, 0.3)
            if _letters(again) > 1.1 * _letters(words) and _quality(again) > 0.8:
                words = again
        return words + self._missed(picture, words)

    def _missed(self, picture: Picture, words: Sequence[OcrWord]) -> list[OcrWord]:
        """Read what the search for lines passed over, such as a clause number on its own."""
        out: list[OcrWord] = []
        if not words:
            return out
        count = max(w.line for w in words)
        for corners, alone in _unread_strips(picture, words)[:_MOST_STRIPS]:
            found = self._read_strip(picture, corners, count + 1)
            text = "".join(w.text for w in found)
            size = sum(c.isalnum() for c in text)
            if (size > 2 and _quality(found) > 0.8) or (
                alone and size > 0 and len(text) < 5 and _quality(found) > 0.9
            ):
                out += found
                count += 1
        return out

    def _read_strip(self, picture: Picture, corners: Corners, line: int) -> list[OcrWord]:
        """Read one line whose place is known."""
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        wide = max(8, round(math.dist(corners[0], corners[1])))
        high = max(8, round(math.dist(corners[0], corners[3])))
        flat = np.array([(0, 0), (wide, 0), (wide, high), (0, high)], np.float32)
        shape = cv2.getPerspectiveTransform(np.array(corners, np.float32), flat)
        strip = cv2.warpPerspective(picture, shape, (wide, high), borderMode=cv2.BORDER_REPLICATE)
        result: Any = self._engine(strip[:, :, ::-1], use_det=False, return_word_box=True)
        if not result.txts or not result.word_results or result.word_results[0] is None:
            return []
        info = result.word_results[0]
        columns = info.line_txt_len or 1.0
        out: list[OcrWord] = []
        for letters, places, sure in zip(info.words, info.word_cols, info.char_confs, strict=True):
            half = wide / columns
            x0 = max(0.0, (places[0] - 0.5) / columns * wide - half)
            x1 = min(float(wide), (places[-1] + 0.5) / columns * wide + half)
            box = [between(corners, x / wide, y) for x, y in ((x0, 0), (x1, 0), (x1, 1), (x0, 1))]
            out.append(OcrWord("".join(letters), float(min(sure)), tuple(box), line))
        return out

    def _read(self, picture: Picture, strict: float) -> list[OcrWord]:
        # Letter by letter, because the mean of a word hides one doubtful digit.
        result: Any = self._engine(
            # A copy: OpenCV would copy a mirrored view again for each line that it cuts out.
            picture[:, :, ::-1].copy(),
            return_word_box=True,
            return_single_char_box=True,
            use_det=True,
            box_thresh=strict,
        )
        if result.boxes is None or not result.word_results:
            return []
        out: list[OcrWord] = []
        for number, (line, words) in enumerate(zip(result.txts, result.word_results, strict=True)):
            pieces = [
                OcrWord(text, score, corners, number)
                for text, score, corners in words
                if text.strip() and corners is not None
            ]
            out += _as_spaced(line, pieces)
        return out


def _as_spaced(line: str, pieces: list[OcrWord]) -> list[OcrWord]:
    """Join pieces that the text of the line has as one word."""
    out: list[OcrWord] = []
    position = 0
    for piece in pieces:
        found = line.find(piece.text, position)
        if found < 0:
            return pieces
        if out and found == position:
            last = out.pop()
            a, b = last.corners, piece.corners
            out.append(
                OcrWord(
                    last.text + piece.text,
                    min(last.confidence, piece.confidence),
                    (a[0], b[1], b[2], a[3]),
                    piece.line,
                )
            )
        else:
            out.append(piece)
        position = found + len(piece.text)
    return out


@lru_cache(maxsize=1)
def default_engine() -> OcrEngine:
    """Return the engine that is used when the caller names none."""
    return RapidOcr()


@dataclass(frozen=True, slots=True)
class Sheet:
    """The picture of a page, and its size in points."""

    picture: Picture
    scale: float
    width: float
    height: float


def draw(document: Any, index: int) -> Sheet:
    """Draw one page of an open pypdfium2 document."""
    page, _ = open_page(document, index)
    try:
        width, height = page.get_size()
        scale = min(_DPI / 72, _MAX_SIDE / max(width, height))
        bitmap = page.render(scale=scale, rev_byteorder=True, prefer_bgrx=False)
        picture = (
            bitmap.to_numpy()[:, :, :3].copy() if bitmap.n_channels > 1 else _rgb(bitmap.to_numpy())
        )
        bitmap.close()
    finally:
        page.close()
    return Sheet(picture, scale, width, height)


def read_scan(sheet: Sheet, index: int, engine: OcrEngine, issues: list[Issue]) -> Page:
    """Read a page from its picture. ``index`` starts at 0."""
    picture = sheet.picture
    bend = _bend(picture)
    if bend:
        picture = flatten(picture, bend)
    picture, words, turn = _upright(picture, engine)
    words = mend(words)
    if isinstance(engine, Reviewer):
        words = list(engine.review(picture, words))
    out = read_picture(picture, words, sheet.scale, index + 1)
    shown = cast("Affine", out.shown).then(_turn_back(turn, sheet.width, sheet.height))
    if bend:
        big, small = (Affine(s, 0, 0, s) for s in (sheet.scale, 1 / sheet.scale))
        out.shown = Unbent(shown.then(big), bend, small)
        issues.append(Issue("pdf.page_flattened", f"page {index + 1} was bent and was flattened"))
    else:
        out.shown = shown
    if words:
        mean = sum(w.confidence for w in words) / len(words)
        if mean < 0.9:
            issues.append(
                Issue("pdf.poor_scan", f"page {index + 1} is hard to read ({mean:.0%} sure)")
            )
        doubtful = sum(w.confidence < 0.7 for w in words)
        if doubtful:
            issues.append(
                Issue("pdf.doubtful_words", f"page {index + 1} has {doubtful} doubtful words")
            )
    if (missed := _unread_share(picture, words)) > _UNREAD:
        issues.append(
            Issue("pdf.unread_marks", f"page {index + 1} has marks not read as text ({missed:.0%})")
        )
    if turn:
        issues.append(Issue("pdf.page_turned", f"page {index + 1} was turned by {turn} degrees"))
    return out


def _bend(picture: Picture) -> Bend | None:
    boxes, _, _ = _marks(picture, ())
    if len(boxes) < _FEW_LETTERS:
        return None
    usual = 1.6 * middle(boxes[:, 3].tolist())
    return find_bend(boxes, usual, picture.shape[1], picture.shape[0])


def _marks(picture: Picture, words: Sequence[OcrWord]) -> tuple[Any, Any, float]:
    """Find what looks like letters.

    Returns the boxes (left, top, width, height), whether each is inside a word
    that was read, and the usual height of a line.
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    tall = [abs(w.corners[3][1] - w.corners[0][1]) for w in words]
    usual = middle(tall) if tall else _DPI * 12 / 72
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, _, stats, centres = cv2.connectedComponentsWithStats(ink)
    wide, high = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
    letters = (high > 0.3 * usual) & (high < 1.3 * usual) & (wide > 0.1 * usual)
    letters &= wide < 1.5 * usual
    spots = centres[1:][letters]
    covered = np.zeros(grey.shape, np.uint8)
    for word in words:
        cv2.fillPoly(covered, [np.array(word.corners, np.int32)], 1)
    grown = cv2.dilate(covered, np.ones((5, max(5, int(usual / 2))), np.uint8))
    read = grown[spots[:, 1].astype(int), spots[:, 0].astype(int)] > 0
    return stats[1:][letters][:, :4], read, usual


def _unread_share(picture: Picture, words: Sequence[OcrWord]) -> float:
    """Estimate how much of what looks like letters is outside the words that were read."""
    boxes, read, _ = _marks(picture, words)
    return float(1 - read.mean()) if len(boxes) >= _FEW_LETTERS else 0.0


def _unread_strips(picture: Picture, words: Sequence[OcrWord]) -> list[tuple[Corners, bool]]:
    """Return the places of lines that were not read, longest first.

    The second value tells whether the place is beside a line that was read.
    """
    boxes, read, usual = _marks(picture, words)
    slant = _slant(_by_line(words))
    level, back = _rotation(-slant, 0, 0), _rotation(slant, 0, 0)
    pieces = sorted(
        (level.box(x, y, x + w, y + h) for x, y, w, h in boxes[~read].tolist()),
        key=lambda b: b.x0,
    )
    strips: list[list[Box]] = []
    for piece in pieces:
        for strip in strips:
            last = strip[-1]
            shared = min(last.y1, piece.y1) - max(last.y0, piece.y0)
            low = min(last.y1 - last.y0, piece.y1 - piece.y0)
            if piece.x0 - last.x1 < 1.5 * usual and shared > 0.4 * low:
                strip.append(piece)
                break
        else:
            strips.append([piece])
    rows = [
        level.point(sum(x for x, _ in w.corners) / 4, sum(y for _, y in w.corners) / 4)[1]
        for w in words
    ]
    out: list[tuple[float, Corners, bool]] = []
    for strip in strips:
        x0, x1 = strip[0].x0, max(b.x1 for b in strip)
        y0, y1 = min(b.y0 for b in strip), max(b.y1 for b in strip)
        if y1 - y0 < 0.4 * usual or y1 - y0 > 1.6 * usual:
            continue
        beside = any(abs(row - (y0 + y1) / 2) < 0.25 * usual for row in rows)
        if len(strip) < 3 and not beside:
            continue
        pad = 0.2 * usual
        x0, y0, x1, y1 = x0 - 2 * pad, y0 - pad, x1 + 2 * pad, y1 + pad
        corners = tuple(back.point(*p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        out.append((x1 - x0, corners, beside))
    out.sort(key=lambda o: -o[0])
    return [(corners, beside) for _, corners, beside in out]


def between(corners: Corners, x: float, y: float) -> tuple[float, float]:
    """Return the point at these shares of the width and height of a slanted box."""
    (ax, ay), (bx, by), _, (dx, dy) = corners
    return ax + x * (bx - ax) + y * (dx - ax), ay + x * (by - ay) + y * (dy - ay)


def _rgb(picture: Any) -> Any:
    import numpy as np  # noqa: PLC0415

    flat = picture[:, :, 0] if picture.ndim == 3 else picture
    return np.stack([flat] * 3, axis=2)


def _upright(picture: Picture, engine: OcrEngine) -> tuple[Picture, list[OcrWord], int]:
    """Read a picture, and turn it when it lies on its side or upside down."""
    import numpy as np  # noqa: PLC0415

    turn = 0
    if _runs_down(picture):  # reading it first would take long and find nothing
        turn = 90
        picture = np.rot90(picture, k=-1).copy()
    words = engine.read(picture)
    if words and not turn and _is_sideways(words):
        turn = 90
        picture = np.rot90(picture, k=-1).copy()
        words = engine.read(picture)
    if words and _quality(words) < _POOR:
        other = np.rot90(picture, k=2).copy()
        again = engine.read(other)
        if _quality(again) * _letters(again) > _quality(words) * _letters(words):
            return other, again, turn + 180
    return picture, words, turn


def _runs_down(picture: Picture) -> bool:
    """Return whether the letters stand closer above each other than beside each other."""
    import numpy as np  # noqa: PLC0415

    boxes, _, _ = _marks(picture, ())
    if len(boxes) < _FEW_LETTERS:
        return False
    centres = (boxes[:, :2] + boxes[:, 2:] / 2).astype(np.float32)
    some = centres[:: max(1, len(centres) // 500)]
    away = np.abs(some[:, None] - centres[None])
    far = np.hypot(away[..., 0], away[..., 1])
    far[far == 0] = np.inf
    nearest = away[np.arange(len(some)), far.argmin(axis=1)]
    return float((nearest[:, 1] > nearest[:, 0]).mean()) > 0.7


def _quality(words: Sequence[OcrWord]) -> float:
    total = _letters(words)
    return sum(w.confidence * len(w.text) for w in words) / total if total else 0.0


def _letters(words: Sequence[OcrWord]) -> int:
    return sum(len(w.text) for w in words)


def _is_sideways(words: Sequence[OcrWord]) -> bool:
    tall = wide = 0.0
    for line in _by_line(words):
        xs = [x for w in line for x, _ in w.corners]
        ys = [y for w in line for _, y in w.corners]
        across, down = max(xs) - min(xs), max(ys) - min(ys)
        tall += down if down > 1.5 * across else 0
        wide += across if across > 1.5 * down else 0
    return tall > 2 * wide


def _by_line(words: Sequence[OcrWord]) -> list[list[OcrWord]]:
    lines: dict[int, list[OcrWord]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    return list(lines.values())


def _turn_back(turn: int, width: float, height: float) -> Affine:
    """Return the map from the turned page to the page as displayed."""
    match turn % 360:
        case 90:
            return Affine(0, -1, 1, 0, 0, height)
        case 180:
            return Affine(-1, 0, 0, -1, width, height)
        case 270:
            return Affine(0, 1, -1, 0, width, 0)
        case _:
            return Affine()


def read_picture(picture: Picture, words: Sequence[OcrWord], scale: float, number: int) -> Page:
    """Turn recognised words into a page in points, without the slant of the scan."""
    high, wide = picture.shape[0], picture.shape[1]
    page = Page(number, wide / scale, high / scale, source="ocr")
    lines = _by_line(words)
    slant = _slant(lines)
    level = _rotation(-slant, wide / 2, high / 2)
    page.shown = (
        Affine(scale, 0, 0, scale).then(level.inverse()).then(Affine(1 / scale, 0, 0, 1 / scale))
    )
    dark = _dark(picture)
    # Keep the original pixel box with each placed word through filtering.
    # Identical words on the same page can have different weights.
    raw: dict[Word, OcrWord] = {}
    for line in lines:
        placed = _line_words(line, level, scale, number)
        for word, seen in zip(placed, line, strict=True):
            if not _is_speck(word, page):
                raw[word] = seen
    page.words = _without_dots(list(raw))
    _even_sizes(page.words)
    _find_bold(page.words, raw, dark)
    page.words = _unglued(page.words, dark, level.inverse(), scale)
    rules = _find_rules(dark, slant, scale)
    page.rules = _underline(page.words, [r for r in rules if _is_clear(r, page)])
    return page


def _slant(lines: Sequence[Sequence[OcrWord]]) -> float:
    """Return the usual angle of the lines, in radians."""
    angles: list[tuple[float, float]] = []
    for line in lines:
        x0, y0 = line[0].corners[0]
        x1, y1 = line[-1].corners[1]
        x3, y3 = line[0].corners[3]
        x2, y2 = line[-1].corners[2]
        length = x1 - x0
        if length > 8 * abs(y3 - y0):
            angles.append((math.atan2((y1 + y2 - y0 - y3) / 2, (x1 + x2 - x0 - x3) / 2), length))
    if len(angles) < 3:
        return 0.0
    angles.sort()
    half = sum(length for _, length in angles) / 2
    for angle, length in angles:
        half -= length
        if half <= 0:
            return angle
    return 0.0


def _rotation(angle: float, x: float, y: float) -> Affine:
    cos, sin = math.cos(angle), math.sin(angle)
    return Affine(cos, sin, -sin, cos, x - cos * x + sin * y, y - sin * x - cos * y)


def _line_words(line: Sequence[OcrWord], level: Affine, scale: float, number: int) -> list[Word]:
    """Convert a line. All of its words get the same height and baseline."""
    placed = [[level.point(x, y) for x, y in w.corners] for w in line]
    top = middle([(p[0][1] + p[1][1]) / 2 for p in placed]) / scale
    low = middle([(p[2][1] + p[3][1]) / 2 for p in placed]) / scale
    size = max(1.0, low - top)
    return [
        Word(
            word.text,
            min(p[0][0], p[3][0]) / scale,
            top,
            max(p[1][0], p[2][0]) / scale,
            low,
            low - 0.24 * size,
            size,
            number,
            confidence=word.confidence,
            other=word.other,
        )
        for word, p in zip(line, placed, strict=True)
    ]


def _is_speck(word: Word, page: Page) -> bool:
    """Return whether a word is dirt at the edge of the page, not text."""
    if any(c.isalnum() for c in word.text) and word.confidence and word.confidence > 0.6:
        return False
    edge = 0.03 * page.width
    outside = word.x1 < edge or word.x0 > page.width - edge
    return outside or (word.confidence is not None and word.confidence < 0.35)


def _without_dots(words: Sequence[Word]) -> list[Word]:
    """Drop dirt that was read as a full stop. A real one touches the word before it."""
    out: list[Word] = []
    for index, word in enumerate(words):
        if word.text in {".", ",", "'", "`", "\u00b7"}:
            before = words[index - 1] if index else None
            if before is None or not 0 <= word.x0 - before.x1 + 1 < 0.35 * word.size:
                continue
        out.append(word)
    return out


def _even_sizes(words: Sequence[Word]) -> None:
    """Give lines of nearly the usual height the usual height.

    The height of a recognised line depends on which letters are in it.
    """
    lines: dict[tuple[float, float], list[Word]] = {}
    for word in words:
        lines.setdefault((word.y0, word.size), []).append(word)
    usual = middle([w.size for w in words])
    pitches = {
        key: sum(w.x1 - w.x0 for w in line) / sum(len(w.text) for w in line)
        for key, line in lines.items()
        if sum(len(w.text) for w in line) > 15
    }
    pitch = middle([pitches[key] for key in pitches for _ in lines[key]])
    for key, line in lines.items():
        size = line[0].size
        # Small print is lower and also narrower.
        small = key in pitches and pitches[key] < 0.9 * pitch and size < 0.95 * usual
        if 0.75 * usual < size < 1.32 * usual:
            for word in line:
                word.size = 0.85 * usual if small else usual


def _dark(picture: Picture) -> Picture:
    """Return a picture that is 255 where there is ink. Copes with shadows."""
    import cv2  # noqa: PLC0415

    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    dark: Picture = cv2.adaptiveThreshold(  # type: ignore[assignment, unused-ignore]
        grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 18
    )
    return dark


def _find_bold(words: Sequence[Word], raw: dict[Word, OcrWord], dark: Picture) -> None:
    """Mark words with thicker strokes than usual."""
    weights: list[float] = []
    for word in words:
        seen = raw[word]
        xs, ys = [int(x) for x, _ in seen.corners], [int(y) for _, y in seen.corners]
        cut = dark[max(0, min(ys)) : max(ys) + 1, max(0, min(xs)) : max(xs) + 1]
        weights.append(
            _stroke(cut) / max(1.0, word.size) if any(c.isalpha() for c in word.text) else 0.0
        )
    usual = middle([w for w, word in zip(weights, words, strict=True) if w and len(word.text) > 2])
    if not usual:
        return
    for word, weight in zip(words, weights, strict=True):
        word.bold = weight > 1.25 * usual


def _unglued(words: Sequence[Word], dark: Picture, back: Affine, scale: float) -> list[Word]:
    """Split words that were read without the space between them."""
    seen = Counter(w.text.strip(_MARKS).casefold() for w in words)
    out: list[Word] = []
    for word in words:
        if not word.text.isascii():
            # Dirt above a letter reads as an accent. Trust the word without it if it is known.
            plain = "".join(c for c in normalize("NFD", word.text) if not combining(c))
            if len(plain) == len(word.text) and seen[plain.strip(_MARKS).casefold()]:
                word.text = plain
        cuts = _cuts(word, seen, dark, back, scale)
        start = 0
        width = (word.x1 - word.x0) / max(1, len(word.text))
        for stop in [*cuts, len(word.text)]:
            out.append(
                replace(
                    word,
                    text=word.text[start:stop],
                    x0=word.x0 + start * width,
                    x1=word.x0 + stop * width,
                )
            )
            start = stop
    return out


def _cuts(word: Word, seen: Counter[str], dark: Picture, back: Affine, scale: float) -> list[int]:
    text = word.text
    if len(text) < 4 or re.search(r"[@/\\]|www|\.(?:com|org|gov|uk)", text):
        return []
    cuts = [m.start() for m in re.finditer(r"(?<=[A-Za-z][,;:])(?=[A-Za-z(])", text)]
    cuts += [
        m.start() for m in re.finditer(r"(?<=\w[\"\u201d'])(?=[A-Za-z]{3})|(?<=^&)(?=[A-Z])", text)
    ]
    cuts += [m.start() for m in re.finditer(r"(?<=[a-z]{2}\.)(?=[A-Z][a-z])", text)]
    if seen[text.strip(_MARKS).casefold()] < 3:
        cuts += [m.start() for m in re.finditer(r"(?<=[a-z]{2})(?=[A-Z][a-z]{2})", text)]
        cuts += [m.start() for m in re.finditer(r"(?<=^[a-z]{2})(?=\d)|(?<=[a-z]{3})(?=\d)", text)]
    if cuts or not text.isalpha() or seen[text.casefold()] > 1:
        return sorted(set(cuts))
    # "notbe": split only where the picture shows a gap and both halves are words here
    box = back.box(word.x0 * scale, word.y0 * scale, word.x1 * scale, word.y1 * scale)
    cut = dark[max(0, int(box.y0)) : int(box.y1) + 1, max(0, int(box.x0)) : int(box.x1) + 1]
    gap = _widest_gap(cut)
    if gap is None or gap[1] < 0.13 * word.size * scale:
        return []
    near = gap[0] * len(text)
    halves = [
        i
        for i in range(2, len(text) - 1)
        if abs(i - near) < 1.8 and seen[text[:i].casefold()] and seen[text[i:].casefold()]
    ]
    return [min(halves, key=lambda i: abs(i - near))] if halves else []


def _widest_gap(cut: Picture) -> tuple[float, int] | None:
    """Return the place (0 to 1) and width in pixels of the widest gap between letters."""
    filled = [i for i, on in enumerate((cut > 0).any(axis=0).tolist()) if on]
    if len(filled) < 2:
        return None
    width, left = max((b - a, a) for a, b in pairwise(filled))
    return (left + width / 2) / cut.shape[1], width


def _stroke(cut: Picture) -> float:
    """Return the usual thickness of the strokes, in pixels."""
    import numpy as np  # noqa: PLC0415

    ink = cut > 0
    area = int(np.count_nonzero(ink))
    if area < 12:
        return 0.0
    edges = int(np.count_nonzero(ink[:, 1:] != ink[:, :-1])) + int(
        np.count_nonzero(ink[1:] != ink[:-1])
    )
    return 2.0 * area / max(1, edges)


def _find_rules(dark: Picture, slant: float, scale: float) -> list[Rule]:
    """Find long straight lines."""
    import cv2  # noqa: PLC0415

    high, wide = dark.shape
    if abs(slant) > 0.001:
        matrix = cv2.getRotationMatrix2D((wide / 2, high / 2), math.degrees(slant), 1.0)
        dark = cv2.warpAffine(dark, matrix, (wide, high))  # type: ignore[assignment, unused-ignore]
    rules: list[Rule] = []
    for shape in ((round(30 * scale), 1), (1, round(20 * scale))):
        # Thicken first, so that a line that is not quite straight stays whole.
        across = shape[0] > 1
        soft = cv2.dilate(
            dark, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3) if across else (3, 1))
        )
        lines = cv2.morphologyEx(
            soft, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, shape)
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(lines)
        for x, y, w, h, _ in stats[1:count]:
            thick = h if across else w
            if thick < 4.5 * scale and max(w, h) > 5 * thick:
                centre = (y + h / 2 if across else x + w / 2) / scale
                if across:
                    rules.append(Rule(x / scale, centre, (x + w) / scale, centre + 0.5))
                else:
                    rules.append(Rule(centre, y / scale, centre + 0.5, (y + h) / scale))
    return _joined(rules)


def _is_clear(rule: Rule, page: Page) -> bool:
    """Leave out the dark edges of a scan."""
    edge = 0.02
    if rule.horizontal:
        return edge * page.height < rule.y0 < (1 - edge) * page.height
    return edge * page.width < rule.x0 < (1 - edge) * page.width
