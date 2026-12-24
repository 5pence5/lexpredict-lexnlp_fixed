# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
"""Reads the words, styles and printed lines that a PDF file states itself."""

from __future__ import annotations

import ctypes
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from typing import Any, Final

from ._page import Affine, Box, Page, Rule, Word, middle

_MAX_OBJECTS = 20_000
_MAX_DEPTH = 8
_BLEED = 200.0
"""How far a letter may reach over the edge of the page, in points."""
_THIN = 2.5
_BULLETS: Final = {"\uf0b7": "\u2022", "\uf0a7": "\u25aa", "\uf0d8": "\u27a2", "\uf0a8": "\u25a1"}
_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
    }
)


_TINY: Final = 1.5
"""Letters lower than this, in points, cannot be read on paper."""
_TALLEST: Final = 2.5
"""How high a letter's box may be, in font sizes, before it is checked. Few fonts pass 1.7."""
_ABOVE, _BELOW = 0.95, 0.25
"""How far a usual font reaches from the baseline, in font sizes."""
_CONTRAST: Final = 25
"""Of 255. With less than this between its lightest and darkest point, a letter is not seen."""
_MOST_LOOKED_AT: Final = 5000


@dataclass(slots=True)
class _Style:
    bold: bool
    italic: bool
    hidden: bool
    angle: int
    pale: bool = False
    """Whether it may be impossible to see: not drawn, see-through or nearly white."""


@dataclass(slots=True)
class _Char:
    text: str
    box: Box
    base: float
    size: float
    style: _Style
    hyphen: bool
    spaced: bool = False
    """Whether PDFium saw a space in front, although the file has none."""


@dataclass(slots=True)
class PageFacts:
    """What the file says about a page, beyond its words."""

    image_share: float
    """How much of the page is covered by pictures, from 0 to 1."""
    hidden_share: float
    """How much of the text is invisible, as in scans with an OCR layer."""
    broken_share: float
    """How much of the text has no usable character codes."""
    characters: int
    drawings: int = 0
    """The number of drawn shapes that are not straight lines."""
    unshown_fields: bool = False
    """Whether a form field has a value that the page does not show."""
    foreign: bool = False
    """Whether some of the text is written from right to left."""
    cut_short: bool = False
    """Whether the page has more objects than were looked at."""
    covered: bool = False
    """Whether a picture lies on top of all text, as in some scans with an OCR layer."""
    unseen: int = 0
    """How many letters are in the text although a person cannot see them on the page."""


def display_map(raw: Any, page: Any, width: float, height: float) -> Affine:
    """Return the map from PDF page space to the displayed page, in points from the top left."""
    scale = 1000
    px, py = ctypes.c_int(), ctypes.c_int()

    def at(x: float, y: float) -> tuple[float, float]:
        raw.FPDF_PageToDevice(
            page, 0, 0, round(width * scale), round(height * scale), 0, x, y, px, py
        )
        return px.value / scale, py.value / scale

    e, f = at(0, 0)
    ax, ay = at(100, 0)
    cx, cy = at(0, 100)
    return Affine((ax - e) / 100, (ay - f) / 100, (cx - e) / 100, (cy - f) / 100, e, f)


def open_page(document: Any, index: int) -> tuple[Any, bool]:
    """Open a page with its filled form fields and notes as part of the page.

    The second value tells whether a form field has a value but no picture of it.
    """
    from pypdfium2 import raw  # noqa: PLC0415

    page = document[index]
    shown = hidden = False
    for i in range(raw.FPDFPage_GetAnnotCount(page.raw)):
        note = raw.FPDFPage_GetAnnot(page.raw, i)
        if not note:
            continue
        if raw.FPDFAnnot_GetAP(note, raw.FPDF_ANNOT_APPEARANCEMODE_NORMAL, None, 0) > 2:
            shown = True
        elif raw.FPDFAnnot_GetSubtype(note) == raw.FPDF_ANNOT_WIDGET:
            hidden |= raw.FPDFAnnot_GetStringValue(note, b"V", None, 0) > 2
        raw.FPDFPage_CloseAnnot(note)
    if shown and raw.FPDFPage_Flatten(page.raw, raw.FLAT_NORMALDISPLAY) == raw.FLATTEN_SUCCESS:
        page.close()
        page = document[index]
    return page, hidden


def read_digital(document: Any, index: int) -> tuple[Page, PageFacts]:
    """Read one page of an open pypdfium2 document. ``index`` starts at 0."""
    from pypdfium2 import raw  # noqa: PLC0415

    page, unshown = open_page(document, index)
    try:
        width, height = page.get_size()
        shown = display_map(raw, page.raw, width, height)
        chars = _read_chars(raw, page.raw, shown, Box(0, 0, width, height))
        rules, image_area, covered, drawings, seen = _read_objects(raw, page.raw, shown)
        unseen = _count_unseen(page, chars, width, height)
    finally:
        page.close()

    counts = Counter(c.style.angle for c in chars if c.text.strip())
    main = counts.most_common(1)[0][0] if counts else 0
    turn = _turn(main, width, height)
    if main % 90 == 0 and main:
        width, height = (height, width) if main % 180 else (width, height)
        chars = [_turned(c, turn) for c in chars]
        rules = [Rule(*turn.box(r.x0, r.y0, r.x1, r.y1)) for r in rules]
    out = Page(index + 1, width, height, shown=turn.inverse())
    upright = [c for c in chars if _near(c.style.angle, main)]
    out.words = _words(upright, index + 1)
    out.stray = _words([c for c in chars if not _near(c.style.angle, main)], index + 1, stray=True)
    out.rules = _underline(out.words, [r for r in rules if _inside(r, width, height)])
    visible = [c for c in chars if c.text.strip()]
    total = len(visible) or 1
    facts = PageFacts(
        image_share=min(1.0, image_area / max(1.0, width * height)),
        hidden_share=sum(c.style.hidden for c in visible) / total,
        broken_share=sum(_is_broken(c.text) for c in visible) / total,
        characters=len(visible),
        drawings=drawings,
        unshown_fields=unshown,
        foreign=sum(unicodedata.bidirectional(c.text[0]) in {"R", "AL"} for c in visible)
        > 0.02 * total,
        cut_short=seen >= _MAX_OBJECTS,
        covered=covered and image_area > 0.9 * width * height,
        unseen=unseen,
    )
    if facts.covered or (facts.image_share > 0.5 and facts.hidden_share > 0.5):
        out.source = "text-layer"
    return out, facts


def _near(angle: int, main: int) -> bool:
    return min((angle - main) % 360, (main - angle) % 360) <= 4


def _inside(rule: Rule, width: float, height: float) -> bool:
    return rule.x1 > 0 and rule.y1 > 0 and rule.x0 < width and rule.y0 < height


def _is_broken(text: str) -> bool:
    code = ord(text[0])
    return code == 0xFFFD or 0xE000 <= code <= 0xF8FF or code < 0x20


def _turn(angle: int, width: float, height: float) -> Affine:
    """Return the map that makes text at this angle (degrees, clockwise) upright."""
    match angle:
        case 90:
            return Affine(0, -1, 1, 0, 0, width)
        case 180:
            return Affine(-1, 0, 0, -1, width, height)
        case 270:
            return Affine(0, 1, -1, 0, height, 0)
        case _:
            return Affine()


def _turned(char: _Char, turn: Affine) -> _Char:
    # The baseline sits at the bottom of the turned box, less the depth of a "g".
    box = turn.box(*char.box)
    size = box.y1 - box.y0
    return _Char(char.text, box, box.y1 - 0.2 * size, size, char.style, char.hyphen, char.spaced)


def _read_chars(raw: Any, page: Any, shown: Affine, limits: Box) -> list[_Char]:
    text = raw.FPDFText_LoadPage(page)
    if not text:
        return []
    styles: dict[int, _Style] = {}
    matrix = raw.FS_MATRIX()
    ox, oy = ctypes.c_double(), ctypes.c_double()
    chars: list[_Char] = []
    seen: set[tuple[str, int, int]] = set()
    try:
        high = 0
        spaced = False
        for i in range(raw.FPDFText_CountChars(text)):
            code = raw.FPDFText_GetUnicode(text, i)
            if 0xD800 <= code < 0xDC00:
                high = code
                continue
            if 0xDC00 <= code < 0xE000:
                if not high:
                    continue
                code = 0x10000 + ((high - 0xD800) << 10) + code - 0xDC00
            high = 0
            hyphen = code in {0x02, 0xAD} or raw.FPDFText_IsHyphen(text, i) == 1
            if code in {0, 0x0A, 0x0D} or raw.FPDFText_IsGenerated(text, i) == 1:
                spaced = True
                continue
            letters = "-" if hyphen else _BULLETS.get(chr(code), chr(code).translate(_LIGATURES))
            raw.FPDFText_GetCharOrigin(text, i, ox, oy)
            origin = shown.point(ox.value, oy.value)
            box = _stated_box(raw, text, i, shown, origin)
            if box.x1 < limits.x0 or box.x0 > limits.x1 or box.y1 < 0 or box.y0 > limits.y1:
                continue
            box = Box(
                max(box.x0, limits.x0 - _BLEED),
                max(box.y0, limits.y0 - _BLEED),
                min(box.x1, limits.x1 + _BLEED),
                min(box.y1, limits.y1 + _BLEED),
            )
            handle = raw.FPDFText_GetTextObject(text, i)
            key = ctypes.cast(handle, ctypes.c_void_p).value or -1 if handle else -1
            style = styles.get(key)
            if style is None:
                raw.FPDFText_GetMatrix(text, i, matrix)
                angle = math.degrees(
                    math.atan2(
                        shown.b * matrix.a + shown.d * matrix.b,
                        shown.a * matrix.a + shown.c * matrix.b,
                    )
                )
                style = styles[key] = _read_style(raw, handle, round(angle) % 360)
            _, base = origin
            # Some producers print bold text twice, a hair apart.
            place = (letters, round(box.x0), round(base))
            if letters.strip():
                if any((letters, place[1] + dx, place[2]) in seen for dx in (-1, 0, 1)) and any(
                    c.text == letters
                    and abs(c.box.x0 - box.x0) < 0.12 * (box.x1 - box.x0 + 1)
                    and abs(c.base - base) < 0.5
                    for c in chars[-400:-1]  # the letters of a ligature share one box
                ):
                    continue
                seen.add(place)
            size = max(1.0, box.y1 - box.y0)
            chars.append(_Char(letters, box, base, size, style, hyphen, spaced))
            spaced = False
    finally:
        raw.FPDFText_ClosePage(text)
    return chars


def _stated_box(raw: Any, text: Any, index: int, shown: Affine, origin: tuple[float, float]) -> Box:
    """Return the box of a letter, as high as its font, which is the same for a whole line."""
    rect = raw.FS_RECTF()
    raw.FPDFText_GetLooseCharBox(text, index, rect)
    box = shown.box(rect.left, rect.top, rect.right, rect.bottom)
    size = raw.FPDFText_GetFontSize(text, index)
    if size <= 0 or max(box.x1 - box.x0, box.y1 - box.y0) <= _TALLEST * size:
        return box
    m = raw.FS_MATRIX()
    raw.FPDFText_GetMatrix(text, index, m)
    up = (size * (shown.a * m.c + shown.c * m.d), size * (shown.b * m.c + shown.d * m.d))
    return _usual_height(box, origin, up, partial(_ink, raw, text, index, shown))


def _ink(raw: Any, text: Any, index: int, shown: Affine) -> Box | None:
    """Return the box around the drawn shape of a letter."""
    left, right, low, high = (ctypes.c_double() for _ in range(4))
    if not raw.FPDFText_GetCharBox(text, index, left, right, low, high):
        return None
    return shown.box(left.value, low.value, right.value, high.value)


def _usual_height(
    box: Box,
    origin: tuple[float, float],
    up: tuple[float, float],
    drawn_box: Callable[[], Box | None],
) -> Box:
    """Mend a letter's box when its font states a height that cannot be right.

    Some programs write fonts that claim to be six times as high as they are. Every line
    would then seem to overlap with its neighbours. ``up`` is one font size, upwards.
    """
    across = abs(up[0]) > abs(up[1])  # the text runs up or down the page
    if min(abs(up[0]), abs(up[1])) > 0.05 * max(abs(up[0]), abs(up[1])):
        return box  # at a slant
    side = 0 if across else 1
    stated = (box.x0, box.x1) if across else (box.y0, box.y1)
    if stated[1] - stated[0] <= _TALLEST * abs(up[side]):
        return box
    ends = sorted((origin[side] + _ABOVE * up[side], origin[side] - _BELOW * up[side]))
    ink = drawn_box()
    if ink is not None:
        drawn = (ink.x0, ink.x1) if across else (ink.y0, ink.y1)
        slack = 0.5 * abs(up[side])
        if drawn[0] < ends[0] - slack or drawn[1] > ends[1] + slack:
            return box  # the letter is as large as stated, so it is the font size that is odd
    if across:
        return Box(ends[0], box.y0, ends[1], box.y1)
    return Box(box.x0, ends[0], box.x1, ends[1])


def _read_style(raw: Any, handle: Any, angle: int) -> _Style:
    if not handle:
        return _Style(False, False, False, angle)
    font = raw.FPDFTextObj_GetFont(handle)
    name, weight, slant = "", 0, ctypes.c_int(0)
    if font:
        size = raw.FPDFFont_GetBaseFontName(font, None, 0)
        buffer = ctypes.create_string_buffer(max(1, size))
        raw.FPDFFont_GetBaseFontName(font, buffer, size)
        name = buffer.value.decode("utf-8", "replace").rpartition("+")[2].casefold()
        weight = raw.FPDFFont_GetWeight(font)
        raw.FPDFFont_GetItalicAngle(font, slant)
    mode = raw.FPDFTextObj_GetTextRenderMode(handle)
    # Font files often state a wrong weight. The name is more reliable.
    named = any(k in name for k in ("bold", "black", "heavy", "demi"))
    plain = any(k in name for k in ("regular", "roman", "light", "book", "medium"))
    bold = named or mode == 2 or (weight >= 650 and not plain)
    italic = slant.value != 0 or "italic" in name or "oblique" in name
    return _Style(bold, italic, mode == 3, angle, mode in {3, 7} or _is_pale(raw, handle))


def _is_pale(raw: Any, handle: Any) -> bool:
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    if not raw.FPDFPageObj_GetFillColor(handle, red, green, blue, alpha):
        return False
    return alpha.value < 40 or min(red.value, green.value, blue.value) > 215


def _count_unseen(page: Any, chars: list[_Char], width: float, height: float) -> int:
    """Count the letters that leave no mark on the page, such as white ones on white paper.

    Pale letters on a dark ground can be read, so the page is drawn and looked at. That is
    done only where some letters are pale or tiny.
    """
    doubtful = [
        c for c in chars if c.text.isalnum() and (c.style.pale or c.box.y1 - c.box.y0 < _TINY)
    ][:_MOST_LOOKED_AT]
    if not doubtful:
        return 0
    scale = min(2.0, 3000 / max(width, height, 1.0))
    bitmap = page.render(scale=scale, grayscale=True)
    try:
        ink, line, wide, high = bytes(bitmap.buffer), bitmap.stride, bitmap.width, bitmap.height
        step = bitmap.n_channels
    finally:
        bitmap.close()

    def is_seen(box: Box) -> bool:
        left, right = max(0, int(box.x0 * scale)), min(wide, int(box.x1 * scale) + 1)
        rows = range(max(0, int(box.y0 * scale)), min(high, int(box.y1 * scale) + 1))
        around = b"".join(ink[y * line + left * step : y * line + right * step] for y in rows)
        return bool(around) and max(around) - min(around) > _CONTRAST

    return sum(c.box.y1 - c.box.y0 < _TINY or not is_seen(c.box) for c in doubtful)


def _words(chars: list[_Char], page: int, *, stray: bool = False) -> list[Word]:
    words: list[Word] = []
    run: list[_Char] = []
    if not stray:
        chars = _in_order(chars)

    def close() -> None:
        if not run:
            return
        text = "".join(c.text for c in run)
        letters = [c for c in run if c.text.isalnum()] or run
        words.append(
            Word(
                text,
                min(c.box.x0 for c in run),
                min(c.box.y0 for c in run),
                max(c.box.x1 for c in run),
                max(c.box.y1 for c in run),
                sorted(c.base for c in run)[len(run) // 2],
                sorted(c.size for c in run)[len(run) // 2],
                page,
                bold=sum(c.style.bold for c in letters) * 2 > len(letters),
                italic=sum(c.style.italic for c in letters) * 2 > len(letters),
                soft_hyphen=run[-1].hyphen,
            )
        )
        run.clear()

    for char, loose in zip(chars, _letter_spacing(chars), strict=True):
        if not char.text.strip():
            close()
            continue
        if run and not stray:
            last = run[-1]
            size = max(last.size, char.size, 1.0)
            gap = char.box.x0 - last.box.x1
            raised = char.size < 0.8 * last.size and last.base - char.base > 0.12 * last.size
            shared = char.box == last.box  # letters of one ligature
            if not shared and (
                gap > loose + (0.03 if char.spaced and not loose else 0.17) * size
                or gap < -0.6 * size
                or abs(char.base - last.base) > 0.3 * size
                or raised
            ):
                close()
        run.append(char)
    close()
    return _with_raised_ends(words)


_ORDINAL: Final = re.compile(r"(?:st|nd|rd|th)\b.*")
_UNIT: Final = re.compile(r".*(?:^|\d)(?:[kcm]?m|ft|in)")


def _in_order(chars: list[_Char]) -> list[_Char]:
    """Sort the letters of lines that the file does not store from left to right."""
    out: list[_Char] = []
    start = 0
    for end in range(1, len(chars) + 1):
        if end < len(chars) and abs(chars[end].base - chars[end - 1].base) < 0.1:
            continue
        line = chars[start:end]
        back = sum(b.box.x0 < a.box.x0 - 0.3 * a.size for a, b in pairwise(line))
        if back:
            placed = sorted(line, key=lambda c: c.box.x0)
            letters = [c for c in placed if c.text.strip()]
            clash = sum(
                b.box.x0 < (a.box.x0 + a.box.x1) / 2 and a.box != b.box
                for a, b in pairwise(letters)
            )
            if clash <= 0.1 * len(letters):  # or else two texts lie on top of each other
                line = [replace(c, spaced=False) for c in placed]
        out += line
        start = end
    return out


def _letter_spacing(chars: list[_Char]) -> list[float]:
    """Return the extra space between letters at each character, for text set wide apart."""
    out = [0.0] * len(chars)
    start = 0
    for end in range(1, len(chars) + 1):
        if end < len(chars):
            last, char = chars[end - 1], chars[end]
            if (
                abs(char.base - last.base) < 0.3 * max(last.size, char.size)
                and char.box.x0 > last.box.x0
            ):
                continue
        line = chars[start:end]
        gaps = [
            (b.box.x0 - a.box.x1) / max(a.size, b.size)
            for a, b in pairwise(line)
            if a.text.strip() and b.text.strip() and a.box != b.box
        ]
        if len(gaps) >= 3:
            usual = middle(gaps)
            even = sum(abs(g - usual) < 0.12 for g in gaps) >= 0.7 * len(gaps)
            if 0.08 < usual < 0.7 and even:
                out[start:end] = [usual * max(c.size for c in line)] * len(line)
        start = end
    return out


def _with_raised_ends(words: list[Word]) -> list[Word]:
    """Put back the raised letters of ``15th`` and ``km²``, which are not footnote marks."""
    out: list[Word] = []
    for word in words:
        last = out[-1] if out else None
        if last and word.size < 0.8 * last.size and abs(word.x0 - last.x1) < 0.2 * last.size:
            ordinal = last.text[-1].isdigit() and _ORDINAL.fullmatch(word.text)
            power = word.text in {"2", "3"} and _UNIT.fullmatch(last.text)
            if ordinal or power:
                last.text += {"2": "\u00b2", "3": "\u00b3"}.get(word.text, word.text)
                last.x1 = word.x1
                continue
        out.append(word)
    return out


def _read_objects(raw: Any, page: Any, shown: Affine) -> tuple[list[Rule], float, bool, int, int]:
    rules: list[Rule] = []
    pictures = 0.0
    covered = False
    drawings = seen = 0
    for item, place in _objects(raw, page, shown):
        seen += 1
        kind = raw.FPDFPageObj_GetType(item)
        if kind == raw.FPDF_PAGEOBJ_TEXT:
            covered = False
        elif kind == raw.FPDF_PAGEOBJ_PATH:
            lines = _path_rules(raw, item, place)
            rules += lines
            drawings += not lines
        elif kind == raw.FPDF_PAGEOBJ_IMAGE:
            box = _bounds(raw, item, place)
            if box:
                covered = True
                pictures += max(0.0, box.x1 - box.x0) * max(0.0, box.y1 - box.y0)
                if min(box.x1 - box.x0, box.y1 - box.y0) < _THIN:
                    rules.append(Rule(*box))
    return _joined(rules), pictures, covered, drawings, seen


def _objects(raw: Any, page: Any, shown: Affine) -> Iterator[tuple[Any, Affine]]:
    budget = _MAX_OBJECTS
    todo = [
        (raw.FPDFPage_GetObject(page, i), shown, 0)
        for i in range(min(budget, raw.FPDFPage_CountObjects(page)))
    ]
    todo.reverse()
    while todo and budget:
        budget -= 1
        item, place, depth = todo.pop()
        if raw.FPDFPageObj_GetType(item) == raw.FPDF_PAGEOBJ_FORM:
            if depth < _MAX_DEPTH:
                inner = _matrix(raw, item).then(place)
                count = min(budget, raw.FPDFFormObj_CountObjects(item))
                todo += [
                    (raw.FPDFFormObj_GetObject(item, i), inner, depth + 1) for i in range(count)
                ]
            continue
        yield item, place


def _matrix(raw: Any, item: Any) -> Affine:
    m = raw.FS_MATRIX()
    if not raw.FPDFPageObj_GetMatrix(item, m):
        return Affine()
    return Affine(m.a, m.b, m.c, m.d, m.e, m.f)


def _bounds(raw: Any, item: Any, place: Affine) -> Box | None:
    left, low, right, top = (ctypes.c_float() for _ in range(4))
    if not raw.FPDFPageObj_GetBounds(item, left, low, right, top):
        return None
    return place.box(left.value, low.value, right.value, top.value)


def _path_rules(raw: Any, item: Any, place: Affine) -> list[Rule]:
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    raw.FPDFPath_GetDrawMode(item, fill, stroke)
    if not fill.value and not stroke.value:
        return []
    box = _bounds(raw, item, place)
    if box is None:
        return []
    wide, high = box.x1 - box.x0, box.y1 - box.y0
    if min(wide, high) <= _THIN:
        return [Rule(*box)] if max(wide, high) > 4 else []
    count = raw.FPDFPath_CountSegments(item)
    if not stroke.value and count <= 6:
        return []  # a shaded area, not a line
    if count > 400:
        return []  # a drawing
    matrix = _matrix(raw, item).then(place)
    rules: list[Rule] = []
    start = here = (0.0, 0.0)
    x, y = ctypes.c_float(), ctypes.c_float()
    for i in range(count):
        segment = raw.FPDFPath_GetPathSegment(item, i)
        raw.FPDFPathSegment_GetPoint(segment, x, y)
        point = matrix.point(x.value, y.value)
        kind = raw.FPDFPathSegment_GetType(segment)
        if kind == raw.FPDF_SEGMENT_MOVETO:
            start = point
        elif kind == raw.FPDF_SEGMENT_LINETO:
            rules += _edge(here, point)
        if raw.FPDFPathSegment_GetClose(segment):
            rules += _edge(point, start)
        here = point
    return rules


def _edge(a: tuple[float, float], b: tuple[float, float]) -> list[Rule]:
    box = Box(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
    wide, high = box.x1 - box.x0, box.y1 - box.y0
    return [Rule(*box)] if min(wide, high) <= 1 and max(wide, high) > 4 else []


def _joined(rules: list[Rule]) -> list[Rule]:
    """Join pieces of the same printed line, such as dashes and per-cell borders."""
    out: list[Rule] = []
    across = sorted((r for r in rules if r.horizontal), key=lambda r: (round(r.y0 + r.y1), r.x0))
    down = sorted((r for r in rules if not r.horizontal), key=lambda r: (round(r.x0 + r.x1), r.y0))
    for rule in across:
        last = out[-1] if out else None
        if last and abs(last.y0 + last.y1 - rule.y0 - rule.y1) < 3 and rule.x0 - last.x1 < 3:
            last.x1 = max(last.x1, rule.x1)
        else:
            out.append(Rule(rule.x0, rule.y0, rule.x1, rule.y1))
    fence = len(out)
    for rule in down:
        last = out[-1] if len(out) > fence else None
        if last and abs(last.x0 + last.x1 - rule.x0 - rule.x1) < 3 and rule.y0 - last.y1 < 3:
            last.y1 = max(last.y1, rule.y1)
        else:
            out.append(Rule(rule.x0, rule.y0, rule.x1, rule.y1))
    return out


def _underline(words: list[Word], rules: list[Rule]) -> list[Rule]:
    """Mark underlined words. Return the lines that are not underlines."""
    kept: list[Rule] = []
    for rule in rules:
        used = False
        if rule.horizontal:
            touched = [
                w
                for w in words
                if -0.08 * w.size <= rule.y0 - w.base <= 0.28 * w.size
                and min(w.x1, rule.x1) - max(w.x0, rule.x0) > 0.6 * (w.x1 - w.x0)
            ]
            if touched:
                left, right = min(w.x0 for w in touched), max(w.x1 for w in touched)
                # The border of a table cell also runs under words, but it goes on past them.
                used = rule.x0 > left - 3 and rule.x1 < right + 3
                if used:
                    for word in touched:
                        word.underline = True
        if not used:
            kept.append(rule)
    return kept
