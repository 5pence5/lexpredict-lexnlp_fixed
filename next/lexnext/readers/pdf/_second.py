"""Compares the reading of a page with a second one, made by a model that sees the whole page.

Such a model reads bad scans better, because it knows what words and amounts look
like. For the same reason it can write what was never there, and it does not say
where on the page a word is. So the first reading stays the frame: every word
keeps its place, and the second reading may only say what is written there.

Where both agree, the word is as good as sure. Where they differ, the better
reading is taken and marked as doubtful, with the other one kept beside it.
"""

from __future__ import annotations

import html
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Final
from unicodedata import category

from ._amounts import mend, mended
from .ocr import OcrWord, between

_AGREED: Final = 0.999
_SURE: Final = 0.7
_LOOKS: Final = str.maketrans("\u2018\u2019\u201c\u201d\u2013\u2014\u2022\u00b7", "''\"\"--..")
_NEAR: Final = 40
_LEAST_LIKE_LINE: Final = 0.45
_LEAST_ALIKE: Final = 0.3
_LEAST_ALIKE_NUMBERS: Final = 0.65
_NEGATION: Final = re.compile(
    r"\b(?:no|not|never|neither|nor|without|unless|except|"
    r"(?:can|could|may|must|shall|should|would|will|do|does|did)not)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
_CURRENCY_CODE: Final = re.compile(r"(?<![A-Za-z])[A-Z]{3}\s*\d|\d\s*[A-Z]{3}(?![A-Za-z])")
_ONE_DOUBTS: Final = 0.85
"""The most that a word can be trusted when the second reading does not have it."""
_MARKUP: Final = re.compile(
    r"<[^<>]{1,200}>|\||\*\*|^#+ "  # tables, bold, headings
    r"|\\[()]|\\(?=[$%&])|\^\{(?=\w+\})|(?<=\^\{\w)\}|(?<=\^\{\w\w)\}",  # formulas
    re.MULTILINE,
)
_MOST_CELLS: Final = 40_000


@dataclass(frozen=True, slots=True)
class Said:
    """A word that the second reader wrote."""

    text: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Clash:
    """A place where the readings differ: words ``start:end`` of the first, and both texts."""

    start: int
    end: int
    first: str
    second: str
    confidence: float


def said_words(pieces: Sequence[tuple[str, float]]) -> list[Said]:
    """Turn the tokens of a model, with their probabilities, into words without markup."""
    text = "".join(p for p, _ in pieces)
    sure = [s for p, s in pieces for _ in p]
    blank = list(text)
    for found in _MARKUP.finditer(text):
        for i in range(*found.span()):
            blank[i] = " " if found[0][0] in "<|" else "\0"
    out = []
    for found in re.finditer(r"\S+", "".join(blank)):
        word = html.unescape(found[0].replace("\0", ""))
        if word:
            out.append(Said(mended(word), min(sure[found.start() : found.end()])))
    return out


def clashes(words: Sequence[OcrWord], other: Sequence[Said]) -> tuple[set[int], list[Clash]]:
    """Return the numbers of the words that both readings share, and where they differ."""
    grouped: dict[int, list[int]] = defaultdict(list)
    for i, word in enumerate(words):
        grouped[word.line].append(i)
    lines = list(grouped.values())
    places: dict[str, list[int]] = defaultdict(list)
    for j, said in enumerate(other):
        places[_plain(said.text)].append(j)
    used: set[int] = set()
    shared: set[int] = set()
    out: list[Clash] = []
    spans: dict[int, tuple[int, int]] = {}
    # Long lines first, since a short one such as "5%" fits in many places. Lines that share
    # no word with the second reading come last, and go where their neighbours leave a gap.
    order = sorted(range(len(lines)), key=lambda n: -sum(len(words[i].text) for i in lines[n]))
    for voted in (True, False):
        for n in order:
            if n in spans:
                continue
            line = lines[n]
            low, high = _between_neighbours(n, spans, len(other))
            if voted:
                start = _place([words[i] for i in line], places, used, (low, high))
            else:
                near = [
                    j
                    for j in range(max(0, low - _NEAR), min(len(other), high + _NEAR))
                    if j not in used
                ]
                start = _likest([words[i].text for i in line], other, near, low)
            if start is None:
                continue
            window = range(max(0, start - 3), min(len(other), start + len(line) + 6))
            if not voted:
                window = range(start, min(len(other), start + len(line)))
            free = [j for j in window if j not in used]
            pairs = _pairs([words[i].text for i in line], [other[j].text for j in free])
            placed: list[int] = []
            for ours, theirs in pairs:
                mine = [line[k] for k in ours]
                yours = [free[k] for k in theirs]
                # A replacement covers a slice. It cannot bridge a word with no
                # matched letters, a word from a different line, or an occupied box.
                if mine[-1] - mine[0] + 1 != len(mine) or yours[-1] - yours[0] + 1 != len(yours):
                    continue
                first = " ".join(words[i].text for i in mine)
                second = " ".join(other[j].text for j in yours)
                placed.extend(yours)
                used.update(yours)
                if _plain(first) == _plain(second) and len(mine) == len(yours):
                    shared.update(mine)
                elif _alike(first, second):
                    sure = min(other[j].confidence for j in yours)
                    out.append(Clash(mine[0], mine[-1] + 1, first, second, sure))
            if placed:
                spans[n] = (placed[0], placed[-1] + 1)
    return shared, sorted(out, key=lambda c: c.start)


def _plain(text: str) -> str:
    return "".join(text.translate(_LOOKS).split())


def _alike(first: str, second: str) -> bool:
    """Return whether two texts can be readings of the same print."""
    a, b = _plain(first), _plain(second)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() > _LEAST_ALIKE


def _well_grouped(text: str) -> bool:
    return re.fullmatch(r"\W*[$\u00a3\u20ac]\d{1,3}(,\d{3})+(\.\d{2})?\W*", text) is not None


def _marks(text: str) -> list[str]:
    """Keep signs, units and decimal places while allowing grouped thousands."""
    clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", _plain(text))
    return [re.sub(r"\d", "0", m) for m in re.findall(r"[-+\u2212()/%\u2030]|[.,]\d+", clean)]


def _has_currency(text: str) -> bool:
    return any(category(c) == "Sc" for c in text) or _CURRENCY_CODE.search(text) is not None


def _strange(first: str, second: str) -> bool:
    """Keep the first reading if the change could reverse a duty or rescale an amount."""
    if bool(_NEGATION.search(first)) != bool(_NEGATION.search(second)):
        return True
    a, b = _digits(first), _digits(second)
    if not a:
        # A short glyph such as S% may be 5%. A word like USD by itself
        # gives no evidence for the amount in USD45.
        return bool(b) and (len(b) > 2 or sum(c.isalpha() for c in first) > 2)
    if not b or _marks(first) != _marks(second):
        return True
    if _has_currency(first) and not _has_currency(second):
        return True
    if len(a) != len(b):
        # A dollar sign on a fax is often read as a leading five.
        return not (a == "5" + b and "$" in second and "$" not in first)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() < _LEAST_ALIKE_NUMBERS


def _digits(text: str) -> str:
    return "".join(c for c in text if c.isdigit())


def _between_neighbours(line: int, spans: dict[int, tuple[int, int]], size: int) -> tuple[int, int]:
    """Return where a line should be, going by the nearest lines that have a place."""
    low = next((spans[n][1] for n in range(line - 1, -1, -1) if n in spans), 0)
    after = [n for n in spans if n > line]
    high = spans[min(after)][0] if after else size
    return low, max(low, high)


def _likest(
    line: Sequence[str], other: Sequence[Said], near: Sequence[int], low: int
) -> int | None:
    """Find the words that look most like a line that has no word in common with them."""
    text = _plain("".join(line))
    best, found = _LEAST_LIKE_LINE, None
    for j in near:
        there = _plain("".join(s.text for s in other[j : j + len(line)]))
        like = SequenceMatcher(None, text, there, autojunk=False).ratio()
        if (like := like - abs(j - low) / 200) > best:
            best, found = like, j
    return found


def _place(
    line: Sequence[OcrWord],
    places: dict[str, list[int]],
    used: set[int],
    gap: tuple[int, int],
) -> int | None:
    """Find where in the second reading a line starts, by a vote of its words.

    A word that the page has only once, such as a date, counts for more than one
    that is in every clause. Places between the neighbours of the line count double.
    """
    votes: dict[int, float] = defaultdict(float)
    for k, word in enumerate(line):
        found = places.get(_plain(word.text), [])
        for j in found:
            if j not in used:
                votes[j - k] += len(word.text) / len(found) ** 2
    if not votes:
        return None
    low, high = gap
    total = {
        v: (sum(votes.get(v + d, 0) for d in (-2, -1, 0, 1, 2)) + w) * (2 if low <= v < high else 1)
        for v, w in votes.items()
    }
    return max(0, max(total, key=lambda v: (total[v], -abs(v - low))))


def _pairs(ours: list[str], theirs: list[str]) -> list[tuple[list[int], list[int]]]:
    """Match the words of a line with words of the second reading, letter by letter."""
    a = [(c, i) for i, w in enumerate(ours) for c in _plain(w)]
    b = [(c, j) for j, w in enumerate(theirs) for c in _plain(w)]
    if not a or not b or len(a) * len(b) > _MOST_CELLS:
        return []
    links = _letters_matched([c for c, _ in a], [c for c, _ in b])
    joined: dict[int, set[int]] = defaultdict(set)
    for x, y in links:
        if a[x][0] == b[y][0]:
            joined[a[x][1]].add(b[y][1])
    out: list[tuple[list[int], list[int]]] = []
    for i in sorted(joined):
        them = joined[i]
        if out and them & set(out[-1][1]):
            out[-1] = ([*out[-1][0], i], sorted({*out[-1][1], *them}))
        else:
            out.append(([i], sorted(them)))
    return out


def _letters_matched(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Align two texts. Letters before and after the match in ``b`` cost nothing."""
    gap, wrong, right = -1.0, -0.9, 1.0
    score = [[0.0] * (len(b) + 1)]
    for x, letter in enumerate(a, 1):
        above = score[-1]
        row = [gap * x]
        for y, other in enumerate(b, 1):
            row.append(
                max(
                    above[y - 1] + (right if letter == other else wrong),
                    above[y] + gap,
                    row[-1] + gap,
                )
            )
        score.append(row)
    x, y = len(a), max(range(len(b) + 1), key=lambda k: score[-1][k])
    out: list[tuple[int, int]] = []
    while x and y:
        here = score[x][y]
        if here == score[x - 1][y - 1] + (right if a[x - 1] == b[y - 1] else wrong):
            x, y = x - 1, y - 1
            out.append((x, y))
        elif here == score[x - 1][y] + gap:
            x -= 1
        else:
            y -= 1
    return out[::-1]


def settle(words: Sequence[OcrWord], other: Sequence[Said]) -> list[OcrWord]:
    """Return the words of a page after a comparison with the second reading."""
    words = mend(words)
    shared, differ = clashes(words, other)
    out = [
        replace(w, confidence=max(w.confidence, _AGREED)) if i in shared else w
        for i, w in enumerate(words)
    ]
    if 2 * len(shared) > len(words):  # the model did read this page
        met = shared.union(*(range(c.start, c.end) for c in differ))
        for i, word in enumerate(words):
            if i not in met:
                out[i] = replace(word, confidence=min(word.confidence, _ONE_DOUBTS))
    for clash in reversed(differ):
        mine = out[clash.start : clash.end]
        out[clash.start : clash.end] = _settled(mine, clash)
    return out


def _settled(mine: list[OcrWord], clash: Clash) -> list[OcrWord]:
    ours = min(w.confidence for w in mine)
    same = _plain(clash.first) == _plain(clash.second)
    if not same and (
        _strange(clash.first, clash.second)
        or (clash.confidence < _SURE and clash.confidence < ours)
    ):
        return [replace(w, confidence=min(w.confidence, 0.6), other=clash.second) for w in mine]
    if (
        _well_grouped(clash.first)
        and not _well_grouped(clash.second)
        and _digits(clash.first) == _digits(clash.second)
    ):
        # A comma loses its tail on a fax, and a full stop does not grow one.
        return [
            replace(w, confidence=min(w.confidence, _ONE_DOUBTS), other=clash.second) for w in mine
        ]
    texts = clash.second.split()
    sure = clash.confidence
    if same:  # only the spaces differ
        sure = _AGREED
    elif _digits(clash.first) or _digits(clash.second):
        # Even with identical digits the two currencies can disagree.
        sure = min(sure, _ONE_DOUBTS)
    if len(texts) == len(mine):
        return [
            w if _plain(w.text) == _plain(t) else replace(w, text=t, confidence=sure, other=w.text)
            for w, t in zip(mine, texts, strict=True)
        ]
    first, last = mine[0].corners, mine[-1].corners
    whole = (first[0], last[1], last[2], first[3])
    total = len(" ".join(texts))
    out: list[OcrWord] = []
    at = 0
    for text in texts:
        x0, x1 = at / total, (at + len(text)) / total
        corners = tuple(between(whole, x, y) for x, y in ((x0, 0), (x1, 0), (x1, 1), (x0, 1)))
        out.append(replace(mine[0], text=text, confidence=sure, corners=corners, other=clash.first))
        at += len(text) + 1
    return out
