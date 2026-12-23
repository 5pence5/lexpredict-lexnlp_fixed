"""Page segmentation for English.

``get_page_spans`` and ``get_pages`` read the marks which page breaks leave in a text: form
feeds, ``<PAGE>`` tags, page numbers which count up, and ruled lines. ``get_model_pages`` is
the classifier of LexNLP 2.3 and earlier, which finds little but ``<PAGE>`` tags.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os
import re
import string
import unicodedata
from collections.abc import Generator, Iterator, Sequence
from itertools import pairwise
from statistics import median
from typing import Final, NamedTuple

# Packages
import pandas

# Project imports
from lexnlp.ml.model_io import lazy_bundled_model
from lexnlp.nlp.en.segments.utils import build_document_distribution, feature_lines_count, normalize_line_endings

# Setup module path


MODULE_PATH = os.path.dirname(os.path.abspath(__file__))

# Load segmenters
PAGE_SEGMENTER_MODEL = lazy_bundled_model(os.path.join(MODULE_PATH, "./page_segmenter.pickle"))


def build_page_break_features(
    lines, line_id, line_window_pre, line_window_post, characters=string.printable, include_doc=None
):
    """
    Build a feature vector for a given line ID with given parameters.
    """
    # Feature vector
    feature_vector = {}

    # Check start offset
    if line_id < line_window_pre:
        line_window_pre = line_id

    # Check final offset
    if (line_id + line_window_post) >= len(lines):
        line_window_post = len(lines) - line_window_post - 1

    # Iterate through window
    for i in range(-line_window_pre, line_window_post + 1):
        try:
            line = lines[line_id + i]
        except IndexError:
            continue

        # Count length
        feature_vector[f"line_len_{i}"] = len(line)

        # Count characters
        feature_vector[f"line_n_alpha_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("L")])
        feature_vector[f"line_n_number_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("N")])
        feature_vector[f"line_n_punct_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("P")])
        feature_vector[f"line_n_whitespace_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("Z")])

    # Simple checks
    line = lines[line_id]
    line_stripped = line.strip()
    len_line_stripped = len(line_stripped)
    feature_vector["page"] = 1 if "page" in line else 0
    feature_vector["PAGE"] = 1 if "PAGE" in line else 0
    feature_vector["Page"] = 1 if "Page" in line else 0
    feature_vector["sw_page"] = 1 if line_stripped.lower().startswith("page") else 0
    feature_vector["sw_pg"] = 1 if line_stripped.lower().startswith("pg") else 0
    feature_vector["first_char_punct"] = (line_stripped[0] in string.punctuation) if len_line_stripped > 0 else False
    feature_vector["last_char_punct"] = (line_stripped[-1] in string.punctuation) if len_line_stripped > 0 else False
    feature_vector["first_char_number"] = (line_stripped[0] in string.digits) if len_line_stripped > 0 else False
    feature_vector["last_char_number"] = (line_stripped[-1] in string.digits) if len_line_stripped > 0 else False

    # Build character vector
    for character in characters:
        feature_vector[f"char_{character}"] = lines[line_id].count(character)

    # Add doc if requested
    if include_doc:
        feature_vector.update(include_doc)

    return feature_vector


def get_page_break_feature_names(
    lines_count: int, line_window_pre: int, line_window_post: int, characters=string.printable, include_doc=None
):
    """
    Build a feature vector for a given line ID with given parameters.
    """
    # Feature vector
    feature_vector = {
        "page",
        "PAGE",
        "Page",
        "sw_page",
        "sw_pg",
        "first_char_punct",
        "last_char_punct",
        "first_char_number",
        "last_char_number",
    }

    # Check start offset
    if lines_count - 1 < line_window_pre:
        line_window_pre = lines_count - 1

    # Check final offset
    if line_window_post >= lines_count:
        line_window_post = lines_count - line_window_post - 1

    # Iterate through window
    for i in range(-line_window_pre, line_window_post + 1):
        # Count length
        feature_vector.add(f"line_len_{i}")
        # Count characters
        feature_vector.add(f"line_n_alpha_{i}")
        feature_vector.add(f"line_n_number_{i}")
        feature_vector.add(f"line_n_punct_{i}")
        feature_vector.add(f"line_n_whitespace_{i}")

    # Build character vector
    for character in characters:
        feature_vector.add(f"char_{character}")

    # Add doc if requested
    if include_doc:
        feature_vector.update(set(include_doc.keys()))

    return feature_vector


def get_model_pages(text, window_pre=3, window_post=3, score_threshold=0.5) -> Generator:
    """
    Get pages from text with the classifier of LexNLP 2.3 and earlier.

    Kept to reproduce earlier results; ``get_pages`` is more accurate.
    :param text:
    :param window_pre:
    :param window_post:
    :param score_threshold:
    :return:
    """

    # Get document character distribution
    doc_distribution = build_document_distribution(normalize_line_endings(text))
    lines = text.splitlines()
    if not lines:
        return
    test_feature_data = []
    for line_id in range(len(lines)):
        test_feature_data.append(
            build_page_break_features(lines, line_id, window_pre, window_post, include_doc=doc_distribution)
        )

    # Predict page breaks
    column_names = list(
        get_page_break_feature_names(
            feature_lines_count(len(lines), window_pre, window_post),
            window_pre,
            window_post,
            include_doc=doc_distribution,
        )
    )
    column_names.sort()
    test_feature_df = pandas.DataFrame(test_feature_data, columns=column_names).fillna(-1)
    # Avoid pandas dtype deprecation noise in sklearn validation by passing a numpy array.
    test_predicted_lines = PAGE_SEGMENTER_MODEL.predict_proba(test_feature_df.to_numpy(dtype=float))
    predicted_df = pandas.DataFrame(test_predicted_lines, columns=["prob_false", "prob_true"])
    page_breaks = predicted_df.loc[predicted_df["prob_true"] >= score_threshold, :].index.tolist()

    if len(page_breaks) > 0:
        # Get first break
        pos0 = 0
        pos1 = page_breaks[0]
        yield "\n".join(lines[pos0:pos1])

        # Iterate through paragraph breaks
        for i in range(len(page_breaks) - 1):
            # Get breaks
            pos0 = page_breaks[i]
            pos1 = page_breaks[i + 1]
            # Get text
            page = "\n".join(lines[pos0:pos1])
            if len(page.strip()) > 1:
                yield page

        # Yield final page
        page = "\n".join(lines[page_breaks[-1] :])
        if len(page.strip()) > 1:
            yield page.strip()
    elif text.strip():
        # no page break: the text is a single page
        yield text


_PAGE_TAG: Final = re.compile(r"^[ \t]*<PAGE>", re.IGNORECASE | re.MULTILINE)
_LINE_END: Final = re.compile(r"\r\n|\n\r|\n|\r")
_PAGE_NUMBER: Final = re.compile(
    r"\s*(?P<open>[-–—]\s*|page\s+)?(?P<prefix>[A-Z]{1,2}-)?(?:(?P<digits>\d{1,4})|(?P<roman>[ivxl]{1,7}))"
    r"\s*(?:[-–—]|of\s+\d+)?\s*",
    re.IGNORECASE,
)
_RULE: Final = re.compile(r"\s*(?:-{70,}|_{70,}|={70,}|\*{70,})\s*")
_ROMAN: Final = re.compile(r"(?:xl|x{0,3})(?:ix|iv|v?i{0,3})")
_ROMAN_VALUES: Final = {"i": 1, "v": 5, "x": 10, "l": 50}
# Fewer characters than this between two numbers are rows of a table, not pages.
_SHORTEST_PAGE: Final = 300
_SHORTEST_USUAL_PAGE: Final = 1000


class _Line(NamedTuple):
    start: int
    end: int
    text: str


class _PageNumber(NamedTuple):
    line: int
    position: int
    style: str
    value: int


def _lines(text: str) -> list[_Line]:
    """The lines which are not blank. ``end`` is past the line break."""
    lines = []
    start = 0
    for m in _LINE_END.finditer(text):
        lines.append(_Line(start, m.end(), text[start : m.start()]))
        start = m.end()
    lines.append(_Line(start, len(text), text[start:]))
    return [line for line in lines if line.text.strip()]


def _page_number(line: _Line, index: int) -> _PageNumber | None:
    if len(line.text.strip()) > 20:
        return None
    m = _PAGE_NUMBER.fullmatch(line.text)
    if m is None:
        return None
    prefix = m["prefix"] or ""
    if m["digits"]:
        return _PageNumber(index, line.start, prefix, int(m["digits"]))
    roman = m["roman"].lower()
    if not _ROMAN.fullmatch(roman):
        return None
    values = [_ROMAN_VALUES[c] for c in roman] + [0]
    return _PageNumber(index, line.start, prefix + "roman", sum(-a if a < b else a for a, b in pairwise(values)))


def _longest_run(numbers: Sequence[_PageNumber]) -> list[int]:
    """Indexes of the longest run of numbers which count up; a run may miss up to two pages."""
    length: list[int] = []
    before: list[int | None] = []
    # The best run so far which ends in each number
    ends: dict[tuple[str, int], int] = {}
    for i, number in enumerate(numbers):
        best = None
        for step in (1, 2, 3):
            j = ends.get((number.style, number.value - step))
            if (
                j is not None
                and number.position - numbers[j].position >= _SHORTEST_PAGE
                and (best is None or length[j] - step > length[best] - (number.value - numbers[best].value))
            ):
                best = j
        length.append(1 if best is None else length[best] + 1)
        before.append(best)
        rival = ends.get((number.style, number.value))
        if rival is None or length[i] >= length[rival]:
            ends[number.style, number.value] = i
    run: list[int] = []
    i = length.index(max(length)) if length else None
    while i is not None:
        run.append(i)
        i = before[i]
    return run[::-1]


def _number_runs(numbers: Sequence[_PageNumber]) -> Iterator[list[_PageNumber]]:
    """Runs of page numbers. Exhibits often start to count again, so there can be several."""
    pending = [numbers]
    while pending:
        part = pending.pop()
        run = _longest_run(part)
        if len(run) >= 2:
            yield [part[i] for i in run]
            pending += [part[: run[0]], part[run[-1] + 1 :]]


def _breaks_from_numbers(lines: list[_Line]) -> Iterator[int]:
    numbers = [n for i, line in enumerate(lines) if (n := _page_number(line, i)) is not None]
    for run in _number_runs(numbers):
        distance = median(b.position - a.position for a, b in pairwise(run))
        if distance < _SHORTEST_USUAL_PAGE:
            continue
        before = run[0].position - lines[0].start
        ruled = any(n.line + 1 < len(lines) and _RULE.fullmatch(lines[n.line + 1].text) for n in run)
        at_the_top = run[0].value == 1 and before < distance / 10 and not ruled
        for number in run:
            if at_the_top:
                yield number.position
                continue
            last = number.line
            while last + 1 < len(lines) and _RULE.fullmatch(lines[last + 1].text):
                last += 1
            yield lines[last].end


def _breaks_from_rules(text: str, lines: list[_Line]) -> Iterator[int]:
    """
    Ruled lines after a page number, or with blank lines on both sides. The rules of tables and
    signatures have text next to them.
    """
    for i, line in enumerate(lines[1:-1], start=1):
        if _RULE.fullmatch(line.text) and (
            _page_number(lines[i - 1], i - 1) is not None
            or (
                _LINE_END.search(text, lines[i - 1].end, line.start)
                and len(_LINE_END.findall(text, line.end, lines[i + 1].start)) >= 2
            )
        ):
            yield line.end


def get_page_spans(text: str) -> Generator[tuple[int, int, str]]:
    """
    Get page spans (start, end, page) from text.

    The breaks come from form feeds. Without any, they come from ``<PAGE>`` tags, and without
    these from ruled lines between blank lines, or from page numbers on lines of their own which
    count up. A text without such marks is one page. Together the pages are the whole text,
    except for pages without any text.
    """
    if "\f" in text.strip():
        breaks = {m.end() for m in re.finditer("\f", text)}
    elif _PAGE_TAG.search(text):
        breaks = {m.start() for m in _PAGE_TAG.finditer(text)}
    else:
        lines = _lines(text)
        ruled = set(_breaks_from_rules(text, lines))
        numbered = set(_breaks_from_numbers(lines)) if lines else set()
        # Page numbers in a file with ruled lines mostly repeat them, or are in a table of contents
        breaks = ruled if 2 * len(ruled) > len(numbered) else numbered
    for start, end in pairwise(sorted({0, len(text), *breaks})):
        page = text[start:end]
        if page.strip():
            yield start, end, page


def get_pages(
    text: str,
    window_pre: int | None = None,
    window_post: int | None = None,
    score_threshold: float | None = None,
) -> Generator[str]:
    """
    Get pages from text. See ``get_page_spans``.

    ``window_pre``, ``window_post`` and ``score_threshold`` are settings of the earlier
    classifier. If any is given, the result is that of ``get_model_pages``.
    """
    if window_pre is None and window_post is None and score_threshold is None:
        for _, _, page in get_page_spans(text):
            yield page
        return
    yield from get_model_pages(
        text,
        window_pre=3 if window_pre is None else window_pre,
        window_post=3 if window_post is None else window_post,
        score_threshold=0.5 if score_threshold is None else score_threshold,
    )
