"""Paragraph segmentation for English.

``get_paragraph_spans`` reads the layout: blank lines, indents, clause numbers, and lines
which end long before the margin. ``get_model_paragraph_spans`` is the classifier of
LexNLP 2.3 and earlier, which needs blank lines and still joins many paragraphs.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# standard library imports
import os
import re
import string
import unicodedata
from collections.abc import Generator
from itertools import pairwise
from re import Pattern
from re import compile as re_compile
from typing import Final

# third-party imports
from pandas import DataFrame

# LexNLP
from lexnlp.ml.model_io import lazy_bundled_model
from lexnlp.nlp.en.segments.utils import build_document_line_distribution, normalize_line_endings

# Setup module path


MODULE_PATH = os.path.dirname(os.path.abspath(__file__))

# Load segmenters
PARAGRAPH_SEGMENTER_MODEL: Final = lazy_bundled_model(os.path.join(MODULE_PATH, "./paragraph_segmenter.pickle"))

# regular expression for newlines
RE_NEW_LINE: Final[Pattern] = re_compile(r"(?P<line>[^\r\n]*)((\r\n)|(\n\r)|\n|\r)")


def build_paragraph_break_features(
    lines: list[str],
    line_id: int,
    line_window_pre: int,
    line_window_post: int,
    characters=string.printable,
    include_doc=None,
) -> dict[str, int | bool]:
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
        feature_vector[f"line_lenstrip_{i}"] = len(line.strip())
        feature_vector[f"line_title_case_{i}"] = line == line.title()
        feature_vector[f"line_upper_case_{i}"] = line == line.upper()

        # Count characters
        feature_vector[f"line_n_alpha_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("L")])
        feature_vector[f"line_n_number_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("N")])
        feature_vector[f"line_n_punct_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("P")])
        feature_vector[f"line_n_whitespace_{i}"] = sum([1 for c in line if unicodedata.category(c).startswith("Z")])

    # Simple checks
    line = lines[line_id]
    line_stripped = line.strip()
    len_line_stripped = len(line_stripped)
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


def get_paragraph_break_feature_names(
    lines_count: int, line_window_pre: int, line_window_post: int, characters=string.printable, include_doc=None
) -> set[str]:
    """
    Build a feature vector for a given line ID with given parameters.
    """
    # Feature vector
    feature_vector: set[str] = {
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
        feature_vector.add(f"line_lenstrip_{i}")
        feature_vector.add(f"line_title_case_{i}")
        feature_vector.add(f"line_upper_case_{i}")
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


def splitlines_with_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    lines: list[str] = []
    spans: list[tuple[int, int]] = []
    if text is None:
        return lines, spans
    # Start from offset 0 so single-line inputs without newlines keep full text.
    last_line_end = 0
    # ``match`` and not ``finditer``, which looks for a line break again from every character of the last line.
    while m := RE_NEW_LINE.match(text, last_line_end):
        line = m.group("line")
        span = m.span()
        lines.append(line)
        spans.append(span)
        last_line_end = span[1]
    if last_line_end < len(text):
        lines.append(text[last_line_end : len(text)])
        spans.append((last_line_end, len(text)))
    return lines, spans


def _form_potential_paragraph(
    pos0: int,
    pos1: int | None,
    text: str,
    line_spans: list[tuple[int, int]],
) -> tuple[int, int, str] | None:
    """ """
    span: tuple[int, int] = (line_spans[pos0][0], line_spans[pos1][0] if pos1 is not None else len(text))
    paragraph = text[span[0] : span[1]]
    if len(paragraph.strip()) > 0:
        return span[0], span[1], paragraph


def _split_short_text_on_blank_lines(
    text: str,
    lines: list[str],
    line_spans: list[tuple[int, int]],
) -> Generator[tuple[int, int, str]]:
    """
    Split a text with fewer lines than the segmenter's window.

    Such a text cannot fill the model's input, and the model does not check: it
    reads whatever lies past the end of the row, so its answer is arbitrary. A
    blank line is the only paragraph break these texts can show.
    """
    visible = [i for i, line in enumerate(lines) if line.strip()]
    breaks = [line for previous, line in pairwise(visible) if line - previous > 1]
    for pos0, pos1 in zip([0, *breaks], [*breaks, None], strict=True):
        maybe_paragraph = _form_potential_paragraph(pos0, pos1, text, line_spans)
        if maybe_paragraph is not None:
            yield maybe_paragraph


def get_model_paragraph_spans(
    text: str,
    window_pre=3,
    window_post=3,
    score_threshold=0.5,
) -> Generator[tuple[int, int, str]]:
    """
    Get paragraph spans (start, end, paragraph) with the classifier of LexNLP 2.3 and earlier.

    Kept to reproduce earlier results; ``get_paragraph_spans`` is more accurate.

    Args:
        text (str):
            Input text whence to extract paragraphs.

        window_pre (int=3):
            The left-side line window distance.

        window_post (int=3):
            The right-side line window distance.

        score_threshold (float=0.5):
            The minimum probability a predicted paragraph break must meet in order
            to be considered a valid paragraph break.
    """
    # Get document character distribution
    doc_distribution: dict[str, float] = build_document_line_distribution(normalize_line_endings(text))
    lines, line_spans = splitlines_with_spans(text)
    if not lines:
        return
    if len(lines) <= max(window_pre, window_post):
        yield from _split_short_text_on_blank_lines(text, lines, line_spans)
        return
    feature_data: list[dict] = [
        build_paragraph_break_features(
            lines=lines,
            line_id=line_id,
            line_window_pre=window_pre,
            line_window_post=window_post,
            include_doc=doc_distribution,
        )
        for line_id in range(len(lines))
    ]

    # Predict page breaks
    column_names = list(
        get_paragraph_break_feature_names(
            lines_count=len(lines),
            line_window_pre=window_pre,
            line_window_post=window_post,
            include_doc=doc_distribution,
        )
    )
    column_names.sort()
    feature_df: DataFrame = DataFrame(feature_data, columns=column_names).fillna(-1).astype(int)

    try:
        # Avoid pandas dtype deprecation noise in sklearn validation by passing a numpy array.
        predicted_lines = PARAGRAPH_SEGMENTER_MODEL.predict_proba(feature_df.to_numpy())
        predicted_df: DataFrame = DataFrame(predicted_lines, columns=["prob_false", "prob_true"])
        paragraph_breaks = predicted_df.loc[predicted_df["prob_true"] >= score_threshold, :].index.tolist()

        if len(paragraph_breaks) > 0:
            # Get first break
            pos0 = 0
            pos1 = paragraph_breaks[0]

            maybe_paragraph = _form_potential_paragraph(pos0, pos1, text, line_spans)
            if maybe_paragraph is not None:
                yield maybe_paragraph

            # Iterate through section breaks
            for i in range(len(paragraph_breaks) - 1):
                # Get breaks
                pos0 = paragraph_breaks[i]
                pos1 = paragraph_breaks[i + 1]
                # Get text
                maybe_paragraph = _form_potential_paragraph(pos0, pos1, text, line_spans)
                if maybe_paragraph is not None:
                    yield maybe_paragraph

            # Yield final section
            pos0 = paragraph_breaks[-1]
            pos1 = None
            maybe_paragraph = _form_potential_paragraph(pos0, pos1, text, line_spans)
            if maybe_paragraph is not None:
                yield maybe_paragraph
        else:
            yield 0, len(text), text
    except ValueError as e:
        if "Number of features of the model must match the input" in str(e):
            yield 0, len(text), text
        else:
            raise e


_MARGIN_LIMIT: Final = 200
_PAGE_FURNITURE: Final = re.compile(
    r"[-–—]?\s*(?:[A-Z]-)?\d{1,4}(?:\s*[-–—])?|[ivxl]{1,6}|page\s+\d+(?:\s+of\s+\d+)?|<page>|[-_=*]{8,}",
    re.IGNORECASE,
)
_NUMBER: Final = (
    r"(?:\(?[a-z]{1,4}\)|\(?\d{1,3}\)|\d{1,3}(?:\.\d{1,3})*\.|\d{1,3}(?:\.\d{1,3})+|[A-Za-z]\.|[ivxlIVXL]+\."
    r"|(?:section|article|SECTION|ARTICLE|Section|Article)\s+(?:\d[\d.]*|[IVXL]+)[.:]?)"
)
_NUMBER_ONLY: Final = re.compile(rf"\s*{_NUMBER}\s*")
_NUMBERED: Final = re.compile(rf"\s*(?:{_NUMBER}|[•·●▪■◦○*–—-])\s*(?=[\w\"“(\[$]|$)")
_FIRST_WORD: Final = re.compile(r"\S+")
_CLOSED: Final = re.compile(r"[.;:!?][\"”’')\]]*\s*$|[;,]\s*(?:and|or|and/or)\s*$|\.{4,}\s*\d+\s*$")
_CLAUSE_CLOSED: Final = re.compile(r"[.;:!?,][\"”’')\]]*\s*$|[;,]\s*(?:and|or|and/or)\s*$")


def _indent(line: str) -> int:
    line = line.expandtabs(8)
    return len(line) - len(line.lstrip())


def _right_margin(lines: list[str]) -> int | None:
    """
    The column at which the lines are wrapped, or None if every line is a paragraph.

    A few lines, such as rows of a table, may stick out.
    """
    lengths = sorted(len(line.expandtabs(8).rstrip()) for line in lines)
    margin = lengths[int(0.95 * (len(lengths) - 1))] if len(lengths) > 20 else lengths[-1]
    return margin if margin <= _MARGIN_LIMIT else None


def _is_full(line: str, following: str, margin: int) -> bool:
    """Whether the first word of the next line would not have fitted on this one."""
    word = _FIRST_WORD.search(following)
    return len(line.expandtabs(8).rstrip()) + 1 + (len(word.group()) if word else 0) > margin


def _continues_over_gap(line: str, following: str, margin: int | None, page_break: bool) -> bool:
    """Whether a paragraph runs over blank lines, as it does at the end of a page."""
    if _NUMBERED.match(following):
        return False
    if _NUMBER_ONLY.fullmatch(line):
        return True
    if _CLAUSE_CLOSED.search(line):
        return False
    if following.lstrip()[0].islower():
        return True
    return page_break and margin is not None and _is_full(line, following, margin)


def _continues_on_next_line(line: str, following: str, after: str, margin: int | None) -> bool:
    """Whether two lines without a blank line between them are in the same paragraph."""
    numbered = _NUMBERED.match(following) is not None
    if not numbered and (_NUMBER_ONLY.fullmatch(line) or following.lstrip()[0].islower()):
        return True
    if margin is None:
        return False
    # If the next word fits, the writer ended the line. A line without closing punctuation gets
    # more room for doubt.
    closed = _CLOSED.search(line) is not None
    if not _is_full(line, following, margin - 2 if closed else int(0.85 * margin)):
        return False
    if _indent(following) >= _indent(line) + 2:
        # A first line is indented by itself; a hanging indent goes on.
        return not closed and (not after.strip() or _indent(after) > _indent(line))
    return not (closed and numbered)


def _paragraph_starts(lines: list[str]) -> list[int]:
    visible = [i for i, line in enumerate(lines) if line.strip()]
    if not visible:
        return []
    margin = _right_margin([lines[i] for i in visible])
    starts = [visible[0]]
    # The last line which is not page furniture, and the furniture after it
    last: int | None = None
    furniture: list[int] = []
    for position, i in enumerate(visible):
        line = lines[i]
        alone = (position == 0 or visible[position - 1] < i - 1 or bool(furniture)) and (
            position + 1 == len(visible) or visible[position + 1] > i + 1 or bool(furniture)
        )
        if _PAGE_FURNITURE.fullmatch(line.strip()) and (alone or line.strip()[0] in "-–—_=*<"):
            furniture.append(i)
            continue
        if last is not None:
            if not furniture and i == last + 1:
                after = lines[i + 1] if i + 1 < len(lines) else ""
                joined = _continues_on_next_line(lines[last], line, after, margin)
            else:
                joined = _continues_over_gap(lines[last], line, margin, page_break=bool(furniture))
            if not joined:
                starts.extend([*furniture, i])
        elif furniture:
            starts.extend([*furniture[1:], i])
        furniture = []
        last = i
    starts.extend(furniture if last is not None else furniture[1:])
    return starts


def get_paragraph_spans(
    text: str,
    window_pre: int | None = None,
    window_post: int | None = None,
    score_threshold: float | None = None,
) -> Generator[tuple[int, int, str]]:
    """
    Get paragraph spans (start, end, paragraph) from text.

    A paragraph ends at a blank line, unless the text goes on in the middle of a sentence, as
    it does at the end of a page. Without blank lines, it ends before a clause number or an
    indented line, and where the first word of the next line would still have fitted. Page
    numbers between paragraphs are paragraphs of their own.

    Args:
        text (str):
            Input text whence to extract paragraphs.

        window_pre, window_post, score_threshold:
            Settings of the earlier classifier. If any is given, the result is that of
            ``get_model_paragraph_spans``.
    """
    if window_pre is not None or window_post is not None or score_threshold is not None:
        yield from get_model_paragraph_spans(
            text,
            window_pre=3 if window_pre is None else window_pre,
            window_post=3 if window_post is None else window_post,
            score_threshold=0.5 if score_threshold is None else score_threshold,
        )
        return
    lines, line_spans = splitlines_with_spans(text)
    starts = [line_spans[i][0] for i in _paragraph_starts(lines)]
    if starts:
        starts[0] = 0
    for start, end in pairwise([*starts, len(text)]):
        yield start, end, text[start:end]


def get_paragraph_span_list(
    text: str,
    window_pre: int | None = None,
    window_post: int | None = None,
    score_threshold: float | None = None,
) -> list[tuple[int, int, str]]:
    """
    Get a list of paragraph spans (start, end, paragraph) from text.

    Args:
        text (str):
            Input text whence to extract paragraphs.

        window_pre, window_post, score_threshold:
            See ``get_paragraph_spans``.
    """
    return list(
        get_paragraph_spans(
            text=text,
            window_pre=window_pre,
            window_post=window_post,
            score_threshold=score_threshold,
        )
    )


def get_paragraphs(
    text: str,
    window_pre: int | None = None,
    window_post: int | None = None,
    score_threshold: float | None = None,
) -> Generator[str]:
    """
    Get paragraphs from text.

    Args:
        text (str):
            Input text whence to extract paragraphs.

        window_pre, window_post, score_threshold:
            See ``get_paragraph_spans``.
    """
    for _, _, paragraph in get_paragraph_spans(
        text=text,
        window_pre=window_pre,
        window_post=window_post,
        score_threshold=score_threshold,
    ):
        yield paragraph


def get_paragraph_list(
    text: str,
    window_pre: int | None = None,
    window_post: int | None = None,
    score_threshold: float | None = None,
) -> list[str]:
    """
    Get a list of paragraphs from text.

    Args:
        text (str):
            Input text whence to extract paragraphs.

        window_pre, window_post, score_threshold:
            See ``get_paragraph_spans``.
    """
    return list(
        get_paragraphs(
            text=text,
            window_pre=window_pre,
            window_post=window_post,
            score_threshold=score_threshold,
        )
    )
