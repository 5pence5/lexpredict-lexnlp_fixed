# pylint: disable=W0212

"""Sentence segmentation for English.

This module implements sentence segmentation in English using simple
machine learning classifiers.

Todo:
  * Standardize model (re-)generation
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os
import re
from collections.abc import Generator, Iterable
from functools import lru_cache
from typing import Any

# Packages
import nupunkt
from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktTrainer
from nupunkt.models import load_default_model

from lexnlp.extract.en.en_language_tokens import EnLanguageTokens
from lexnlp.ml.model_io import load_bundled_model

# Setup module path


MODULE_PATH = os.path.dirname(os.path.abspath(__file__))

# Abbreviations which are also ordinary words: most of the time "the Act." ends a sentence.
ORDINARY_WORDS = frozenset(
    [
        "accept",
        "act",
        "add",
        "advert",
        "affect",
        "build",
        "bull",
        "cent",
        "char",
        "class",
        "collect",
        "commend",
        "congress",
        "contempt",
        "contend",
        "content",
        "contradict",
        "convent",
        "direct",
        "discuss",
        "east",
        "even",
        "exalt",
        "found",
        "fund",
        "herb",
        "idol",
        "intellect",
        "invent",
        "iron",
        "jam",
        "lab",
        "lament",
        "leg",
        "let",
        "man",
        "mass",
        "metaphor",
        "mineral",
        "myth",
        "north",
        "off",
        "oppress",
        "pass",
        "path",
        "pet",
        "petrol",
        "poet",
        "pop",
        "port",
        "predict",
        "print",
        "rich",
        "script",
        "select",
        "sing",
        "south",
        "span",
        "staff",
        "stand",
        "subscript",
        "suppress",
        "test",
        "treat",
        "vet",
        "west",
        "will",
        "writ",
    ]
)
# Punkt looks the abbreviations up in lower case and without the final dot
extra_abbreviations = {a.rstrip(".").lower() for a in EnLanguageTokens.abbreviations} - ORDINARY_WORDS
extra_abbreviations |= {"no", "l", "sec", "secs", "para", "paras", "exh", "sched"}


@lru_cache(maxsize=1)
def _bundled_punkt_model() -> PunktSentenceTokenizer:
    model = load_bundled_model(os.path.join(MODULE_PATH, "./sentence_segmenter.pickle"))
    model._params.abbrev_types.update(extra_abbreviations)
    return model


@lru_cache(maxsize=1)
def _sentence_tokenizer() -> nupunkt.PunktSentenceTokenizer:
    # A private instance: nupunkt.load("default") is shared, and abbreviations which other code
    # adds to it would change the results here.
    return load_default_model()


def __getattr__(name: str) -> Any:
    # Only the legacy splitter needs the bundled model, and it is slow to load.
    if name == "SENTENCE_SEGMENTER_MODEL":
        return _bundled_punkt_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


PRE_PROCESS_TEXT_REMOVE = re.compile(
    r"(?:^\s*\d+\s*$)"
    r"|(?:^\s*\<PAGE\>\s*(\d+)?\s*(\n|$))"
    r"|(?:^\s*(^.+)?[Pp][Aa][Gg][Ee]\s+\d+\s+[Oo][Ff]\s+\d+(.+)?$\s*(\n|$))"
    r"|(?:^\s+$)"
    r"|(?:^\s*i+\s*$)",
    re.MULTILINE,
)

# A blank line usually separates one sentence from another
BLANK_LINE = re.compile(r"\n\s*\n")

# "Something:       separated with spaces" or "Contents ........ 5": a row of a table or of a
# table of contents. The lookbehind lets a run match only from its start, which keeps it linear.
ROW_GAP = re.compile(r"(?<![ \t.])[ \t.]{5,}+(?=\S)")

WORD = re.compile(r"\w+")

# A clause number on its own: "8.", "4.4.", "Section 3.", "ARTICLE IV.", "(a)"
CLAUSE_NUMBER = re.compile(
    r"(?:(?:section|sec\.|article|clause|paragraph|part|item|§)\s*)?"
    r"(?:\d{1,3}(?:\.\d{1,3})*\.?|[ivxlc]{1,6}\.|[a-z]\.|\((?:\d{1,3}|[a-z]{1,4})\)\.?)",
    re.IGNORECASE,
)

# "as Exhibit A. The Company": the letter looks like an initial of a name, but it ends the
# sentence. Not at the start of a sentence, where "Exhibit A." is a heading.
LETTERED_PART = re.compile(
    r"(?<=[\w,(]\s)(?:annex|appendix|attachment|class|exhibit|form|part|regulation|rule|schedule|section|series|tranche)"
    r"\s+(?-i:[A-Z])\.(?=\s+(?-i:[A-Z]))",
    re.IGNORECASE,
)

# Not the start of a name such as iMedicor or i-Escrow
LOWER_CASE_WORD = re.compile(r"[a-z]{2,}(?![\w-])")

# A block which ends with one of these is complete, so the next one can't continue it
BLOCK_END = frozenset(".!?:;,\"')]}…”’»")


# are used in normalize_text for better splitting text on sentences
PRETOKENIZE_REPLACEMENTS = (("“", '"'), ("”", '"'))


def pre_process_document(text: str) -> str:
    """
    Pre-process text of the specified document before splitting it to the sentences.
    Removes obsolete formatting, page-splitting markers, page numbers e.t.c.
    :param text:
    :return:
    """
    if not text:
        return text
    return PRE_PROCESS_TEXT_REMOVE.sub("", text)


def _trim_span(span_text: str, span: tuple[int, int]) -> None | tuple[int, int]:
    stripped = span_text.strip()
    if not stripped:
        return None
    start = span[0] + len(span_text) - len(span_text.lstrip())
    return start, start + len(stripped)


def _is_noise(text: str) -> bool:
    """OCR artifacts: no words at all, or only words of one or two letters, like 'a bba af ag ah'"""
    return all(len(word) <= 2 and word.isalpha() for word in WORD.findall(text))


def _row_starts(text: str) -> Generator[int]:
    """Starts of the lines, except the first one, which look like a table row."""
    line_start = text.find("\n") + 1
    while line_start:
        next_start = text.find("\n", line_start) + 1
        line_end = next_start - 1 if next_start else len(text)
        if line_start < line_end and not text[line_start].isspace() and ROW_GAP.search(text, line_start + 1, line_end):
            yield line_start
        line_start = next_start


def _splitter_starts(text: str) -> list[int]:
    return sorted({m.start() + 1 for m in BLANK_LINE.finditer(text)}.union(_row_starts(text)))


def post_process_sentence(text: str, sent_span: tuple[int, int]) -> Generator[tuple[int, int], Any, Any]:
    """
    Post-process sentence span detected by PunktSentenceTokenizer by additionally extracting
    titles, table of contents entries and other short strings stayed separately between empty lines
    into separate sentences.
    :param text:
    :param sent_span:
    :return:
    """
    sent_start = sent_span[0]
    sent_end = sent_span[1]
    sent = text[sent_start:sent_end]

    prev_start = 0
    for full_match_start in _splitter_starts(sent):
        # If we found text splitter and there is some text between sentence start/prev splitter
        # and the new found splitter - yield it as a separate sentence.
        if full_match_start >= prev_start:
            span = (sent_start + prev_start, sent_start + full_match_start)
            span_text = text[span[0] : span[1]]
            if not _is_noise(span_text):
                span = _trim_span(span_text, span)
                if span:
                    yield span
            # Set cursor to the end of the found sentence splitting sequence
            prev_start = full_match_start

    # Yield the last piece of the original sentence: from the end of the last found
    # splitter til the end of the original sentence.
    if prev_start < len(sent):
        span = (sent_start + prev_start, sent_start + len(sent))
        span_text = text[span[0] : span[1]]
        if not _is_noise(span_text):
            span = _trim_span(span_text, span)
            if span:
                yield span


def normalize_text(text: str) -> str:
    """
    Simple text pre-processing: replacing "not-quite unicode" symbols
    by their common equivalents for better parsing sentences with
    get_sentence_span function.
    :param text: “U.S. Person” means any Person
    :return: "U.S. Person" means any Person
    """
    for orig, nc in PRETOKENIZE_REPLACEMENTS:
        text = text.replace(orig, nc)
    return text


def _continues_after(text: str, gap_start: int, gap_end: int) -> bool:
    """
    Whether a sentence runs over a blank line, as it does at a page break: the line before
    has no closing punctuation and the text after starts in lower case.
    """
    if gap_end >= len(text) or not text[gap_end].islower():
        return False
    before = text[text.rfind("\n", 0, gap_start) + 1 : gap_start].strip()
    return bool(before) and before[-1] not in BLOCK_END and any(c.isalpha() for c in before)


def _layout_blocks(text: str) -> Generator[tuple[int, int]]:
    """
    Parts of the text which no sentence crosses: paragraphs, headings and table rows.
    :param text: text with "\\n" line ends only
    """
    cuts = []
    for m in BLANK_LINE.finditer(text):
        gap_end = m.end()
        while gap_end < len(text) and text[gap_end].isspace():
            gap_end += 1
        if not _continues_after(text, m.start(), gap_end):
            cuts.append(m.start())
    cuts.extend(_row_starts(text))
    start = 0
    for cut in [*sorted(cuts), len(text)]:
        if text[start:cut].strip():
            yield start, cut
        start = cut


def _split_after_lettered_parts(text: str, spans: Iterable[tuple[int, int]]) -> Generator[tuple[int, int]]:
    for start, end in spans:
        for m in LETTERED_PART.finditer(text, start, end):
            yield start, m.end()
            start = m.end()
        yield start, end


def _join_fragments(text: str, offset: int, spans: Iterable[tuple[int, int]]) -> Generator[tuple[int, int]]:
    """
    Join the pieces of one block which are not sentences: a clause number goes with the text
    after it, "non-U.S." with the noun it describes, and a piece which starts with a lower case
    word with the text before it.
    :param text: the whole text
    :param offset: start of the block in the text
    :param spans: spans found in the block, relative to its start
    """
    pending: tuple[int, int] | None = None
    for piece_start, piece_end in spans:
        span = _trim_span(text[offset + piece_start : offset + piece_end], (offset + piece_start, 0))
        if span is None:
            continue
        if pending is not None:
            if (
                CLAUSE_NUMBER.fullmatch(text, *pending)
                or text[max(pending[0], pending[1] - 8) : pending[1]].lower() == "non-u.s."
                or (text[pending[1] - 1] == "." and LOWER_CASE_WORD.match(text, span[0]))
            ):
                span = pending[0], span[1]
            else:
                yield pending
        pending = span
    if pending is not None:
        yield pending


def get_sentence_span(text: str) -> Generator[tuple[int, int, str], Any, Any]:
    """
    Given a text, returns a list of the (start, end) spans of sentences
    in the text.

    Layout is decided here: a blank line or a table row ends a sentence, and a clause number
    stays with the heading or sentence it introduces. NUPunkt decides which of the full stops
    inside each block end a sentence.
    """
    if not text:
        return
    # Every replacement keeps the length, so the spans are valid for the original text
    text_unified = normalize_text(text).replace("\r\n", " \n").replace("\r", "\n")
    tokenizer = _sentence_tokenizer()
    for block_start, block_end in _layout_blocks(text_unified):
        block = text_unified[block_start:block_end]
        spans = _split_after_lettered_parts(block, tokenizer.span_tokenize(block))
        for start, end in _join_fragments(text_unified, block_start, spans):
            # Short but complete sentences such as "I do." are not noise
            if text_unified[end - 1] in ".!?" or not _is_noise(text_unified[start:end]):
                yield start, end, text[start:end]


def get_punkt_sentence_span(text: str) -> Generator[tuple[int, int, str], Any, Any]:
    """
    The sentence splitter of LexNLP 2.3 and earlier: the bundled Punkt model and
    post_process_sentence. Kept to reproduce earlier results; get_sentence_span is more accurate.
    """
    text_unified = normalize_text(text)
    for span in _bundled_punkt_model().span_tokenize(text_unified, realign_boundaries=True):
        for start, end in post_process_sentence(text, span):
            yield start, end, text[start:end]


def get_sentence_span_list(text) -> list[tuple[int, int, str]]:
    """
    Given a text, generates (start, end) spans of sentences
    in the text.
    """
    return [*get_sentence_span(text)]


def get_sentences(text: str) -> Generator[str]:
    for _, _, sentence_span in get_sentence_span(text):
        yield sentence_span


def get_sentence_list(text: str) -> list[str]:
    """
    Get sentences from text.
    :param text:
    :return:
    """
    return [*get_sentences(text)]


def build_sentence_model(text, extra_abbrevs=None):
    """
    Build a sentence model from text with optional
    extra abbreviations to include.
    :param text:
    :param extra_abbrevs:
    :return:
    """

    # Setup Punkt trainer
    punkt_trainer = PunktTrainer()
    punkt_trainer.train(text, verbose=False, finalize=False)
    punkt_trainer.finalize_training(verbose=False)

    # Extract parameters from trainer
    punkt_params = punkt_trainer.get_params()

    # Add any extras if passed
    if extra_abbrevs is not None:
        for abbrev in extra_abbrevs:
            punkt_params.abbrev_types.add(abbrev.strip(".").lower())

    # Return model instantiated with new parameters
    return PunktSentenceTokenizer(punkt_params)
