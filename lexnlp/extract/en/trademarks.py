"""Trademark extraction for English.

A trademark is found by its sign (™, ®, ℠, "(TM)", "(R)", "(SM)"); the name is the capitalised words before it.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.trademark_annotation import TrademarkAnnotation

_SIGN_RE = re.compile(
    r"\s?(?P<symbol>[™®Ⓡ℠])|\s*(?P<bracket>\((?:TM|SM|R)\))|(?<=[a-z])(?:TM|SM)(?!\w)|(?<=\w)\sTM(?![\w/])"
)
_WORD = r"[\w&.'’!+/\-]"
# read backwards from the sign: the last word of the name, then the words before it
_LAST_WORD_RE = re.compile(rf"(?r)(?<!{_WORD}){_WORD}+")
_WORD_BEFORE_RE = re.compile(rf"(?r)(?<!{_WORD})(?P<word>{_WORD}+)(?:[^\S\n]+|[^\S\n]*\n[^\S\n]*)")
_NAME_WORD_RE = re.compile(r"\p{Lu}[^\n]*|\d[\w.\-]*|\p{Ll}{1,2}\p{Lu}.*")
# "Default. ISDA®": the full stop ends a sentence, but it doesn't in "St. Regis®" or "J.D. Power®"
_ABBREVIATION_RE = re.compile(r"(?:(?:\p{Lu}\.)+|St\.|Mt\.|Dr\.|Mr\.|Mrs\.|Ms\.|Jr\.)")
_JOINING_WORDS = {"&", "of"}
_NOT_NAME_WORDS = {
    *("A", "All", "Although", "An", "And", "Any", "As", "At", "Because", "Both", "By", "Certain", "Each", "Every"),
    *("For", "From", "His", "Her", "If", "In", "Its", "No", "Of", "On", "Or", "Our", "Such", "That", "The", "Their"),
    *("These", "This", "Those", "To", "Under", "Upon", "When", "While", "With", "Your", "THE", "AND", "OR", "OF"),
}
_MAX_NAME_WORDS = 8
_LIST_LENGTH = 8000


def _find_name_start(text: str, end: int) -> int | None:
    """
    :return: where the name that ends at the given position starts, or None if there is no name
    """
    last = _LAST_WORD_RE.match(text, 0, end)
    if last is None:
        return None
    word = last.group()
    # one or two letters with a sign are mostly a misread character ("n®" for "n°", "2™" for "2nd")
    letters = [c for c in word if c.isalpha()]
    if len(letters) < 2 or not (any(c.isupper() for c in letters) or re.search(r"\w[!+\d]", word)):
        return None
    if word in _NOT_NAME_WORDS:
        return None
    start = last.start()
    position = start
    for _ in range(_MAX_NAME_WORDS):
        before = _WORD_BEFORE_RE.match(text, 0, position)
        if before is None:
            break
        word = before.group("word")
        position = before.start()
        if word in _JOINING_WORDS:
            continue
        if word in _NOT_NAME_WORDS or not _NAME_WORD_RE.fullmatch(word):
            break
        if word.endswith((".", "'", "’", "'s", "’s")) and not _ABBREVIATION_RE.fullmatch(word):
            break
        if any(c.isalpha() for c in word):
            start = position
    return start + len(text[start:end]) - len(text[start:end].lstrip("&.'’!+/-"))


def _is_list_item(text: str, sign: re.Match) -> bool:
    """ "(R)" may be an item after "(Q)" or a part of a reference: "Section 15(R)(III)"."""
    if sign.group("bracket") != "(R)":
        return False
    if text.startswith("(", sign.end()):
        return True
    is_apart = sign.start("bracket") > sign.start()
    return is_apart and text.rfind("(Q)", max(0, sign.start() - _LIST_LENGTH), sign.start()) >= 0


def get_trademarks(text: str) -> Generator[str]:
    """
    Find trademarks in text.
    """
    for ant in get_trademark_annotations(text):
        yield ant.trademark


def get_trademark_list(text: str) -> list[str]:
    """ """
    return list(get_trademarks(text))


def get_trademark_annotations(text: str) -> Generator[TrademarkAnnotation]:
    """
    Find trademarks in text.
    """
    last_end = 0
    for sign in _SIGN_RE.finditer(text):
        start = _find_name_start(text, sign.start())
        if start is None or start < last_end or _is_list_item(text, sign):
            continue
        last_end = sign.end()
        name = " ".join(text[start : sign.start()].split())
        written_sign = sign.group("bracket")
        # brackets are always set apart: "OASyS (R)"
        name += f" {written_sign}" if written_sign else sign.group()
        yield TrademarkAnnotation(coords=(start, sign.end()), trademark=name)


def get_trademark_annotation_list(text: str) -> list[TrademarkAnnotation]:
    """ """
    return list(get_trademark_annotations(text))
