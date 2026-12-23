"""Trademark extraction for English using NLTK and NLTK pre-trained maximum entropy classifier.

This module implements basic Trademark extraction functionality in English relying on the pre-trained
NLTK functionality, including POS tagger and NE (fuzzy) chunkers.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import re
from collections.abc import Generator

from lexnlp.extract.common.annotations.trademark_annotation import TrademarkAnnotation
from lexnlp.extract.en.utils import NPExtractor

# The length is limited, or text without a sign is read to its end from each capital letter.
TRADEMARK_PTN = r"[A-Z0-9][^\)™Ⓡ®]{0,300}?(?:[a-z]TM(?!\w)|\(TM\)|[ \(]TM(?!\w)|™|\s*\(R\)|Ⓡ|®)"
TRADEMARK_PTN_RE = re.compile(TRADEMARK_PTN)

grammar = r"""
    NBAR:
        {<NNP.*|JJ|\(|,>*<NNP.*|\)>}  # Nouns, Adj-s, brackets, terminated with Nouns or brackets
    IN:
        {<CC|IN>}   # &, and, of
    NP:
        {(<NBAR><IN>)*<NBAR>}
"""
np_extractor = NPExtractor(grammar=grammar)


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
    # Iterate through sentences
    if not TRADEMARK_PTN_RE.search(text):
        return

    # for scd in get_sentence_span(text):
    # sentence = scd[2]
    tagged_phrases = list(np_extractor.get_np_with_coords(text))
    last_end = 0
    for phrase in tagged_phrases:
        for tm in TRADEMARK_PTN_RE.finditer(phrase[0]):
            # a phrase is put together from words, so its spacing may differ from the text
            written = re.compile(r"\s*".join(re.escape(c) for c in tm.group() if not c.isspace()))
            source = written.search(text, max(phrase[1], last_end)) or written.search(text, last_end)
            if source is None:
                continue
            last_end = source.end()
            ant = TrademarkAnnotation(coords=source.span(), trademark=tm.group())
            yield ant


def get_trademark_annotation_list(text: str) -> list[TrademarkAnnotation]:
    """ """
    return list(get_trademark_annotations(text))
