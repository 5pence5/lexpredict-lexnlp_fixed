"""Process-wide instances of the NLTK models LexNLP uses on every sentence.

``nltk.pos_tag`` and ``nltk.ne_chunk`` build a new tagger or chunker, reading its
weights from disk, each time they are called. For the named-entity chunker that
takes over a second, and LexNLP calls it once per sentence, so extracting the
people named in one contract took minutes. These wrappers return the same
results from a model that is loaded once.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import threading
from functools import lru_cache
from typing import Any

import nltk
from nltk.tag.perceptron import PerceptronTagger

_LOAD_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_tagger() -> PerceptronTagger:
    return PerceptronTagger()


@lru_cache(maxsize=1)
def _load_chunker() -> Any:
    chunker = nltk.chunk.ne_chunker()
    # The chunker reads its word list on first use, through a corpus loader that
    # is not safe to enter from two threads. Trigger that while holding the lock.
    chunker.parse([("a", "DT")])
    return chunker


def pos_tag(tokens: list[str]) -> list[tuple[str, str]]:
    """Tag English ``tokens`` exactly as :func:`nltk.pos_tag` does."""
    with _LOAD_LOCK:
        tagger = _load_tagger()
    return tagger.tag(tokens)


def ne_chunk(tagged_tokens: list[tuple[str, str]]) -> nltk.tree.Tree:
    """Chunk ``tagged_tokens`` exactly as :func:`nltk.ne_chunk` does."""
    with _LOAD_LOCK:
        chunker = _load_chunker()
    return chunker.parse(tagged_tokens)


#: Tags which no noun phrase of ours contains, so that a text can be divided there without changing the phrases.
_BETWEEN_PHRASES = ("VB", "PRP", "MD", "TO", "RB", ".", ":")
#: The parser looks at the rest of a run of nouns from each of its words. In a table of thousands of numbers that
#: takes minutes, and NLTK gives up with a ``TimeoutError`` after five seconds.
_MAX_CHUNKED_TOKENS = 200


def chunk_phrases(parser: nltk.RegexpParser, tagged_tokens: list[tuple[str, str]]) -> nltk.tree.Tree:
    """Chunk ``tagged_tokens`` as ``parser.parse`` does, in time proportional to their number.

    A phrase of over 200 words is cut; all others are the same.
    """
    chunks: list[Any] = []
    start = 0
    while start < len(tagged_tokens):
        end = min(start + _MAX_CHUNKED_TOKENS, len(tagged_tokens))
        if end < len(tagged_tokens):
            breaks = (i for i in range(end, start, -1) if tagged_tokens[i - 1][1].startswith(_BETWEEN_PHRASES))
            end = next(breaks, end)
        chunks.extend(parser.parse(tagged_tokens[start:end]))
        start = end
    return nltk.tree.Tree("S", chunks)


__all__ = ["chunk_phrases", "ne_chunk", "pos_tag"]
