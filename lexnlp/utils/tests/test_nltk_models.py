"""Tests for the shared NLTK models."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import nltk

from lexnlp.extract.en.entities.nltk_maxent import get_geopolitical, get_persons
from lexnlp.utils import nltk_models

TOKENS = ["John", "Smith", "of", "Acme", "Corporation", "lives", "in", "New", "York"]


def test_same_results_as_nltk() -> None:
    tagged = nltk.pos_tag(TOKENS)
    assert nltk_models.pos_tag(TOKENS) == tagged
    assert nltk_models.ne_chunk(tagged) == nltk.ne_chunk(tagged)


def test_models_are_loaded_once_across_threads() -> None:
    nltk_models._load_tagger.cache_clear()
    nltk_models._load_chunker.cache_clear()
    with patch.object(nltk.chunk, "ne_chunker", wraps=nltk.chunk.ne_chunker) as load:
        with ThreadPoolExecutor(max_workers=4) as pool:
            trees = list(pool.map(lambda _: nltk_models.ne_chunk(nltk_models.pos_tag(TOKENS)), range(8)))
    assert load.call_count == 1
    assert all(tree == trees[0] for tree in trees)


def test_people_and_places_do_not_need_the_chunker() -> None:
    text = "John Smith lives in New York. " * 5
    with patch.object(nltk.chunk, "ne_chunker", side_effect=AssertionError("loaded")):
        assert list(get_persons(text)) == ["John Smith"] * 5
        assert list(get_geopolitical(text)) == ["New York"] * 5
