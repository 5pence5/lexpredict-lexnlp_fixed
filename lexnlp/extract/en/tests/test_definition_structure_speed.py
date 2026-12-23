"""Odd text, as damaged scans contain it, must not make the search for definitions slow."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import time

import pytest

from lexnlp.extract.en.definition_structure import find_definition_spans


@pytest.mark.parametrize("piece", ["\n", "\n ", "Aa ", '"Aa" and ', "“A”, "])
def test_repeated_text_is_searched_in_linear_time(piece):
    text = (piece * 20_000)[:20_000]
    start = time.perf_counter()
    find_definition_spans(text)
    # quadratic time took from 3 to 30 seconds
    assert time.perf_counter() - start < 2


def test_long_lists_of_terms_keep_all_their_terms():
    names = [f"Term {i}" for i in range(20)]
    text = ", ".join(f'"{name}"' for name in names) + ' and "Last" have the meanings set forth in Section 2.'
    assert [item.term for item in find_definition_spans(text)] == [*names, "Last"]
