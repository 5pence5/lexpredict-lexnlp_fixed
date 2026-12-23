"""Repetitive texts must not make the patterns of the Spanish extractors backtrack."""

import time

import pytest

from lexnlp.extract.es.amounts import get_amount_list
from lexnlp.extract.es.citations import get_citation_list
from lexnlp.extract.es.copyrights import get_copyright_list
from lexnlp.extract.es.courts import get_court_list
from lexnlp.extract.es.dates import get_date_list
from lexnlp.extract.es.definitions import get_definition_list
from lexnlp.extract.es.distances import get_distance_list
from lexnlp.extract.es.durations import get_duration_list
from lexnlp.extract.es.identifiers import get_identifier_list
from lexnlp.extract.es.laws import get_law_list
from lexnlp.extract.es.money import get_money_list
from lexnlp.extract.es.percents import get_percent_list
from lexnlp.extract.es.pii import get_phone_list
from lexnlp.extract.es.ratios import get_ratio_list
from lexnlp.extract.es.regulations import get_regulation_list
from lexnlp.extract.es.trademarks import get_entity_suffix_list, get_trademark_list
from lexnlp.extract.es.urls import get_url_list

EXTRACTORS = [
    get_amount_list, get_citation_list, get_copyright_list, get_court_list, get_date_list, get_definition_list,
    get_distance_list, get_duration_list, get_entity_suffix_list, get_identifier_list, get_law_list, get_money_list,
    get_percent_list, get_phone_list, get_ratio_list, get_regulation_list, get_trademark_list, get_url_list,
]  # fmt: skip
CHUNKS = [
    " ", "\n", "1", "1.", "1 ", "mil ", "Aa ", "a ", '"a ', "«a ", "(", "(a ", "en adelante ", "artículo 5 ", "art. ",
    "Ley de Aa ", "del ", "de la ", "Sala de lo Civil ", "Juzgado de ", "Audiencia Provincial ", "STS ", "día ", "un año y ",
    "1 de enero ", "A.", "a.", "S.A. ", "a-", "se entenderá por ", "- ", ", ",
]  # fmt: skip


@pytest.mark.parametrize("extractor", EXTRACTORS, ids=lambda extractor: extractor.__name__)
def test_repetition(extractor):
    """
    Four times the text may take about four times as long, not sixteen times.

    CPU time and the best of three runs, so that a busy machine or a garbage collection doesn't matter.
    """

    def seconds(text, runs=1):
        times = []
        for _ in range(runs):
            start = time.process_time()
            extractor(text)
            times.append(time.process_time() - start)
        return min(times)

    extractor("El 1 de enero, mil euros.")  # the first call also loads tables
    for chunk in CHUNKS:
        text = chunk * (20_000 // len(chunk))
        if seconds(text) > 0.5:  # less than that is fast enough whatever the growth
            assert seconds(text, runs=3) < 10 * seconds(text[: len(text) // 4], runs=3), chunk
