"""Extractors must give the same answer on several threads as on one."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest

from lexnlp.extract.de.court_citations import get_court_citation_annotations as get_de_citations
from lexnlp.extract.de.dates import get_date_annotations as get_de_dates
from lexnlp.extract.es.dates import get_date_annotations as get_es_dates
from lexnlp.extract.pt.dates import get_date_annotations as get_pt_dates

DE_MONTHS = ("Januar", "März", "Juni", "Oktober")
ES_MONTHS = ("enero", "marzo", "junio", "octubre")
PT_MONTHS = ("janeiro", "março", "junho", "outubro")


def _de(i: int) -> str:
    return f"Der Vertrag Nr. {i} wurde am {i % 27 + 1}. {DE_MONTHS[i % 4]} {1990 + i} geschlossen."


def _es(i: int) -> str:
    return f"El contrato {i} se firmó el {i % 27 + 1} de {ES_MONTHS[i % 4]} de {1990 + i} en Madrid."


def _pt(i: int) -> str:
    return f"O contrato {i} foi assinado em {i % 27 + 1} de {PT_MONTHS[i % 4]} de {1990 + i} no Rio."


def _citation(i: int) -> str:
    return f"{'Siehe auch ' * (i % 5)}BStBl. {2000 + i} II S. {100 + i}, und weiter im Text."


def _run(job: tuple[Callable, str]) -> list[tuple]:
    extractor, text = job
    return [(a.coords, a.text, str(getattr(a, "date", ""))) for a in extractor(text)]


@pytest.mark.parametrize(
    "extractors",
    [
        ((get_de_dates, _de),),
        ((get_de_dates, _de), (get_es_dates, _es), (get_pt_dates, _pt)),
        ((get_de_citations, _citation),),
    ],
    ids=["one-language", "mixed-languages", "court-citations"],
)
def test_threads_do_not_mix_documents(extractors: tuple) -> None:
    jobs = [(extractor, make(i)) for i in range(16) for extractor, make in extractors]
    expected = [_run(job) for job in jobs]
    assert any(expected)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(_run, jobs)) == expected


def test_interleaved_generators_do_not_mix_documents() -> None:
    first, second = _es(3), _es(8)
    expected = [_run((get_es_dates, first)), _run((get_es_dates, second))]
    one, two = get_es_dates(first), get_es_dates(second)
    interleaved = [[], []]
    for a, b in zip(one, two, strict=True):
        interleaved[0].append((a.coords, a.text, str(a.date)))
        interleaved[1].append((b.coords, b.text, str(b.date)))
    assert interleaved == expected
