"""The package as a whole: light imports, regions, speed, threads."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import inspect
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import lexnlp.extract.pt as pt
from lexnlp.extract.pt.regions import normalize_region

EXTRACTORS = [
    getattr(pt, name)
    for name in pt.__all__
    if name.endswith("_annotations")
    # These run on patterns shared with English.
    and name not in {"get_copyright_annotations", "get_trademark_annotations", "get_url_annotations"}
]
CONTRACT = (
    "Pelo presente contrato nº 45/2024, a ACME Ltda., CNPJ nº 11.222.333/0001-81, doravante “CONTRATADA”, receberá "
    "R$ 1.500,00 (mil e quinhentos reais) em 30 (trinta) dias úteis, até 1º de março de 2024, com multa de 2%, nos "
    "termos do art. 421 do Código Civil e do REsp nº 1.234.567/SP, julgado pelo STJ. Tel. (11) 91234-5678.\n"
)


@pytest.mark.parametrize("module", ["identifiers", "courts", "dates", "regulations", "pii", "definitions"])
def test_import_does_not_load_heavy_packages(module: str) -> None:
    code = (
        f"import sys, lexnlp.extract.pt.{module}\n"
        "print(sorted({'nltk', 'numpy', 'pandas', 'scipy', 'sklearn', 'dateparser'} & set(sys.modules)))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[]"


def test_package_exports() -> None:
    for name in pt.__all__:
        assert callable(getattr(pt, name))
        assert name in dir(pt)
    assert pt.dates.get_dates is pt.get_dates
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = pt.no_such_name


def test_region_none_is_brazil_and_unknown_regions_raise() -> None:
    assert normalize_region(None) == "BR"
    assert normalize_region("pt") == "PT"
    with pytest.raises(ValueError, match="FR"):
        normalize_region("FR")
    with_region = [f for f in EXTRACTORS if "region" in inspect.signature(f).parameters]
    assert len(with_region) >= 6
    for extractor in with_region:
        assert [a.coords for a in extractor(CONTRACT)] == [a.coords for a in extractor(CONTRACT, region="BR")]


@pytest.mark.parametrize("extractor", EXTRACTORS, ids=lambda f: f.__name__)
@pytest.mark.parametrize(
    "text",
    [CONTRACT * 600]
    + [
        (piece * 20_000)[:20_000]
        for piece in (
            "1",
            "1.",
            "um ",
            "mil e ",
            "art. 1, ",
            "R$ ",
            "Lei ",
            "“a” ",
            "Tribunal ",
            "AgRg no ",
            "(",
            " ",
            "\n",
        )
    ],
    ids=lambda text: repr(text[:8]),
)
def test_time_is_bounded(extractor, text: str) -> None:
    started = time.process_time()
    for _ in extractor(text):
        pass
    # About a second at most on a slow machine; quadratic patterns take minutes.
    assert time.process_time() - started < 8


def test_threads_do_not_disturb_each_other() -> None:
    texts = [CONTRACT * n for n in range(1, 9)]

    def extract(text: str) -> list:
        return [[a.coords for a in extractor(text)] for extractor in EXTRACTORS]

    expected = [extract(text) for text in texts]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(extract, texts)) == expected
