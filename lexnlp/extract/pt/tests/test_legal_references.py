"""Dates, legislation, case law and courts of Brazil, Portugal and the European Union."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime

import pytest

from lexnlp.extract.pt.citations import get_citation_annotation_list, is_valid_cnj_number
from lexnlp.extract.pt.courts import get_court_annotation_list
from lexnlp.extract.pt.dates import get_date_annotation_list
from lexnlp.extract.pt.regulations import get_regulation_annotation_list


@pytest.mark.parametrize(
    ("text", "surface", "date"),
    [
        ("em 1º de março de 2024.", "1º de março de 2024", (2024, 3, 1)),
        ("aos 5 dias do mês de março de 2024", "5 dias do mês de março de 2024", (2024, 3, 5)),
        ("assinado em 01/03/2024", "01/03/2024", (2024, 3, 1)),
        ("Lei n.º 58/2019, de 8 de agosto", "8 de agosto", (2019, 8, 8)),
        ("válido até 03-02-2020;", "03-02-2020", (2020, 2, 3)),
    ],
)
def test_dates(text: str, surface: str, date: tuple[int, int, int]) -> None:
    (found,) = get_date_annotation_list(text)
    assert text[slice(*found.coords)] == surface
    assert found.date == datetime.datetime(*date)


@pytest.mark.parametrize("text", ["30 dias", "versão 1.2.10", "um ano e", "31/02/2024", "artigo 12/2020"])
def test_not_dates(text: str) -> None:
    assert get_date_annotation_list(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "nos termos do art. 5º, inciso XXXV, da Constituição Federal.",
            [("art. 5º, inciso XXXV, da Constituição Federal", "Brazil")],
        ),
        ("o § 1º do art. 2º da Lei nº 8.666/1993", [("§ 1º do art. 2º da Lei nº 8.666/1993", "Brazil")]),
        ("a Lei n.º 58/2019, de 8 de agosto,", [("Lei n.º 58/2019, de 8 de agosto", "")]),
        ("o Decreto-Lei n.º 47344/66", [("Decreto-Lei n.º 47344/66", "Portugal")]),
        (
            "o Código de Defesa do Consumidor (Lei nº 8.078, de 1990)",
            [("Código de Defesa do Consumidor (Lei nº 8.078, de 1990)", "Brazil")],
        ),
        (
            "arts. 30 da Lei 12.973/2014 e 10 da LC nº 160/2017",
            [("arts. 30 da Lei 12.973/2014", "Brazil"), ("10 da LC nº 160/2017", "Brazil")],
        ),
        (
            "inciso II do art. 5º e alínea a do art. 12",
            [("inciso II do art. 5º", "Brazil"), ("alínea a do art. 12", "Brazil")],
        ),
        (
            "no Diário da República, 1.ª série, n.º 151, de 8 de agosto de 2019",
            [("Diário da República, 1.ª série, n.º 151, de 8 de agosto de 2019", "")],
        ),
        ("o Regulamento (UE) 2016/679", [("Regulamento (UE) 2016/679", "European Union")]),
        ("a CFO da empresa", []),
        ("o artigo 4.º do presente contrato", []),
        ("a Constituição de sociedade", []),
        ("A Comissão de Valores Mobiliários publicou uma nova resolução hoje.", []),
    ],
)
def test_legislation(text: str, expected: list) -> None:
    found = get_regulation_annotation_list(text)
    assert [(text[slice(*a.coords)], a.country) for a in found] == expected


def test_legislation_of_portugal() -> None:
    text = "o artigo 405.º do Código Civil e a Lei n.º 58/2019, de 8 de agosto"
    found = get_regulation_annotation_list(text, region="PT")
    assert [(a.coords, a.country) for a in found] == [((2, 30), "Portugal"), ((35, 66), "Portugal")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("REsp nº 1.234.567/SP", [("REsp nº 1.234.567/SP", "REsp", "SP")]),
        ("a ADI n. 4.277 e o HC 126.292", [("ADI n. 4.277", "ADI", None), ("HC 126.292", "HC", None)]),
        ("Súmula Vinculante nº 10", [("Súmula Vinculante nº 10", "Súmula Vinculante", None)]),
        ("as Súmulas 5 e 7/STJ", [("Súmulas 5", "Súmula", None), ("7/STJ", "Súmula", "STJ")]),
        ("ECLI:PT:TRC:2017:198.15.3GCACB.C1.", [("ECLI:PT:TRC:2017:198.15.3GCACB.C1", "ECLI", "TRC")]),
        (
            "nos Acórdãos n.os 429/2023 e 606/2023",
            [("Acórdãos n.os 429/2023", "Acórdão", None), ("606/2023", "Acórdão", None)],
        ),
        ("processo n.º 075/2025", []),
        ("a reclamação foi arquivada", []),
    ],
)
def test_case_law(text: str, expected: list) -> None:
    found = get_citation_annotation_list(text)
    assert [(text[slice(*a.coords)], a.reporter, a.court) for a in found] == expected


def test_check_digits_of_case_number() -> None:
    # 97 divides the number with its check digits, remainder 1.
    body = "0001234" + "2020" + "8" + "26" + "0100"
    check = 98 - int(body + "00") % 97
    assert is_valid_cnj_number(f"0001234-{check:02}.2020.8.26.0100")
    assert not is_valid_cnj_number(f"0001234-{check % 97 + 1:02}.2020.8.26.0100")


STJ_BR = "Superior Tribunal de Justiça"
STJ_PT = "Supremo Tribunal de Justiça"


@pytest.mark.parametrize(
    ("text", "region", "expected"),
    [
        ("O Supremo Tribunal de Justiça decidiu", None, [("Supremo Tribunal de Justiça", STJ_PT, "Portugal")]),
        ("acórdão do STJ", None, [("STJ", STJ_BR, "Federal")]),
        ("acórdão do STJ", "PT", [("STJ", STJ_PT, "Portugal")]),
        (
            "o Tribunal de Justiça da União Europeia",
            None,
            [("Tribunal de Justiça da União Europeia", "Tribunal de Justiça da União Europeia", "União Europeia")],
        ),
        ("O Tribunal de Justiça entendeu", None, []),
        ("o Tribunal Constitucional", None, [("Tribunal Constitucional", "Tribunal Constitucional", "")]),
        ("o Tribunal Constitucional", "PT", [("Tribunal Constitucional", "Tribunal Constitucional", "Portugal")]),
        ("a Relação do Porto", None, [("Relação do Porto", "Tribunal da Relação do Porto", "Portugal")]),
        ("o TRF da 6ª Região", None, [("TRF da 6ª Região", "Tribunal Regional Federal da 6ª Região", "Federal")]),
        ("o TJ/SP", None, [("TJ/SP", "Tribunal de Justiça do Estado de São Paulo", "São Paulo")]),
        ("a Terceira Turma do STJ", None, [("Terceira Turma do STJ", STJ_BR, "Federal")]),
        (
            "a 1ª Vara Cível da Comarca de Campinas/SP, que",
            None,
            [("1ª Vara Cível da Comarca de Campinas/SP", "1ª Vara Cível da Comarca de Campinas/SP", "Brasil")],
        ),
        (
            "o Juízo Local Cível de Lisboa",
            None,
            [("Juízo Local Cível de Lisboa", "Juízo Local Cível de Lisboa", "Portugal")],
        ),
        ("ECLI:PT:STJ:2015:1 em www.stj.jus.br", None, []),
        ("a relação de Lisboa com o Porto", None, []),
    ],
)
def test_courts(text: str, region: str | None, expected: list) -> None:
    found = get_court_annotation_list(text, region=region)
    assert [(text[slice(*a.coords)], a.name, a.jurisdiction) for a in found] == expected


def test_abbreviation_follows_the_country_the_text_names() -> None:
    text = "Em Portugal, o STJ e o TRE decidem em recurso."
    names = [court.name for court in get_court_annotation_list(text)]
    assert names == [STJ_PT, "Tribunal da Relação de Évora"]
