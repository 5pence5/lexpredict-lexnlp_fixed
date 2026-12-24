# ruff: noqa: E501
"""Portuguese citations, courts, companies, identifiers and values. Every case is a short text of our own."""

from __future__ import annotations

from decimal import Decimal

import pytest

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.references import references
from lexnext.packs.eu.values import iso, values
from tests.clock import least_seconds

CC = "ptleg:cc"
CPC = "ptleg:cpc"


def found(text: str) -> list[tuple[str, str | None]]:
    """List the references as (text, id)."""
    return [(text[m.start : m.end], m.value.id) for m in references("pt").find(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # laws by rank, number and date
        (
            "o Decreto-Lei n.º 446/85, de 25 de outubro, regula",
            [("Decreto-Lei n.º 446/85, de 25 de outubro", "ptleg:dl/446/1985")],
        ),
        ("o DL 446/85 regula", [("DL 446/85", "ptleg:dl/446/1985")]),
        (
            "a Lei n.º 58/2019, de 8 de Agosto,",
            [("Lei n.º 58/2019, de 8 de Agosto", "ptleg:lei/58/2019")],
        ),
        ("o D.L. n° 442-C/88 aprovou", [("D.L. n° 442-C/88", "ptleg:dl/442-C/1988")]),
        (
            "a Lei Orgânica n.º 2/2003, de 22 de agosto",
            [("Lei Orgânica n.º 2/2003, de 22 de agosto", "ptleg:lei-organica/2/2003")],
        ),
        (
            "na Portaria n.º 1456/2001, de 28 de Dezembro.",
            [("Portaria n.º 1456/2001, de 28 de Dezembro", "ptleg:portaria/1456/2001")],
        ),
        (
            "o Decreto Legislativo Regional n.º 27/2008/A, de 24 de julho",
            [
                (
                    "Decreto Legislativo Regional n.º 27/2008/A, de 24 de julho",
                    "ptleg:decreto-regional/27/2008/A",
                )
            ],
        ),
        ("o DLR n.º 2/2010/M", [("DLR n.º 2/2010/M", "ptleg:decreto-regional/2/2010/M")]),
        (
            "o Decreto-Lei n.º 47 344, de 25 de Novembro de 1966",
            [("Decreto-Lei n.º 47 344, de 25 de Novembro de 1966", CC)],
        ),
        (
            "Leis n.os 30/2017, de 30 de maio, e 70/2017, de 14 de agosto",
            [
                ("Leis n.os 30/2017, de 30 de maio", "ptleg:lei/30/2017"),
                ("70/2017, de 14 de agosto", "ptleg:lei/70/2017"),
            ],
        ),
        # from the article inwards and from the letter outwards
        (
            "o artigo 483.º, n.º 1, alínea a), do Código Civil",
            [
                (
                    "artigo 483.º, n.º 1, alínea a), do Código Civil",
                    f"{CC}#article_483/paragraph_1/letter_a",
                )
            ],
        ),
        (
            "os n.os 1 e 2 do artigo 5.º do CPC",
            [
                ("n.os 1", f"{CPC}#article_5/paragraph_1"),
                ("2 do artigo 5.º do CPC", f"{CPC}#article_5/paragraph_2"),
            ],
        ),
        (
            "a alínea b) do n.º 1 do artigo 662.º do CPC",
            [
                (
                    "alínea b) do n.º 1 do artigo 662.º do CPC",
                    f"{CPC}#article_662/paragraph_1/letter_b",
                )
            ],
        ),
        (
            "a primeira parte da alínea b) do nº2 do art. 662º do CPC",
            [
                (
                    "primeira parte da alínea b) do nº2 do art. 662º do CPC",
                    f"{CPC}#article_662/paragraph_2/letter_b/subparagraph_primeira parte",
                )
            ],
        ),
        (
            "(art.º 829-A, n.º 1 do C.C.)",
            [("art.º 829-A, n.º 1 do C.C.", f"{CC}#article_829-A/paragraph_1")],
        ),
        (
            "arts. 334° e 762°, ambos do Cód. Civil",
            [
                ("arts. 334°", f"{CC}#article_334"),
                ("762°, ambos do Cód. Civil", f"{CC}#article_762"),
            ],
        ),
        ("os arts. 456º e segs. do CPC", [("arts. 456º e segs. do CPC", f"{CPC}#article_456")]),
        (
            "o artigo 772 n. 1 do Código de Processo Civil",
            [("artigo 772 n. 1 do Código de Processo Civil", f"{CPC}#article_772/paragraph_1")],
        ),
        (
            "os artigos: 483º, a contrario; 487º e 498º, do Código Civil",
            [
                ("artigos: 483º", f"{CC}#article_483"),
                ("487º", f"{CC}#article_487"),
                ("498º, do Código Civil", f"{CC}#article_498"),
            ],
        ),
        (
            "CÓDIGO CIVIL (CC): - ARTIGOS 8.º, N.º1, 334.º",
            [
                ("CÓDIGO CIVIL (CC): - ARTIGOS 8.º, N.º1", f"{CC}#article_8/paragraph_1"),
                ("334.º", f"{CC}#article_334"),
            ],
        ),
        (
            "do n.º 1 do artigo 26.º, em conjugação com o n.º 2 do artigo 18.º, todos da Constituição",
            [
                ("n.º 1 do artigo 26.º", "ptleg:crp#article_26/paragraph_1"),
                ("n.º 2 do artigo 18.º, todos da Constituição", "ptleg:crp#article_18/paragraph_2"),
            ],
        ),
        # back references
        (
            "A Lei n.º 24/96 aplica-se. O artigo 6.º da mesma lei",
            [
                ("Lei n.º 24/96", "ptleg:lei/24/1996"),
                ("artigo 6.º da mesma lei", "ptleg:lei/24/1996#article_6"),
            ],
        ),
        (
            "o DL n.º 227/2012, de 25 de outubro. O artigo 21.º do citado diploma",
            [
                ("DL n.º 227/2012, de 25 de outubro", "ptleg:dl/227/2012"),
                ("artigo 21.º do citado diploma", "ptleg:dl/227/2012#article_21"),
            ],
        ),
        (
            "o Código do Trabalho. O artigo 128.º do referido código",
            [
                ("Código do Trabalho", "ptleg:ct"),
                ("artigo 128.º do referido código", "ptleg:ct#article_128"),
            ],
        ),
        # courts
        (
            "Acórdão do STJ de 12-03-2019, proc. n.º 123/18.5T8LSB.L1.S1",
            [
                (
                    "Acórdão do STJ de 12-03-2019, proc. n.º 123/18.5T8LSB.L1.S1",
                    "ptcase:stj/123/18.5T8LSB.L1.S1",
                )
            ],
        ),
        ("cfr. Ac. TC n.º 403/2015, de", [("Ac. TC n.º 403/2015", "ptcase:tc/403/2015")]),
        (
            "Acórdãos do Tribunal Constitucional n.os 353/2012 e 187/2013",
            [
                ("Acórdãos do Tribunal Constitucional n.os 353/2012", "ptcase:tc/353/2012"),
                ("187/2013", "ptcase:tc/187/2013"),
            ],
        ),
        (
            "Acórdãos do STJ de 20/05/2010, de 23/11/2010 e de 26/01/2012",
            [("Acórdãos do STJ de 20/05/2010", None), ("23/11/2010", None), ("26/01/2012", None)],
        ),
        ("o AUJ 3/99 foi", [("AUJ 3/99", "ptcase:stj/auj/3/1999")]),
        # treaties and EU law
        ("o artigo 6.º da CEDH", [("artigo 6.º da CEDH", "int:echr#article_6")]),
        ("o artigo 28.º do RGPD", [("artigo 28.º do RGPD", "celex:32016R0679#article_28")]),
        ("a Directiva 93/13/CEE", [("Directiva 93/13/CEE", "celex:31993L0013")]),
        # gazettes
        (
            "in Diário da República, Série II, de 28 de abril de 2016",
            [("Diário da República, Série II, de 28 de abril de 2016", None)],
        ),
        # ordinals and hyphens as EU texts and converted files write them
        (
            "nos termos do artigo 19.o, n.o 4, da Lei n.o 159\u2011A/2015,",
            [
                (
                    "artigo 19.o, n.o 4, da Lei n.o 159\u2011A/2015",
                    "ptleg:lei/159-A/2015#article_19/paragraph_4",
                )
            ],
        ),
        (
            "o artigo 19. o do Regulamento (UE) n. o\xa0 1095/2010, a",
            [
                (
                    "artigo 19. o do Regulamento (UE) n. o\xa0 1095/2010",
                    "celex:32010R1095#article_19",
                )
            ],
        ),
        (
            "(artº. 266º. nº. 2 da C.R.P. e 5º. do C.P.A.)",
            [
                ("artº. 266º. nº. 2 da C.R.P.", "ptleg:crp#article_266/paragraph_2"),
                ("5º. do C.P.A.", "ptleg:cpa#article_5"),
            ],
        ),
        (
            "o artº 885º-nº2 do Código Civil",
            [("artº 885º-nº2 do Código Civil", f"{CC}#article_885/paragraph_2")],
        ),
        # several items with the law far behind
        (
            "as alíneas d), e) e f) do artigo 2.º da Lei n.º 5/2004",
            [
                ("alíneas d)", "ptleg:lei/5/2004#article_2/letter_d"),
                ("e)", "ptleg:lei/5/2004#article_2/letter_e"),
                ("f) do artigo 2.º da Lei n.º 5/2004", "ptleg:lei/5/2004#article_2/letter_f"),
            ],
        ),
        (
            "artigos 368º e 369º ex vi artigo 424º nº 2, todos do CPC",
            [
                ("artigos 368º", f"{CPC}#article_368"),
                ("369º", f"{CPC}#article_369"),
                ("artigo 424º nº 2, todos do CPC", f"{CPC}#article_424/paragraph_2"),
            ],
        ),
        # the index style of the court database
        (
            "Legislação Nacional: CCIV66 ART314 N1 B ART315. CPC95 ART668 D.",
            [
                ("CCIV66 ART314 N1 B", f"{CC}#article_314/paragraph_1/letter_b"),
                ("ART315", f"{CC}#article_315"),
                ("CPC95 ART668 D", f"{CPC}#article_668/letter_d"),
            ],
        ),
        (
            "CONSTITUIÇÃO DA REPÚBLICA PORTUGUESA (CRP): - ARTIGO 59.º, N.º 1.",
            [
                (
                    "CONSTITUIÇÃO DA REPÚBLICA PORTUGUESA (CRP): - ARTIGO 59.º, N.º 1",
                    "ptleg:crp#article_59/paragraph_1",
                )
            ],
        ),
        # acts of the parliament, bases, decisions by date
        ("o Decreto 23/XV foi", [("Decreto 23/XV", "ptleg:decreto-ar/23/XV")]),
        (
            "a base XXXVII da Lei n.º 2127, de 3 de Agosto de 1965",
            [("base XXXVII da Lei n.º 2127, de 3 de Agosto de 1965", "ptleg:lei/2127#base_XXXVII")],
        ),
        ("a decisão da Comissão de 2007 e", [("decisão da Comissão de 2007", None)]),
        (
            "o artigo 37.º-A do Estatuto da Aposentação",
            [("artigo 37.º-A do Estatuto da Aposentação", "ptleg:ea#article_37-A")],
        ),
        ("pelo DL 183-D/80 DE 1980/06/09", [("DL 183-D/80 DE 1980/06/09", "ptleg:dl/183-D/1980")]),
        # a heading of a list is no reference to the act itself
        ("ADOTARAM A PRESENTE DIRETIVA: CAPÍTULO I", [("CAPÍTULO I", None)]),
        # nothing here
        ("os artigos 144º e 145º da contestação", []),
        ("inscrito na matriz sob o artigo 967º, sito em", []),
        ("recorreu para o Tribunal da Relação do Porto, em 13/6/2002", []),
        ("uma lei de 2003 e o código postal 1250-096", []),
    ],
)
def test_references(text: str, expected: list[tuple[str, str | None]]) -> None:
    assert found(text) == expected


def test_abbreviation_of_a_body_is_no_law() -> None:
    text = "O Decreto-Lei n.º 190/86 cria as direções regionais de agricultura (DRA). As DRA funcionam."
    assert [t for t, _ in found(text)] == ["Decreto-Lei n.º 190/86"]


def test_supreme_court_decisions_under_one_heading() -> None:
    text = "Acórdãos do STJ:\n- de 08-03-2001, Rec. nº 210/00 - 1ª\n- de 12-06-2002, processo n.º 1518/02"
    cases = [m.value for m in references("pt").find(text)]
    assert [(c.court, c.date) for c in cases] == [("stj", "2001-03-08"), ("stj", "2002-06-12")]


def test_urls() -> None:
    (law,) = references("pt").find("Lei n.º 58/2019, de 8 de agosto")
    assert law.value.url == "https://data.dre.pt/eli/lei/58/2019/08/08/p/dre/pt/html"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("no STJ e no STA", ["stj", "sta"]),
        ("o Tribunal da Relação de Guimarães", ["trg"]),
        ("na Rel. do Porto e no TCA Sul", ["trp", "tcas"]),
        ("o Tribunal do Trabalho de Lisboa", ["tt-lisboa"]),
        ("o Julgado de Paz do Funchal", ["jp-funchal"]),
    ],
)
def test_courts(text: str, expected: list[str]) -> None:
    assert [c.id for c in references("pt").courts(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a ré Mundo Aberto, Lda., com sede", [("Mundo Aberto", "Lda")]),
        ("de Área Perfumada, Unipessoal, Lda., NIF", [("Área Perfumada", "Unipessoal Lda")]),
        ("a Beta - Gestão de Obras, S. A. e", [("Beta - Gestão de Obras", "SA")]),
        ("a Gama, SGPS, S.A.", [("Gama", "SGPS SA")]),
        ("Condena a Delta, A.C.E. no", [("Delta", "ACE")]),
        ("Eulen, S. A., Sucursal em Portugal", [("Eulen", "Sucursal")]),
        ("Zonas de Estacionamento de Duração Limitada", []),
        ("DAÇÃO EM PAGAMENTO", []),
        ("processo n.º 45\nAlfa Obras, Lda. recorreu", [("Alfa Obras", "Lda")]),
        ("a A. R. Santos, Lda. pagou", [("A. R. Santos", "Lda")]),
    ],
)
def test_companies(text: str, expected: list[tuple[str, str]]) -> None:
    assert [(c.name, c.form) for c in companies("pt").find(text)] == expected


def test_identifiers() -> None:
    text = "NIPC 500 000 000, NIF: 502680474, matriculada na Conservatória"
    assert [(i.value.value, i.value.valid) for i in identifiers("pt").find(text)] == [
        ("500000000", True),
        ("502680474", True),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("de 2.500.000$00 e", [("2500000", "PTE")]),
        ("de 500 contos", [("500000", "PTE")]),
        ("de € 1.100.000,50", [("1100000.50", "EUR")]),
        ("a quantia de dois mil euros", [("2000", "EUR")]),
        ("25 mil euros", [("25000", "EUR")]),
        ("dez euros e vinte cêntimos", [("10.20", "EUR")]),
    ],
)
def test_money(text: str, expected: list[tuple[str, str]]) -> None:
    assert [(f.value.amount, f.value.currency) for f in values("pt").money(text)] == [
        (Decimal(a), c) for a, c in expected
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("em 25 de Fevereiro de 1974", ["1974-02-25"]),
        ("em 1 de março de 2020 e 12-03-2019", ["2020-03-01", "2019-03-12"]),
        ("aos vinte e cinco de abril de dois mil e quatro", ["2004-04-25"]),
    ],
)
def test_dates(text: str, expected: list[str]) -> None:
    assert [iso(f.value) for f in values("pt").dates(text)] == expected


@pytest.mark.parametrize(
    "piece", ["123 456 789 ", "artigo 1.º, ", "Ac. STJ de 1-1-2000, ", "Lda. "]
)
def test_awkward_text_stays_fast(piece: str) -> None:
    text = piece * (20_000 // len(piece))
    # The first use loads data and compiles patterns, which is not measured here.
    references("pt").find("")
    list(values("pt").money(""))
    companies("pt").find("")

    def read() -> None:
        references("pt").find(text)
        list(values("pt").money(text))
        companies("pt").find(text)

    assert least_seconds(read, 2) < 2
