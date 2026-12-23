"""Coverage tests for :mod:`lexnlp.extract.pt.regulations` missing lines."""

from lexnlp.extract.common.annotations.regulation_annotation import RegulationAnnotation
from lexnlp.extract.pt.regulations import (
    get_regulation_annotation_list,
    get_regulation_annotations,
    get_regulation_list,
    get_regulations,
)

TEXT = "Lei nº 12.527, de 18 de novembro de 2011"


def test_get_regulation_annotation_list() -> None:
    result = get_regulation_annotation_list(TEXT)
    assert isinstance(result, list)
    # One annotation: the formal citation spans the full date, and the trigger phrase within it is left out.
    assert len(result) == 1
    (formal,) = result
    assert isinstance(formal, RegulationAnnotation)
    assert (formal.name, formal.text, formal.coords) == (
        "Lei nº 12.527, de 18 de novembro de 2011",
        "Lei nº 12.527, de 18 de novembro de 2011",
        (0, 40),
    )
    for ant in result:
        assert ant.locale == "pt"
        assert ant.country == "Brazil"
    assert [a.text for a in result] == [a.text for a in get_regulation_annotations(TEXT)]
    assert get_regulation_annotation_list("Sem normas aqui.") == []


def test_get_regulations_yields_dictionaries() -> None:
    result = list(get_regulations(TEXT))
    assert len(result) == 1
    row = result[0]
    assert row["attrs"] == {"start": 0, "end": 40}
    assert row["tags"]["Extracted Entity Type"] == "regulation"
    assert row["tags"]["External Reference Issuing Country"] == "Brazil"
    assert row["tags"]["Extracted Entity Text"] == "Lei nº 12.527, de 18 de novembro de 2011"
    assert result[0]["attrs"] == {"start": 0, "end": 40}
    assert list(get_regulations("Sem normas aqui.")) == []


def test_get_regulation_list_defaults_language_to_pt() -> None:
    explicit = get_regulation_list(TEXT, "pt")
    defaulted = get_regulation_list(TEXT, None)
    implicit = get_regulation_list(TEXT)
    assert len(explicit) == 1
    assert defaulted == explicit
    assert implicit == explicit
    assert get_regulation_list("Sem normas aqui.") == []
