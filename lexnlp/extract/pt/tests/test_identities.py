"""Identifiers, personal data and definitions."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.common.annotations.phone_annotation import PhoneAnnotation
from lexnlp.extract.common.annotations.ssn_annotation import SsnAnnotation
from lexnlp.extract.pt.definitions import get_definition_annotation_list
from lexnlp.extract.pt.identifiers import get_identifier_annotation_list
from lexnlp.extract.pt.pii import get_phone_annotation_list, get_pii_annotation_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Example of the Receita Federal and Serpro for the CNPJ with letters.
        ("CNPJ 12.ABC.345/01DE-35", [("cnpj", "12.ABC.345/01DE-35", "12ABC34501DE35")]),
        ("CNPJ 12.ABC.345/01DE-36", []),
        ("CNPJ nº 12ABC34501DE35", [("cnpj", "12ABC34501DE35", "12ABC34501DE35")]),
        ("1.529.982.247-25", []),
        ("contribuinte n.º 136 695 973", [("nif", "136 695 973", "136695973")]),
        ("pessoa coletiva n.º 501442600", [("nipc", "501442600", "501442600")]),
        ("NIF 136695974", []),
        ("Cartão de Cidadão n.º 12345678 9 ZZ4, válido", [("cc", "12345678 9 ZZ4", "123456789ZZ4")]),
        ("IBAN GB82 WEST 1234 5698 7654 32.", [("iban", "GB82 WEST 1234 5698 7654 32", "GB82WEST12345698765432")]),
        ("IBAN GB82 WEST 1234 5698 7654 33.", []),
        (
            "PREGÃO ELETRÔNICO Nº 058/2025\nPROCESSO N° 075/2025",
            [("tender", "058/2025", "058/2025"), ("process", "075/2025", "075/2025")],
        ),
        ("CREA/SP nº 5061234567", [("crea", "5061234567", "SP/5061234567")]),
        ("RG nº 12.345.678-9 SSP/SP", [("rg", "12.345.678-9", "123456789")]),
        ("o contrato 3 e o concurso 5", []),
    ],
)
def test_identifiers(text: str, expected: list) -> None:
    found = get_identifier_annotation_list(text)
    assert [(a.kind, text[slice(*a.coords)], a.value) for a in found] == expected


def test_cpf_is_personal_data_and_no_phone() -> None:
    text = "CPF 529.982.247-25, tel. (11) 91234-5678"
    cpf, phone = get_pii_annotation_list(text)
    assert isinstance(cpf, SsnAnnotation)
    assert (cpf.coords, cpf.number) == ((4, 18), "52998224725")
    assert isinstance(phone, PhoneAnnotation)
    assert (phone.coords, phone.phone) == ((25, 40), "11912345678")


def test_company_number_is_not_personal_data() -> None:
    assert get_pii_annotation_list("CNPJ 11.222.333/0001-81, NIPC 501442600") == []


@pytest.mark.parametrize(
    ("text", "region", "phones"),
    [
        ("+351 912 345 678", None, ["351912345678"]),
        ("Telemóvel: 912345678", None, ["912345678"]),
        ("912 345 678", None, []),
        ("912 345 678", "PT", ["912345678"]),
        ("exercícios de 2019-2020 e 2020-2021", None, []),
        ("processo 0001234-13.2020.8.26.0100", None, []),
    ],
)
def test_phones(text: str, region: str | None, phones: list[str]) -> None:
    assert [a.phone for a in get_phone_annotation_list(text, region=region)] == phones


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("ACME Ltda. (doravante denominada “CONTRATANTE”), adiante designada por Cedente,", ["CONTRATANTE", "Cedente"]),
        ("(em conjunto, as “Partes” e, individualmente, “Parte”)", ["Partes", "Parte"]),
        ("para os efeitos deste Contrato, «Afiliada» significa qualquer sociedade", ["Afiliada"]),
        (
            "Para os efeitos desta Lei, considera-se:\nI - dado pessoal: informação;\nII - titular: pessoa",
            ["dado pessoal", "titular"],
        ),
        ("Art. 2° Consumidor é toda pessoa física ou jurídica", ["Consumidor"]),
        ("a Comissão de Valores Mobiliários (CVM) e São Paulo (SP)", ["CVM"]),
        ("O contrato é nulo. § 1° é todo", []),
        ("Considera-se nula a cláusula", []),
        ('Ele disse "não" e a cláusula "Foro" é nula', []),
    ],
)
def test_definitions(text: str, names: list[str]) -> None:
    found = get_definition_annotation_list(text)
    assert [a.name for a in found] == names
    assert [text[slice(*a.coords)] for a in found] == [a.name for a in found]
