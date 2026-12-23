"""Tax and company numbers of Spain and Latin America. The numbers are public ones of authorities and big companies."""

import pytest

from lexnlp.extract.es.identifiers import get_identifier_annotations, get_identifier_list
from lexnlp.extract.es.tests.marked_text import read_marked


@pytest.mark.parametrize(
    ("marked", "kind", "value", "country"),
    [
        ("con CIF [[A-28.015.865]], y", "cif", "A28015865", "ES"),
        ("VAT [[ESB12345674]].", "vat", "ESB12345674", "ES"),
        ("en la cuenta [[ES91 2100 0418 4502 0005 1332]] del", "iban", "ES9121000418450200051332", "ES"),
        ("folio 56, hoja [[M-123456]], inscripción 1ª", "hoja", "M-123456", "ES"),
        ("RFC [[SAT970701NN3]]", "rfc", "SAT970701NN3", "MX"),
        ("CURP [[HEGG560427MVZRRL04]]", "curp", "HEGG560427MVZRRL04", "MX"),
        ("CUIT [[30-50001091-2]]", "cuit", "30500010912", "AR"),
        ("RUT [[60.803.000-K]]", "rut", "60803000K", "CL"),
        ("NIT [[890.903.938-8]]", "nit", "8909039388", "CO"),
        ("RUC N° [[20131312955]]", "ruc", "20131312955", "PE"),
    ],
)
def test_identifier(marked, kind, value, country):
    text, spans = read_marked(marked)
    (found,) = get_identifier_annotations(text)
    assert [found.coords] == spans
    assert (found.kind, found.value, found.country) == (kind, value, country)


@pytest.mark.parametrize(
    "text",
    [
        "NIT 890.903.938-7",
        "RFC SAT970701NN4",
        "CUIT 30-50001091-3",
        "RUT 60.803.000-1",
        "RUC 20131312956",
        "ES92 2100 0418 4502 0005 1332",
    ],
)
def test_wrong_check_digit(text):
    assert get_identifier_list(text) == []


@pytest.mark.parametrize("number", ["30500010912", "20131312955", "60803000-K"])
def test_bare_numbers_need_context(number):
    assert get_identifier_list(f"el expediente {number} del archivo") == []


def test_region_is_context():
    (found,) = get_identifier_annotations("la empresa 20131312955 firma", region="PE")
    assert found.kind == "ruc"
