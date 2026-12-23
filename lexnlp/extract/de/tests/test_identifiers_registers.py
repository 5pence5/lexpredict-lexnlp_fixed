"""Identifiers of Germany, Austria and Switzerland in sentences."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.de.identifiers import get_identifier_annotation_list


@pytest.mark.parametrize(
    ("text", "kind", "value", "surface", "country"),
    [
        ("Amtsgericht Charlottenburg, HRB 12345 B, vertreten", "hrb", "HRB 12345 B", "HRB 12345 B", "DE"),
        ("HRB 12345 AG München", "hrb", "HRB 12345", "HRB 12345", "DE"),
        ("unter HRB747866) plant", "hrb", "HRB 747866", "HRB747866", "DE"),
        ("unter HRA\n204263, plant", "hra", "HRA 204263", "HRA\n204263", "DE"),
        ("HRB Nr. 123", "hrb", "HRB 123", "HRB Nr. 123", "DE"),
        ("Amtsgericht Mainz GnR 40010", "gnr", "GnR 40010", "GnR 40010", "DE"),
        ("im Vereinsregister unter VR 1234 eingetragen", "vr", "VR 1234", "VR 1234", "DE"),
        ("Handelsgericht Wien, FN 123456 a", "fn", "FN 123456 a", "FN 123456 a", "AT"),
        ("Firmenbuchnummer: 56247 t", "fn", "FN 56247 t", "56247 t", "AT"),
        ("UID: ATU12345675.", "uid_at", "ATU12345675", "ATU12345675", "AT"),
        ("CHE-116.281.710 MWST", "uid_ch", "CHE-116.281.710 MWST", "CHE-116.281.710 MWST", "CH"),
        ("IBAN DE10 5509 1200 0082 5745 06\nUr", "iban", "DE10550912000082574506", "DE10 5509 1200 0082 5745 06", "DE"),
        ("IBAN: AT61 1904 3002 3457 3201", "iban", "AT611904300234573201", "AT61 1904 3002 3457 3201", "AT"),
        ("Steuernummer: 26/669/00016", "steuernummer", "26/669/00016", "26/669/00016", "DE"),
        ("W-IdNr.: DE136695976-00001", "w_idnr", "DE136695976-00001", "DE136695976-00001", "DE"),
        ("LEI: 529900T8BM49AURSDO55", "lei", "529900T8BM49AURSDO55", "529900T8BM49AURSDO55", None),
        ("AHV-Nr. 756.9217.0769.85", "ahv", "756.9217.0769.85", "756.9217.0769.85", "CH"),
        ("BIC: GENODE61AZY", "bic", "GENODE61AZY", "GENODE61AZY", "DE"),
        ("Vergabenummer: 2023-0815/A.", "tender", "2023-0815/A", "2023-0815/A", None),
        ("Vertrags-Nr. 4711/22.", "contract", "4711/22", "4711/22", None),
    ],
)
def test_identifier(text, kind, value, surface, country):
    (match,) = get_identifier_annotation_list(text)
    assert (match.kind, match.value, match.surface, match.country) == (kind, value, surface, country)
    assert text[slice(*match.coords)] == surface


@pytest.mark.parametrize(
    "text",
    [
        "Artikelnummer 47036892816",  # a valid Steuer-IdNr, but nothing says it is one
        "CHE-123.456.789",
        "DE89370400440532013001",
        "AHV 756.9217.0769.86",
        "ATU12345678",
        "vgl. FN 12 a",
        "VR 1234 Bank",
        "Vertragsnummer vom 12.05.2020",
        "Telefon 06731 4970",
    ],
)
def test_no_identifier(text):
    assert get_identifier_annotation_list(text) == []


def test_document_order_without_overlaps():
    text = "HRB 7, IBAN DE10 5509 1200 0082 5745 06, USt-IdNr. DE136695976"
    assert [m.kind for m in get_identifier_annotation_list(text)] == ["hrb", "iban", "ust_idnr"]


def test_region_names_the_country_of_a_labelled_number():
    assert get_identifier_annotation_list("Vergabenummer: 2023-0815", region="at")[0].country == "AT"
