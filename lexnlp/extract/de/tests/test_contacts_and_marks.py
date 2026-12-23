"""Web addresses, phone numbers, emails, trademarks and company names in German text."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.de.pii import get_email_list, get_phone_annotation_list
from lexnlp.extract.de.trademarks import get_entity_suffix_list, get_trademark_annotation_list
from lexnlp.extract.de.urls import get_url_annotation_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Siehe https://www.bgbl.de/xaver/start.xav?a=1, dort.", ["https://www.bgbl.de/xaver/start.xav?a=1"]),
        ("(www.muster.de).", ["www.muster.de"]),
        ("unter gesetze-im-internet.de/bgb/__1.html abrufbar", ["gesetze-im-internet.de/bgb/__1.html"]),
        ("„https://a.at/Recht_(Begriff)“", ["https://a.at/Recht_(Begriff)"]),
        ("E-Mail info@muster.de; z.B. etc. Vertrag.Die Parteien", []),
    ],
)
def test_urls(text, expected):
    found = get_url_annotation_list(text)
    assert [url.url for url in found] == expected
    assert [text[slice(*url.coords)] for url in found] == expected


@pytest.mark.parametrize(
    ("text", "surface", "digits"),
    [
        ("Tel.: +49 (0)30 123456-0, Fax", "+49 (0)30 123456-0", "49301234560"),
        ("Büro (030) 12 34 56", "(030) 12 34 56", "030123456"),
        ("Büro 089/1234567.", "089/1234567", "0891234567"),
        ("mobil 0171 1234567", "0171 1234567", "01711234567"),
        ("Zürich, 044 123 45 67", "044 123 45 67", "0441234567"),
        ("Wien, +43 1 531 15-0", "+43 1 531 15-0", "431531150"),
        ("Telefax: 06221 / 12 34-0", "06221 / 12 34-0", "0622112340"),
        ("Tel. 030 123456", "030 123456", "030123456"),
    ],
)
def test_phones(text, surface, digits):
    (phone,) = get_phone_annotation_list(text)
    assert (phone.text, phone.phone) == (surface, digits)
    assert phone.coords == (text.index(surface), text.index(surface) + len(surface))


@pytest.mark.parametrize(
    "text",
    [
        "IBAN DE89 3704 0044 0532 0130 00",
        "01067 Dresden",
        "HRB 12345, 5 O 123/20",
        "am 01.02.2020, Rechnung 012/2020",
        "Az. 0123/123456",
        "0171,50 EUR",
    ],
)
def test_no_phones(text):
    assert get_phone_annotation_list(text) == []


def test_emails():
    text = "info@muster.de, max.muster(at)firma.co.at. a@b"
    assert get_email_list(text) == ["info@muster.de", "max.muster@firma.co.at"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Persil® und Uhu (R)", [("Persil", "Persil®"), ("Uhu", "Uhu (R)")]),
        ("Die Wortmarke „Nivea“ ist", [("Nivea", "Nivea")]),
        ("Die Coca Cola® wird", [("Coca Cola", "Coca Cola®")]),
        ("die Marke ist (c) 2020 geschützt", []),
    ],
)
def test_trademarks(text, expected):
    found = get_trademark_annotation_list(text)
    assert [(mark.trademark, text[slice(*mark.coords)]) for mark in found] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Die Muster GmbH & Co. KG und die Siemens AG, München", ["Muster GmbH & Co. KG", "Siemens AG"]),
        (
            "Zwischen der Müller & Söhne OHG, Köln, und der Beispiel Ges.m.b.H. in Wien",
            ["Müller & Söhne OHG", "Beispiel Ges.m.b.H."],
        ),
        ("Verein der Freunde e.V.", ["Verein der Freunde e.V."]),
        ("Start UG (haftungsbeschränkt)", ["Start UG (haftungsbeschränkt)"]),
        ("Er will eine GmbH gründen. Die GmbH & Co. KG haftet.", []),
    ],
)
def test_company_names(text, expected):
    found = get_entity_suffix_list(text)
    assert [company.trademark for company in found] == expected
    assert [text[slice(*company.coords)] for company in found] == expected
