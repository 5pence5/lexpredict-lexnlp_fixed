"""Dates as they are written in German, Austrian and Swiss documents."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import datetime
import subprocess
import sys

import pytest

from lexnlp.extract.de.dates import get_date_annotation_list, get_date_list


def _dates(text):
    annotations = get_date_annotation_list(text)
    for ant in annotations:
        assert ant.text == text[slice(*ant.coords)]
        assert isinstance(ant.date, datetime.datetime)
    return [(ant.text, ant.date.strftime("%Y-%m-%d")) for ant in annotations]


@pytest.mark.parametrize(
    ("text", "span", "date"),
    [
        ("01.02.2020 in Kraft getreten", "01.02.2020", "2020-02-01"),
        ("am 1.3.2024, spätestens", "1.3.2024", "2024-03-01"),
        ("am 1. 3. 2024.", "1. 3. 2024", "2024-03-01"),
        ("Freitag, den 1. März 2024, um 9 Uhr", "1. März 2024", "2024-03-01"),
        ("am 15. Jänner 2024", "15. Jänner 2024", "2024-01-15"),
        ("am 3. Feber 2021", "3. Feber 2021", "2021-02-03"),
        ("am 1. Maerz 2024", "1. Maerz 2024", "2024-03-01"),
        ("am 3. Sept. 2021", "3. Sept. 2021", "2021-09-03"),
        ("am\n1.\nMärz 2024", "1.\nMärz 2024", "2024-03-01"),
        ("ab März 2024", "März 2024", "2024-03-01"),
        ("am 5. XII. 1945", "5. XII. 1945", "1945-12-05"),
        ("Stand 2020-03-01T10:00", "2020-03-01", "2020-03-01"),
        ("Datum: 12/31/2020", "12/31/2020", "2020-12-31"),
        ("am 01.02.20 geliefert", "01.02.20", "2020-02-01"),
        ("das Gesetz v. 23.5.49", "23.5.49", "1949-05-23"),
        ("Heute, den ersten März zweitausendzwanzig", "ersten März zweitausendzwanzig", "2020-03-01"),
        (
            "am siebzehnten Oktober eintausendneunhundertdreiundachtzig",
            "siebzehnten Oktober eintausendneunhundertdreiundachtzig",
            "1983-10-17",
        ),
    ],
)
def test_date(text, span, date):
    assert _dates(text) == [(span, date)]


@pytest.mark.parametrize(
    "text",
    [
        "den 5. d. M.",
        "am 1. März",
        "Version 1.2.10 der Software",
        "nach Ziffer 3.4.12 und 3.2.18",
        "1.2.2020.1",
        "192.168.20.20",
        "am 31.02.2020",
        "am 31. Februar 2020",
        "im März 20 Euro",
        "BGBl. 2020 I S. 1234",
        "Rs. C-311/18",
        "",
    ],
)
def test_no_date(text):
    assert _dates(text) == []


def test_document_order_and_ranges():
    text = "Vom 10.05.2020-12.05.2020 und am 1. März 2019, zuletzt am 10.05.2020."
    assert _dates(text) == [
        ("10.05.2020", "2020-05-10"),
        ("12.05.2020", "2020-05-12"),
        ("1. März 2019", "2019-03-01"),
        ("10.05.2020", "2020-05-10"),
    ]
    assert get_date_annotation_list(text)[-1].coords == (58, 68)


def test_date_behind_a_date_without_year():
    assert _dates("mit Vertrag vom 22. März/15. Juni 2004") == [("15. Juni 2004", "2004-06-15")]


def test_list_needs_no_locale():
    assert get_date_list("am 01.02.2020") == [
        {
            "location_start": 3,
            "location_end": 13,
            "value": datetime.datetime(2020, 2, 1),
            "source": "01.02.2020",
        }
    ]


def test_import_does_not_load_the_classifier():
    code = "import lexnlp.extract.de.dates as d; assert 'MODEL_DATE' not in vars(d); assert d.MODEL_DATE is not None"
    subprocess.run([sys.executable, "-c", code], check=True)
