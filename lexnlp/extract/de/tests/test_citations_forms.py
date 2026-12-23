"""References to the gazettes of Germany, Austria, Switzerland and the European Union."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.de.citations import get_citation_annotation_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "geändert durch Artikel 1 des Gesetzes vom 14. März 2023 (BGBl. 2023 I Nr. 45).",
            ("Artikel 1 des Gesetzes vom 14. März 2023 (BGBl. 2023 I Nr. 45)", "BGBl", "I", 2023, None, "45"),
        ),
        ("(BGBl. 2002 I S. 738)", ("BGBl. 2002 I S. 738", "BGBl", "I", 2002, 738, "")),
        ("BGBl I 2021, 3436 und", ("BGBl I 2021, 3436", "BGBl", "I", 2021, 3436, "")),
        ("Art. 1 G v. 22.12.2023 I Nr. 411", ("Art. 1 G v. 22.12.2023 I Nr. 411", "BGBl", "I", None, None, "411")),
        ("idF BGBl. I Nr. 100/2018, gilt", ("BGBl. I Nr. 100/2018", "BGBl", "I", 2018, None, "100")),
        ("BGBl. Nr. 194/1961.", ("BGBl. Nr. 194/1961", "BGBl", "", 1961, None, "194")),
        ("idF BGBl I 13/2024", ("BGBl I 13/2024", "BGBl", "I", 2024, None, "13")),
        ("JGS Nr. 946/1811", ("JGS Nr. 946/1811", "JGS", "", 1811, None, "946")),
        ("GV. NRW. S. 666", ("GV. NRW. S. 666", "GV", "", None, 666, "")),
        ("das OR (SR 220) und", ("SR 220", "SR", "", None, None, "220")),
        ("AS 2011 725;", ("AS 2011 725", "AS", "", 2011, 725, "")),
        ("(ABl. L 119 vom 4.5.2016, S. 1)", ("ABl. L 119 vom 4.5.2016, S. 1", "ABl", "L", None, 1, "119")),
        ("(ABl. EU Nr. L 119 S. 1)", ("ABl. EU Nr. L 119 S. 1", "ABl", "L", None, 1, "119")),
        ("(ABl. 2014, L 78, S. 6)", ("ABl. 2014, L 78, S. 6", "ABl", "L", 2014, 6, "78")),
        (
            "(ABl. L, 2024/1689, 12.7.2024, ELI)",
            ("ABl. L, 2024/1689, 12.7.2024", "ABl", "L", 2024, None, "1689"),
        ),
        ("BT-Drucks. 19/1234, S. 12", ("BT-Drucks. 19/1234, S. 12", "BT-Drs", "", None, 12, "19/1234")),
        ("BAnz AT 12.03.2019 B1", ("BAnz AT 12.03.2019 B1", "BAnz", "", None, None, "B1")),
    ],
)
def test_gazettes(text, expected):
    (citation,) = get_citation_annotation_list(text)
    start = text.index(expected[0])
    assert citation.coords == (start, start + len(expected[0]))
    assert expected == (
        citation.text,
        citation.reporter,
        citation.part,
        citation.year,
        citation.page,
        citation.issue,
    )


@pytest.mark.parametrize(
    "text",
    [
        "Das Gesetz wird im BGBl. veröffentlicht.",
        "Vertrag vom 1. April 2015 (Anlage I)",
        "SR 22 und AS 2011",
        "Die GV fand 2019 statt.",
        "am 1. Mai 2019 I Teil",
    ],
)
def test_no_gazettes(text):
    assert get_citation_annotation_list(text) == []
