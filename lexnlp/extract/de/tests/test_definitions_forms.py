"""Definitions as they are written in contracts, statutes and decisions."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.de.definitions import get_definition_annotation_list, get_definition_list


def _terms(text):
    annotations = get_definition_annotation_list(text)
    for ant in annotations:
        assert " ".join(text[slice(*ant.coords)].split()) == ant.name
        assert ant.text
    return [ant.name for ant in annotations]


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("Die Max GmbH (nachfolgend „Verkäufer“ genannt) verkauft", ["Verkäufer"]),
        ("Die Max GmbH (nachfolgend »Auftraggeber« genannt) und", ["Auftraggeber"]),
        ("Die Max AG (nachfolgend «Mieterin») und", ["Mieterin"]),
        ("Die Max GmbH – nachstehend Auftragnehmerin genannt – und", ["Auftragnehmerin"]),
        ("die Verordnung in ihrer Fassung (im Folgenden: Verordnung Nr. 269/2014) sieht", ["Verordnung Nr. 269/2014"]),
        ("(im Folgenden „T1“ oder „Tochter“)", ["T1", "Tochter"]),
        ("(jeweils eine „Partei“ und gemeinsam die „Parteien“)", ["Partei", "Parteien"]),
        ("„Arbeitstag“ bedeutet jeden Tag, an dem Banken geöffnet sind.", ["Arbeitstag"]),
        ("Als „Mangel“ gilt jede Abweichung.", ["Mangel"]),
        ("Unter „Wartung“ verstehen die Parteien die Pflege der Software.", ["Wartung"]),
        ("„Dienste“ hat die in Ziffer 3 festgelegte Bedeutung.", ["Dienste"]),
        ('Im Sinne dieses Vertrages bedeutet "Lizenz" das Recht zur Nutzung.', ["Lizenz"]),
        ("1. „personenbezogene Daten“ alle Informationen, die", ["personenbezogene Daten"]),
        ("Werktage im Sinne dieses Vertrages sind alle Tage außer Sonntagen.", ["Werktage"]),
        ("Verbraucher ist jede natürliche Person, die ein Rechtsgeschäft abschließt.", ["Verbraucher"]),
        ("(1) Unternehmer ist eine natürliche oder juristische Person, die handelt.", ["Unternehmer"]),
        ("1.\nist Nutzer jede Person, die", ["Nutzer"]),
        ("das Bundesamt für Justiz (BfJ) entscheidet", ["BfJ"]),
        ("nach dem Abfallwirtschaftsgesetz 2002 (AWG 2002)", ["AWG 2002"]),
    ],
)
def test_definition(text, terms):
    assert _terms(text) == terms


@pytest.mark.parametrize(
    "text",
    [
        "Der Vertrag ist nichtig.",
        "Gerichtsstand ist Berlin.",
        "Voraussetzung ist ein Antrag, der begründet ist.",
        "Die Klägerin ist Unternehmer im Sinne des § 14 BGB.",
        "Dies bedeutet einen Verstoß gegen den Vertrag.",
        "Zusätzlich ist eine Meldung erforderlich, die schriftlich erfolgt.",
        "die im Folgenden genannten Personen",
        "Art. 47 („Recht auf einen wirksamen Rechtsbehelf“) der Charta",
        "Verordnung (EU) 2016/679",
        "100 Zloty (PLN)",
        "Er sagte „Hallo“ zu ihr.",
        "",
    ],
)
def test_no_definition(text):
    assert _terms(text) == []


def test_position_and_passage():
    text = "Der Preis steht fest. Die Max GmbH (nachfolgend „Verkäufer“ genannt) haftet. Sie zahlt."
    (ant,) = get_definition_annotation_list(text)
    assert ant.coords == (49, 58)
    assert ant.text == "Max GmbH (nachfolgend „Verkäufer“"
    assert ant.definition == "Max GmbH"
    assert get_definition_list(text)[0]["tags"]["Extracted Entity Definition Name"] == "Verkäufer"


def test_a_quoted_term_defined_as_this_document() -> None:
    text = '"Vertrag" ist dieser Vertrag.'
    assert [text[slice(*ant.coords)] for ant in get_definition_annotation_list(text)] == ["Vertrag"]
