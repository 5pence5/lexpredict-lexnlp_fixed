"""Definitions, conditions and constraints in German, Spanish and Portuguese."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import time
from importlib import import_module

import pytest


def extract(language: str, kind: str, text: str) -> list:
    return getattr(import_module(f"lexnlp.extract.{language}.{kind}s"), f"get_{kind}_annotation_list")(text)


@pytest.mark.parametrize(
    "language, text, expected",
    [
        (
            "de",
            "Wenn der Mieter nicht zahlt, kann der Vermieter kündigen.",
            ("wenn", "condition", "der Mieter nicht zahlt", "kann der Vermieter kündigen"),
        ),
        (
            "de",
            "Kommt der Mieter in Verzug, kann der Vermieter kündigen.",
            ("kommt", "condition", "der Mieter in Verzug", "kann der Vermieter kündigen"),
        ),
        (
            "es",
            "Si el arrendatario no paga la renta, el arrendador podrá resolver el contrato.",
            ("si", "condition", "el arrendatario no paga la renta", "el arrendador podrá resolver el contrato"),
        ),
        (
            "es",
            "La cesión está prohibida, salvo que el arrendador la autorice.",
            ("salvo que", "exception", "el arrendador la autorice", "La cesión está prohibida"),
        ),
        (
            "pt",
            "Caso o locatário não pague o aluguel, o locador poderá rescindir o contrato.",
            ("caso", "condition", "o locatário não pague o aluguel", "o locador poderá rescindir o contrato"),
        ),
        (
            "pt",
            "O serviço continua, sem prejuízo das multas previstas.",
            ("sem prejuízo das", "override", "multas previstas", "O serviço continua"),
        ),
    ],
)
def test_conditions(language, text, expected):
    (found,) = extract(language, "condition", text)
    assert (found.condition, found.kind, found.clause, found.governed) == expected
    assert found.locale == language
    assert text[slice(*found.clause_coords)] == found.clause
    assert text[slice(*found.cue_coords)].lower() == found.condition


@pytest.mark.parametrize(
    "language, text, expected",
    [
        ("de", "Die Haftung ist auf höchstens 10.000 Euro beschränkt.", ("<=", "10.000 Euro", "money")),
        ("de", "Der Bericht ist innerhalb von zwei Wochen vorzulegen.", ("<=", "zwei Wochen", "duration")),
        ("de", "Die Kündigung muss vor Ablauf der Frist zugehen.", ("<", "Ablauf der Frist", "event")),
        ("es", "La multa no será superior a 1.500,50 euros.", ("<=", "1.500,50 euros", "money")),
        ("es", "El pago se hará en el plazo de treinta días.", ("<=", "treinta días", "duration")),
        ("es", "Se exige un capital de al menos el 25% del total.", (">=", "25%", "percent")),
        ("pt", "A multa não poderá exceder a 10% do valor.", ("<=", "10%", "percent")),
        ("pt", "O pagamento será feito em até 30 (trinta) dias.", ("<=", "30 (trinta) dias", "duration")),
    ],
)
def test_constraints(language, text, expected):
    (found,) = extract(language, "constraint", text)
    assert (found.operator, found.value, found.value_type) == expected
    assert text[slice(*found.value_coords)] == found.value


@pytest.mark.parametrize(
    "language, text",
    [
        ("de", "Der Vertrag läuft vom 1. Januar 2024 bis zum 31. Dezember 2024."),  # a period has no limit
        ("es", "El contrato es válido desde el 1 de enero de 2024 hasta el 31 de diciembre de 2024."),
        ("pt", "A sessão terminou e, após isso, a ata foi assinada."),
    ],
)
def test_not_constraints(language, text):
    assert extract(language, "constraint", text) == []


@pytest.mark.parametrize(
    "language, text, expected",
    [
        (
            "de",
            "Die Muster GmbH, Berlin (nachfolgend „Auftraggeber“ genannt), schließt mit der Beispiel AG "
            "(nachfolgend „Auftragnehmer“) diesen Vertrag.",
            [("Auftraggeber", "inline", "Muster GmbH, Berlin"), ("Auftragnehmer", "inline", "Beispiel AG")],
        ),
        ("de", "»Know-how« bezeichnet alle Kenntnisse.", [("Know-how", "means", "alle Kenntnisse")]),
        (
            "es",
            'La empresa Ejemplo S.A., con domicilio en Madrid (en adelante, el "Cliente") y la sociedad Muestra S.L. '
            '(en lo sucesivo, "el Proveedor") acuerdan.',
            [
                ("Cliente", "inline", "Ejemplo S.A., con domicilio en Madrid"),
                ("el Proveedor", "inline", "Muestra S.L."),
            ],
        ),
        (
            "es",
            "«Territorio» tendrá el significado que se le atribuye en la Cláusula 2.",
            [("Territorio", "reference", "la Cláusula 2")],
        ),
        (
            "es",
            'Se entiende por "Día Hábil" cualquier día que no sea sábado.',
            [("Día Hábil", "means", "cualquier día que no sea sábado")],
        ),
        (
            "pt",
            "A Modelo S.A., doravante denominada CONTRATADA, presta os serviços.",
            [("CONTRATADA", "inline", "Modelo S.A.")],
        ),
        (
            "pt",
            "Definições:\na) Obra — a ponte;\nb) Prazo — o período de execução;\nc) MPA ou Poder Concedente — o Ministério.",
            [
                ("Obra", "means", "a ponte"),
                ("Prazo", "means", "o período de execução"),
                ("MPA", "means", "o Ministério"),
                ("Poder Concedente", "means", "o Ministério"),
            ],
        ),
    ],
)
def test_definitions(language, text, expected):
    found = extract(language, "definition", text)
    assert [(a.name, a.kind, a.definition) for a in found] == expected
    assert all(text[slice(*a.coords)] == a.name for a in found)


@pytest.mark.parametrize(
    "language, text",
    [
        ("de", "Der Vertrag ist nichtig. Der Mieter ist zur Zahlung verpflichtet."),
        ("es", "El contrato es nulo. El cliente es responsable de los daños."),
        (
            "es",
            "1. Objeto: El contratista deberá construir.\n2. Plazo: La obra deberá terminar.\n3. Precio: El cliente pagará.",
        ),
        ("pt", "I - o cônjuge não separado;\nII - os herdeiros;\nIII - os credores;\nIV - a União."),
        ("pt", "O contrato é nulo."),
    ],
)
def test_not_definitions(language, text):
    assert extract(language, "definition", text) == []


@pytest.mark.parametrize("language", ["de", "es", "pt"])
@pytest.mark.parametrize("kind", ["definition", "condition", "constraint"])
def test_repetitive_text_takes_linear_time(language, kind):
    pieces = ("\n\n", "  ", "“A”, ", "(ABC) ", "wenn ", "si ", "se ", "hasta ", "a) A: ", "12 ", "(")
    start = time.perf_counter()
    for piece in pieces:
        extract(language, kind, piece * (8000 // len(piece)))
    assert time.perf_counter() - start < 15


@pytest.mark.parametrize(
    ("language", "text", "names"),
    [
        (
            "pt",
            "Art. 2° Consumidor é toda pessoa física ou jurídica que adquire produto.\n\n"
            "§ 1° Produto é qualquer bem, móvel ou imóvel.",
            ["Consumidor", "Produto"],
        ),
        (
            "es",
            "Artículo 3. Proveedor es toda persona que vende bienes de manera habitual.",
            ["Proveedor"],
        ),
    ],
)
def test_definitions_of_a_statute_stand_behind_its_section_numbers(language, text, names):
    assert [ant.name for ant in extract(language, "definition", text)] == names


@pytest.mark.parametrize(
    ("language", "text", "names"),
    [
        ("de", "nach dem Abfallwirtschaftsgesetz 2002 (AWG 2002)", ["AWG 2002"]),
        ("de", "die Verordnung (im Folgenden: Verordnung Nr. 269/2014) sieht", ["Verordnung Nr. 269/2014"]),
        ("de", "„Dienste“ hat die in Ziffer 3 festgelegte Bedeutung.", ["Dienste"]),
        ("de", 'Im Sinne dieses Vertrages bedeutet "Lizenz" das Recht zur Nutzung.', ["Lizenz"]),
        ("de", "(1) Unternehmer ist eine natürliche oder juristische Person, die handelt.", ["Unternehmer"]),
        ("de", "Art. 47 („Recht auf einen wirksamen Rechtsbehelf“) der Charta", []),
        ("es", "(individualmente, la “Parte” y, conjuntamente, las “Partes”)", ["Parte", "Partes"]),
        (
            "es",
            "se entiende por:\n\nI. Aviso de Privacidad: Documento físico.\nII. Bases de datos: El conjunto.\n",
            ["Aviso de Privacidad", "Bases de datos"],
        ),
        ("es", "Se considerará resuelto el contrato.", []),
        ("es", "De 2020 en adelante, El Corte Inglés,", []),
        (
            "pt",
            "Para os efeitos desta Lei, considera-se:\nI - dado pessoal: informação;\nII - titular: pessoa",
            ["dado pessoal", "titular"],
        ),
        ("pt", "Considera-se nula a cláusula", []),
        ("pt", "a Comissão de Valores Mobiliários (CVM) e São Paulo (SP)", ["CVM"]),
    ],
)
def test_names_of_definitions(language, text, names):
    assert [ant.name for ant in extract(language, "definition", text)] == names
