"""Consistency of the currency and unit tables."""

import pytest

from lexnlp.extract.common.numbers import currencies, units
from lexnlp.extract.common.numbers.currency_data import ACTIVE_CODES, CLDR_NAMES, TERRITORY_CURRENCY, WITHDRAWN_CODES

LANGUAGES = ["en", "de", "es", "pt"]


def _is_lookup_form(name: str) -> bool:
    return name == name.lower() and name == " ".join(name.split())


def test_codes():
    assert len(ACTIVE_CODES) == 176  # ISO 4217 on 1 January 2026, without XTS and XXX
    assert not ACTIVE_CODES.keys() & WITHDRAWN_CODES.keys()
    assert all(len(code) == 3 and code.isupper() for code in currencies.CURRENCY_CODES)
    assert {"USD", "XCG", "ZWG", "DEM", "BGN", "BTC"} <= currencies.CURRENCY_CODES
    assert (currencies.MINOR_UNITS["USD"], currencies.MINOR_UNITS["JPY"], currencies.MINOR_UNITS["KWD"]) == (2, 0, 3)


def test_every_value_is_a_known_code():
    known = currencies.CURRENCY_CODES
    assert set(currencies.SYMBOLS.values()) <= known
    assert set(currencies.PREFIXES.values()) <= known
    assert currencies.MINOR_UNITS.keys() <= known
    assert known >= currencies.AMBIGUOUS_CODES
    assert set(TERRITORY_CURRENCY.values()) <= ACTIVE_CODES.keys()
    assert set(currencies.REGION_CURRENCY.values()) <= ACTIVE_CODES.keys()
    for language in LANGUAGES:
        assert set(currencies.NAMES[language].values()) <= known
        assert all(codes and codes <= known for codes in currencies.SHARED_NAMES[language].values())
        assert {code for code, _ in currencies.MINOR_NAMES[language].values()} <= known | {None}


@pytest.mark.parametrize("language", LANGUAGES)
def test_keys_are_lower_case_with_single_spaces(language):
    tables = [currencies.NAMES, currencies.SHARED_NAMES, currencies.MINOR_NAMES, units.UNITS]
    assert [key for table in tables for key in table[language] if not _is_lookup_form(key)] == []
    assert all(prefix == prefix.lower() and " " not in prefix for prefix in currencies.PREFIXES)


@pytest.mark.parametrize("language", LANGUAGES)
def test_no_name_is_claimed_by_two_active_currencies(language):
    owners: dict[str, set[str]] = {}
    for code, names in [*CLDR_NAMES[language].items(), *currencies._NAMES[language].items()]:
        for name in names:
            owners.setdefault(name, set()).add(code)
    clashes = {name: codes for name, codes in owners.items() if len(codes & ACTIVE_CODES.keys()) > 1}
    assert clashes.keys() <= set(currencies._SHARED_NOUNS[language]["cfa"])


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_circulating_currency_has_a_name(language):
    without_name = set(TERRITORY_CURRENCY.values()) - set(currencies.NAMES[language].values())
    assert without_name <= {"ZWG"}  # not in every CLDR language yet


@pytest.mark.parametrize(
    ("language", "name", "code"),
    [
        ("en", "canadian dollars", "CAD"),
        ("en", "u.s. dollars", "USD"),
        ("en", "pounds sterling", "GBP"),
        ("en", "turkish lira", "TRY"),
        ("en", "uruguayan pesos", "UYU"),
        ("de", "kanadischen dollar", "CAD"),
        ("de", "schweizer franken", "CHF"),
        ("de", "norwegischen kronen", "NOK"),
        ("de", "britischen pfund", "GBP"),
        ("de", "us dollar", "USD"),
        ("es", "dólares canadienses", "CAD"),
        ("es", "dolares canadienses", "CAD"),
        ("es", "pesos mexicanos", "MXN"),
        ("pt", "dólares canadenses", "CAD"),
        ("pt", "dólares canadianos", "CAD"),
        ("pt", "reais", "BRL"),
    ],
)
def test_names(language, name, code):
    assert currencies.NAMES[language][name] == code


def test_shared_names():
    assert "pesos" not in currencies.NAMES["es"]
    assert {"MXN", "CLP", "ARS", "PHP"} <= currencies.SHARED_NAMES["es"]["pesos"]
    assert currencies.SHARED_NAMES["en"]["cfa francs"] == {"XAF", "XOF"}
    assert currencies.REGION_CURRENCY["MX"] == "MXN"
    assert currencies.REGION_CURRENCY["CA"] == "CAD"
    assert "DE" not in currencies.REGION_CURRENCY


def test_ambiguity_markers_refer_to_entries():
    for language in LANGUAGES:
        known = currencies.NAMES[language].keys() | currencies.SHARED_NAMES[language].keys()
        assert known >= currencies.AMBIGUOUS_NAMES[language]
    assert currencies.CASED_PREFIXES.keys() | currencies.UNSPACED_PREFIXES <= currencies.PREFIXES.keys()
    assert all(spelling.lower() == prefix for prefix, spelling in currencies.CASED_PREFIXES.items())
    forms = units.SYMBOLS.keys() | {form for table in units.UNITS.values() for form in table}
    assert forms >= units.AMBIGUOUS_UNITS


def test_units():
    assert set(units.UNIT_KINDS.values()) == set(units.KINDS)
    entries = [*units.SYMBOLS.values(), *(entry for table in units.UNITS.values() for entry in table.values())]
    assert all(units.UNIT_KINDS[unit] == kind for kind, unit in entries)
    assert {unit for _, unit in entries} == units.UNIT_KINDS.keys()
    assert units.UNITS["en"]["square feet"] == ("area", "square_foot")
    assert units.SYMBOLS["MWh"] == ("energy", "megawatt_hour")
