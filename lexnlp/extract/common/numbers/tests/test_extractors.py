from decimal import Decimal

import pytest

from lexnlp.extract.common.numbers import units
from lexnlp.extract.common.numbers.extractors import add_unit
from lexnlp.extract.en.distances import get_distance_list


@pytest.fixture
def own_units(monkeypatch):
    monkeypatch.setattr(units, "UNIT_KINDS", dict(units.UNIT_KINDS))
    monkeypatch.setitem(units.UNITS, "en", dict(units.UNITS["en"]))


@pytest.mark.usefixtures("own_units")
def test_units_can_be_added():
    text = "3 Furlongs or 5 miles"
    assert get_distance_list(text) == [(Decimal(5), "mile")]
    add_unit("en", "furlong", "length", ["furlong", "furlongs"])
    assert get_distance_list(text) == [(Decimal(3), "furlong"), (Decimal(5), "mile")]


@pytest.mark.usefixtures("own_units")
@pytest.mark.parametrize(
    ("unit", "kind", "form"),
    [("furlong", "distance", "furlong"), ("mile", "area", "furlong"), ("furlong", "length", "miles")],
)
def test_units_that_contradict_are_refused(unit, kind, form):
    with pytest.raises(ValueError, match=r"none of|already"):
        add_unit("en", unit, kind, [form])
    assert "furlong" not in units.UNITS["en"]
