"""Coverage tests for lexnlp.extract.en.entities.nltk_maxent."""

from lexnlp.extract.en.entities.nltk_maxent import get_geopolitical, get_parties_as


def test_get_geopolitical_strict_keeps_a_town_apart_from_its_state():
    text = "The plant in Danville, California and the office in Perth, Australia"
    assert list(get_geopolitical(text)) == ["Danville, California", "Perth, Australia"]
    assert list(get_geopolitical(text, strict=True)) == ["Danville", "California", "Perth", "Australia"]


def test_get_geopolitical_does_not_join_places_side_by_side():
    assert list(get_geopolitical("US and France signed the treaty.")) == ["US", "France"]
    assert list(get_geopolitical("France & really went to Paris.")) == ["France", "Paris"]


def test_get_geopolitical_return_source_gives_the_sentence():
    text = "Acme is based in France. It sells to Japan."
    assert list(get_geopolitical(text, return_source=True)) == [
        ("France", "Acme is based in France."),
        ("Japan", "It sells to Japan."),
    ]


def test_get_parties_as_skips_date_party_type():
    assert list(get_parties_as("Acme LLC as of March 1, 2020 shall pay.")) == []


def test_get_parties_as_no_match_yields_nothing():
    assert list(get_parties_as("There is nothing to see here.")) == []


def test_get_parties_as_yields_company_and_party_type():
    parties = list(get_parties_as("Acme LLC as the Seller shall pay."))
    assert parties == [("Acme", "LLC", None, "Seller shall pay")]
