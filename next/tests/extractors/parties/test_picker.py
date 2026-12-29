# SPDX-License-Identifier: MIT
"""The small learned reader. All names are invented."""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from lexnext import extract
from lexnext.extractors.parties import extract_parties, picker
from lexnext.extractors.parties.candidates import FEATURES, find_candidates
from lexnext.extractors.parties.extract import find_drafts, prepare
from lexnext.extractors.parties.picker import Weights, chance, choose, pick, read_weights

_TERMS = (
    "ALLOTMENT RULES\n\nAlder Parish Council lets garden plots. These rules apply to "
    "every plot.\n\n1. The plot holder shall pay the rent each April. The plot holder shall keep "
    "paths clear and must not keep bees without leave.\n\n2. The Council shall mend the outer "
    "fence. The Council may enter a plot after a day's notice. The Council shall keep the water "
    "on from April to October.\n\n3. The plot holder must not let the plot to anyone else. If "
    "the plot holder leaves, the plot holder shall clear the shed.\n\n"
    + "4. Tools may be kept in the shed at the owner's risk. Dogs stay on a lead near the pond. "
    * 14
    + "\n\n5. The plot holder agrees to these rules by paying the rent to Alder Parish Council.\n"
)


def test_candidates_stand_in_the_text():
    text = prepare(_TERMS)
    found = find_candidates(text, find_drafts(text))
    assert {"alderparishcouncil", "council", "plotholder"} <= {c.key for c in found}
    for c in found:
        assert " ".join(text[c.start : c.end].split()) == c.name
        assert len(c.row()) == len(FEATURES)
        if c.label_span:
            assert text[slice(*c.label_span)] == c.label


def test_weights_fit_the_figures():
    data = json.loads(files(picker.__package__).joinpath("picker.json").read_text("utf-8"))
    weights = read_weights(data)
    assert weights.trees
    assert 0 < weights.least <= weights.take < 1
    with pytest.raises(ValueError, match="other figures"):
        read_weights({**data, "features": [*FEATURES[1:], "new"]})


def test_chance_walks_the_trees():
    weights = Weights(((0, 5.0, -2.0, (1, 0.5, 0.0, 2.0)),), 0.5, 0.1)
    assert chance(weights, [5, 1]) == pytest.approx(0.1192, abs=1e-4)
    assert chance(weights, [6, 0]) == 0.5
    assert chance(weights, [6, 1]) == pytest.approx(0.8808, abs=1e-4)


def test_never_two_names_for_one_party():
    text = prepare(
        "An agreement between Alder Housing Agency (AHA) and Birch Borough Council (“Birch”).\n"
        "AHA shall pay Birch. Birch shall build.\n"
    )
    found = find_candidates(text, [])
    chosen = choose(found, [0.9 if c.figures["cnt"] else 0.0 for c in found], 0.5, 0.1)
    keys = [c.key for c, _ in chosen]
    assert len({"alderhousingagency", "aha"} & set(keys)) <= 1
    assert len({"birchboroughcouncil", "birch"} & set(keys)) <= 1


def test_terms_of_a_public_body():
    found = extract_parties(_TERMS).parties
    assert found[0].name == "Alder Parish Council"
    assert "plot holder" in {a.text for p in found for a in p.aliases}


def test_rules_alone_can_be_asked_for():
    assert all(p.rules_agree is not None for p in extract_parties(_TERMS).parties)
    assert all(p.rules_agree is None for p in extract_parties(_TERMS, picker=False).parties)


def test_clear_opening_and_short_text_keep_the_rules_list():
    opening = (
        "This agreement is made between Alder Oil, Inc., a Delaware corporation (the “Seller”), "
        "and Birch Capital LLC, a Nevada limited liability company (the “Buyer”).\n"
    )
    never = Weights((9.0,), 0.5, 0.5)  # every name is a party
    for text in (opening + "The Seller shall sell. " * 100, "Alder pays Birch. Marlow signs."):
        drafts = find_drafts(prepare(text))
        assert pick(prepare(text), drafts, never) is drafts


def test_engine_says_which_reading_found_a_party():
    parties = extract(_TERMS, kinds={"party"}).of_kind("party")
    assert parties
    assert {p.provenance.rule_id for p in parties} <= {"model_only", "model_and_rules"}


@pytest.mark.parametrize(
    "text",
    [
        "Alder Birch, " * 8000,
        "Alder and " * 9000,
        '("' * 40000,
        "between among " * 7000,
        " ".join(f"the Alder{i} shall" for i in range(6000)),
        "[Alder] " * 9000,
        "\n" * 90000,
    ],
)
def test_long_texts_are_read_quickly(text: str):
    find_candidates(text, [])
