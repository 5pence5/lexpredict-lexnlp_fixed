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


def _picked(text: str, *likely: str) -> list[str | None]:
    """Give the named candidates a high chance and see which are kept."""
    text = prepare(text)
    found = find_candidates(text, [])
    chances = [0.9 - likely.index(c.name) / 100 if c.name in likely else 0.0 for c in found]
    sure = picker._without_misreadings(text, found, chances)
    return [c.name for c, _ in choose(found, sure, 0.3, 0.05)]


def test_blanks_for_an_address_and_names_of_documents_are_no_parties():
    text = (
        "GRAZING CONTRACTS\n\nBetween [Name of owner] of [address of the owner] and Alder Trust.\n"
        "Alder Trust shall answer the Marlow Farm Survey each year.\n"
    )
    likely = ("GRAZING CONTRACTS", "[address of the owner]", "Marlow Farm Survey")
    assert _picked(text, *likely, "[Name of owner]", "Alder Trust") == [
        "[Name of owner]",
        "Alder Trust",
    ]


def test_short_form_goes_to_the_name_it_abbreviates():
    text = (
        "1. Eastmere is a growing city, and Transport for Eastmere (TfE) runs its trams. "
        "TfE shall report to the Department each year.\n"
    )
    assert _picked(text, "Eastmere", "Transport for Eastmere") == ["Transport for Eastmere"]


def test_trading_name_is_the_same_party():
    text = (
        "Further to your request to the Alder and Birch Agency (trading as Alder Homes), "
        "Alder Homes agrees as follows. You must keep records.\n"
    )
    assert _picked(text, "Alder Homes", "Alder and Birch Agency") == ["Alder Homes"]


_MORE = "1. The boards shall meet each year to look at the pay of their staff. " * 30


def test_one_board_name_inside_another():
    boards = ["South Eastmere Water Board", "Eastmere Water Board", "Marlow Water Board"]
    text = prepare("PAY AGREEMENT\n\nParties\n\n" + "\n\n".join(boards) + "\n\n" + _MORE)
    drafts = [picker.Draft(n, text.index(f"\n{n}") + 1, 0, source="introduction") for n in boards]
    for d in drafts:
        d.end = d.start + len(d.name or "")
    every = {c.key for c in find_candidates(text, drafts) if c.draft}
    assert len(every) == 3
    found = [c for c in find_candidates(text, drafts) if c.draft]
    assert len(choose(found, [0.9] * 3, 0.3, 0.05)) == 3


def test_filed_exhibit_and_long_list_keep_the_rules_list():
    never = Weights((9.0,), 0.5, 0.5)
    filed = prepare("EXHIBIT 10.12\n\nLEASE between Alder Oil and Birch Energy.\n\n" + _MORE)
    assert pick(filed, [], never) == []
    names = [
        f"{n} Water Board"
        for n in ["Alder", "Birch", "Cedar", "Elm", "Hazel", "Larch", "Maple", "Rowan"]
    ]
    text = prepare("PAY AGREEMENT between " + ", ".join(names) + ".\n\n" + _MORE)
    drafts = [picker.Draft(n, text.index(n), text.index(n) + len(n)) for n in names]
    assert pick(text, drafts, never) is drafts
    assert pick(text, drafts[:3], never) is not drafts


def test_letter_to_you():
    text = (
        "Dear colleague\n\nWe refer to your request for the Alder Homes Agency to fund homes.\n\n"
        "1. You must keep records. You must not sell the homes. You shall answer our letters.\n\n"
        + _MORE.replace("The boards", "You")
        + "\n\nYours sincerely\n\nAlder Homes Agency\n"
    )
    you = [p for p in extract_parties(text).parties if p.name is None]
    assert {a.text.lower() for p in you for a in p.aliases} == {"you"}
