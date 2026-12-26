# SPDX-License-Identifier: MIT
"""The rules together with a model. The model here is a stand-in that says what it is told."""

import re

import pytest

from lexnext import Engine, Registry
from lexnext import extract as extract_all
from lexnext.extractors.obligations.neural import WINDOW, Guess, _whole, extract, windows
from lexnext.extractors.obligations.plugin import GuessExtractor, NormValue, ObligationExtractor
from lexnext.models import ModelUnavailableError

TEXT = (
    "The Supplier shall deliver the Goods. "
    "Unloading rests with The Buyer, and the carrier is paid weekly."
)


class Told:
    """Guesses a norm for each given verb that is in the text."""

    def __init__(self, *told):
        self.told = told

    def guess(self, text):
        out = []
        for verb, score, parts in self.told:
            for m in re.finditer(re.escape(verb), text):
                places = {k: (text.index(v), text.index(v) + len(v)) for k, v in parts.items()}
                out.append(Guess(score, "obligation", m.span(), **places))
        return out


def found(text, *told):
    return {n.verb.text: n for n in extract(text, Told(*told)).norms}


def test_a_confident_guess_is_added():
    norms = found(TEXT, ("deliver", 0.9, {}), ("rests", 0.9, {"actor": "The Buyer"}))
    assert norms["rests"].bearer.text == "The Buyer"
    assert norms["rests"].rule == "model"
    assert norms["deliver"].rule != "model"


def test_an_unsure_guess_is_not_added():
    assert "rests" not in found(TEXT, ("deliver", 0.9, {}), ("rests", 0.4, {}))


def test_what_the_rules_found_stays_if_the_model_half_agrees():
    assert "deliver" in found(TEXT, ("deliver", 0.45, {}))
    assert "deliver" not in found(TEXT, ("deliver", 0.2, {}))
    assert "deliver" not in found(TEXT)


def test_a_list_item_stays_on_a_weak_guess():
    text = "The Tenant covenants with the Landlord:\n4.1 To pay the rent.\n4.2 Not to keep pets."
    norms = found(text, ("pay", 0.1, {}), ("keep", 0.1, {}))
    assert [(n.kind, n.bearer.text) for n in norms.values()] == [
        ("obligation", "The Tenant"),
        ("prohibition", "The Tenant"),
    ]


def test_the_model_says_where_the_words_are_and_the_rules_who_acts():
    text = "The Tenant shall sweep the yard daily."
    norm = found(text, ("sweep", 0.9, {"action": "sweep the yard"}))["sweep"]
    assert (norm.action.text, norm.bearer.text) == ("sweep the yard", "The Tenant")


def test_an_actor_carries_over_within_a_sentence_only():
    text = "The Tenant shall sweep the yard and duly pays the rent. Rent rises yearly."
    norms = found(text, ("sweep", 0.9, {}), ("pays", 0.9, {}), ("rises", 0.9, {}))
    assert norms["pays"].bearer.text == "The Tenant"
    assert norms["rises"].bearer is None


def test_a_draft_that_is_reviewed_has_no_actor():
    text = "The Supplier shall send a draft, which shall be reviewed within five days."
    norms = found(text, ("send", 0.9, {}), ("reviewed", 0.9, {"trigger": "shall"}))
    assert norms["reviewed"].bearer is None


def test_an_action_cut_off_after_a_small_word_is_finished():
    text = "Upkeep duly rests with the Tenant of the Farm."
    cut = found(text, ("rests", 0.9, {"action": "rests with the"}))
    whole = found(text, ("rests", 0.9, {"action": "rests"}))
    assert cut["rests"].action.text == "rests with the Tenant of the Farm"
    assert whole["rests"].action.text == "rests"


def test_pieces_of_a_condition_are_joined_and_stray_words_dropped():
    text = "The Tenant shall pay if the roof of the barn leaks badly."
    guess = found(text, ("pay", 0.9, {}))["pay"]
    assert not guess.conditions
    start = text.index("if the")
    pieces = [(start, start + 11), (text.index("of the"), len(text) - 1)]
    assert [text[a:b] for a, b in _whole(text, pieces)] == ["if the roof of the barn leaks badly"]
    assert _whole(text, [(start + 3, start + 6)]) == []


def test_what_shall_have_happened_is_a_condition():
    text = "(a) the Buyer shall have received the certificate."
    assert not found(text, ("received", 0.9, {}))


def test_windows_cover_all_words_in_order():
    text = "The Buyer shall pay the price. " * 300 + "word " * 2000
    spans = list(windows(text))
    assert " ".join(text[a:b] for a, b in spans).split() == text.split()
    assert all(b - a <= 2 * WINDOW for a, b in spans)
    assert not list(windows(" \n "))


def test_a_long_sentence_splits_on_exact_word_boundaries():
    text = "The Buyer shall pay.\n\n" + ("Unit " * 30_000).rstrip()
    cuts = list(windows(text))
    assert len(cuts) > 90
    assert [text[a:b] for a, b in cuts[:2]] == ["The Buyer shall pay.", "Unit " * (WINDOW // 5)]
    assert "".join(text[a:b] for a, b in cuts[1:]) == text[text.index("Unit") :]


@pytest.mark.parametrize("cut", range(0, len(TEXT), 7))
def test_cut_text_is_safe(cut):
    for text in (TEXT[:cut], TEXT[cut:]):
        for n in extract(text, Told(("deliver", 0.9, {}), ("pay", 0.9, {}))).norms:
            assert text[n.span.start : n.span.end] == n.span.text


def test_the_plug_in_names_which_reader_ran():
    assert ObligationExtractor().spec.id == "obligations.rules"
    assert ObligationExtractor(Told()).spec.id == "obligations.model"


def test_a_missing_model_fails_at_once(tmp_path):
    # The version ends in the model's fingerprint, so its description is read first.
    with pytest.raises(ModelUnavailableError):
        ObligationExtractor(tmp_path)


def test_guesses_come_out_unmixed():
    told = Told(("rests", 0.07, {"actor": "The Buyer"}))
    registry = Registry()
    registry.add_value("obligation.norm", NormValue)
    registry.add(GuessExtractor(told))
    result = extract_all(TEXT, locale="en", engine=Engine(registry))
    [guess] = result.extractions
    assert guess.raw_score == 0.07
    assert guess.value.actor == "The Buyer"
