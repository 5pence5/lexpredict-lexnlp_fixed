# SPDX-License-Identifier: MIT
"""The rules together with a model. The model here is a stand-in that says what it is told."""

import re

import pytest

from lexnext import Engine, Registry
from lexnext import extract as extract_all
from lexnext.extractors.obligations.neural import (
    WINDOW,
    Guess,
    Settings,
    _whole,
    as_norm,
    extract,
    windows,
)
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


@pytest.mark.parametrize(
    ("whole", "short", "kind"),
    [
        ("is never permitted to", "permitted to", "prohibition"),
        ("has the right not to", "has the right", "right"),
        ("is not required to", "required to", "exemption"),
        ("shall not", "shall", "prohibition"),
        ("can\u2019t", "can", "prohibition"),
    ],
)
def test_a_model_cannot_cut_the_negative_out_of_the_trigger(whole, short, kind):
    text = f"The Buyer {whole} sell the Goods."
    rule = found(text, ("sell", 0.9, {"trigger": short}))["sell"]
    assert rule.kind == kind
    assert rule.trigger.text == whole


def test_a_negative_later_in_an_action_or_condition_still_applies():
    text = "The Buyer must ensure that the Seller does not disclose the Data."
    rule = found(text, ("ensure", 0.9, {"action": "ensure that the Seller"}))["ensure"]
    assert rule.action.text == "ensure that the Seller does not disclose the Data"
    text = "The Buyer shall pay if the Seller has not objected."
    rule = found(text, ("pay", 0.9, {}))["pay"]
    assert [s.text for s in rule.conditions] == ["if the Seller has not objected"]


@pytest.mark.parametrize("partial", [False, True])
def test_keep_a_time_limit_when_the_model_sees_only_its_date_or_misses_it(partial):
    text = "The Tenant shall pay the fee no later than 7 May."
    times = [(text.index("7 May"), len(text) - 1)] if partial else []

    class Reader:
        def guess(self, text):
            at = text.index("pay")
            return [Guess(0.8, "obligation", (at, at + 3), timing=times)]

    (rule,) = extract(text, Reader()).norms
    assert [s.text for s in rule.timing] == ["no later than 7 May"]
    assert rule.span.text == text[:-1]


def test_two_predictions_for_a_verb_give_one_duty_at_the_stronger_score():
    model = Told(("rests", 0.9, {}), ("rests", 0.75, {}))
    (rule,) = extract("Upkeep rests with the Tenant.", model).norms
    assert rule.confidence == 0.9


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.01])
def test_invalid_probabilities_do_not_count_as_confident_predictions(score):
    with pytest.raises(ValueError, match="score"):
        extract(TEXT, Told(("rests", score, {})))
    with pytest.raises(ValueError, match="cutoffs"):
        Settings(keep=score)


@pytest.mark.parametrize("place", [(-1, 2), (2, 2), (4, 3), (1, len(TEXT) + 1)])
def test_a_model_must_quote_actual_positions(place):
    with pytest.raises(ValueError, match="span"):
        as_norm(TEXT, Guess(0.8, "right", (0, 3), timing=[place]))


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
    assert cut["rests"].rule == "model"
    assert cut["rests"].action.text == "rests with the Tenant of the Farm"
    assert whole["rests"].action.text == "rests"


@pytest.mark.parametrize("join", [" and", ", and", " but"])
def test_an_unpaired_guess_keeps_the_next_actors_duty_out_of_its_action(join):
    text = f"Upkeep rests with the Tenant and Agent{join} the Buyer shall pay the fee."
    duty = found(text, ("rests", 0.9, {"action": "rests with the"}))["rests"]
    assert duty.rule == "model"
    assert duty.action.text == "rests with the Tenant and Agent"
    assert duty.span.end == duty.action.end


@pytest.mark.parametrize(
    ("action", "cut"),
    [
        ("dispatch the order", "dispatch the"),
        ("notify the Buyer\u2019s agent", "notify the Buyer\u2019s"),
        ("send a copy to the Board", "send a copy to"),
        ("pay the fee of $1,250.75", "pay the fee of"),
        ("send a copy of Section 3.2", "send a copy of"),
    ],
)
def test_paired_action_can_take_a_missing_object_from_the_rule(action, cut):
    text = f"The Seller shall {action} in a timely manner."
    verb = action.split()[0]
    duty = found(text, (verb, 0.9, {"action": cut}))[verb]
    assert duty.rule != "model"
    assert duty.action.text == text[duty.action.start : duty.action.end] == action
    assert [t.text for t in duty.timing] == ["in a timely manner"]
    assert duty.span.text == text[:-1]


@pytest.mark.parametrize(
    ("action", "guess"),
    [
        ("issue a notice under Section 3.2", "issue a notice"),
        ("dispatch the order, which shall include three copies", "dispatch the"),
        ("pay the costs of repair: (a) fees for services and (b) tax", "pay the"),
    ],
)
def test_a_longer_rule_cannot_overrule_a_complete_phrase_or_extend_into_a_clause(action, guess):
    text = f"The Seller shall {action}."
    verb = guess.split()[0]
    duty = found(text, (verb, 0.9, {"action": guess}))[verb]
    assert duty.rule != "model"
    assert duty.action.text == guess


def test_the_next_duty_does_not_complete_a_paired_guess():
    text = "The Seller shall dispatch the order and the Buyer shall pay the fee."
    duty = found(text, ("dispatch", 0.9, {"action": "dispatch the"}))["dispatch"]
    assert duty.action.text == "dispatch the order"
    assert duty.span.text == "The Seller shall dispatch the order"


def test_a_model_timing_phrase_cannot_be_added_to_a_dangling_action():
    text = "The Seller shall dispatch the goods at sundown."

    class Reader:
        def guess(self, text):
            at = text.index("dispatch")
            cut = (at, at + len("dispatch the"))
            time = (text.index("at sundown"), len(text) - 1)
            return [Guess(0.9, "obligation", (at, at + 8), action=cut, timing=[time])]

    (rule,) = extract(text, Reader()).norms
    assert rule.action.text == "dispatch the goods"
    assert [t.text for t in rule.timing] == ["at sundown"]


def test_standalone_guesses_still_quote_the_model_fragment():
    text = "The Seller shall dispatch the order promptly."
    told = Told(("dispatch", 0.9, {"action": "dispatch the"}))
    registry = Registry()
    registry.add_value("obligation.norm", NormValue)
    registry.add(GuessExtractor(told))
    (guess,) = extract_all(text, locale="en", engine=Engine(registry)).extractions
    (action,) = guess.parts_of("action")
    assert text[action.start : action.end] == "dispatch the"
    assert not list(guess.parts_of("timing"))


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
