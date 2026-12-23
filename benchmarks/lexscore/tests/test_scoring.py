import pytest
from lexscore.scoring import (
    WHITESPACE,
    Answer,
    Document,
    Prediction,
    by_group,
    confidence_gap,
    difference,
    interval,
    judged,
    score_document,
    total,
)

TEXT = 'Made on 1 May 2020 between "Acme, Inc." and Beta Ltd. for 30 days.'


def at(piece):
    start = TEXT.index(piece)
    return start, start + len(piece)


def document(*answers, ignore=()):
    return Document("d", "g", "dev", TEXT, list(answers), list(ignore))


def found(piece, value=None):
    return Prediction(*at(piece), value)


def test_outer_punctuation_is_forgiven_but_missing_words_are_not():
    doc = document(Answer((at("Acme, Inc."),)))
    assert score_document(doc, [found('"Acme, Inc."')])["exact"] == 1
    assert score_document(doc, [found("Acme")])["exact"] == 0
    assert score_document(doc, [found("Acme")])["overlap"] == 1


def test_edges_can_be_strict():
    doc = document(Answer((at("Beta Ltd."),)))
    assert score_document(doc, [found("Beta Ltd")], WHITESPACE)["exact"] == 0


def test_one_huge_prediction_finds_only_one_answer():
    doc = document(Answer((at("Acme, Inc."),)), Answer((at("Beta Ltd."),)))
    counts = score_document(doc, [Prediction(0, len(TEXT))])
    assert (counts["gold"], counts["predicted"], counts["overlap"]) == (2, 1, 1)


def test_repeating_a_prediction_gains_nothing_and_costs_nothing():
    doc = document(Answer((at("Acme, Inc."),)))
    once, twice = (score_document(doc, [found("Acme, Inc.")] * n) for n in (1, 2))
    assert once == twice


def test_false_alarms_are_counted_unless_the_area_is_ignored():
    alarm = found("30 days")
    assert score_document(document(), [alarm])["predicted"] == 1
    assert score_document(document(ignore=[at("30 days")]), [alarm])["predicted"] == 0


def test_ignored_area_does_not_hide_a_right_answer():
    doc = document(Answer((at("1 May 2020"),)), ignore=[at("May 2020")])
    assert score_document(doc, [found("1 May 2020")])["exact"] == 1


def test_any_labelled_place_counts_as_one_answer():
    doc = document(Answer((at("Acme, Inc."), at("Beta Ltd."))))
    counts = score_document(doc, [found("Beta Ltd.")])
    assert (counts["gold"], counts["exact"]) == (1, 1)


def test_value_must_come_from_a_prediction_touching_the_answer():
    doc = document(Answer((at("1 May 2020"),), ("2020-05-01",)))
    assert score_document(doc, [found("1 May 2020", "2020-05-01")])["value_ok"] == 1
    assert score_document(doc, [found("1 May 2020", "2020-01-05")])["value_ok"] == 0
    assert score_document(doc, [found("30 days", "2020-05-01")])["value_ok"] == 0


def test_predictions_outside_the_text_are_clipped():
    assert score_document(document(), [Prediction(-5, 0), Prediction(len(TEXT), len(TEXT) + 9)])["predicted"] == 0


def rows(hits):
    base = dict.fromkeys(total([]), 0)
    return [base | {"gold": 1, "predicted": 1, "exact": hit} for hit in hits]


def test_related_documents_move_together():
    grouped = by_group(["b", "a", "b"], rows([1, 0, 1]))
    assert [(g["gold"], g["exact"]) for g in grouped] == [(1, 0), (2, 2)]


def test_range_surrounds_the_score_and_repeats_exactly():
    grouped = rows([1, 0] * 50)
    low, high = interval(grouped, "exact_recall")
    assert 0.35 < low < 0.5 < high < 0.65
    assert (low, high) == interval(grouped, "exact_recall")


def test_same_run_shows_no_difference_and_a_better_one_does():
    bad, good = rows([1, 0] * 50), rows([1] * 100)
    assert difference(bad, bad, "exact_recall") == (0, 0, 0)
    gap, low, high = difference(bad, good, "exact_recall")
    assert gap == 0.5 and 0 < low < gap < high


def test_difference_needs_the_same_documents():
    with pytest.raises(ValueError, match="same documents"):
        difference(rows([1]), rows([1, 1]), "exact_recall")


def test_confidence_is_compared_with_how_often_answers_are_right():
    doc = Document(
        "a", "a", "dev", "aa bb cc dd ee", [Answer(((0, 2),), ("1",)), Answer(((3, 5),), ("2",))], [(12, 14)]
    )
    found = [
        Prediction(0, 2, "1", 0.9),
        Prediction(3, 5, "3", 0.9),  # wrong value
        Prediction(6, 8, None, 0.5),  # false alarm
        Prediction(9, 11),  # says nothing
        Prediction(12, 14, None, 0.5),  # neither right nor wrong
    ]
    items = judged(doc, found)
    assert items == [(0.9, True), (0.9, False), (0.5, False)]
    assert confidence_gap(items) == pytest.approx((0.5 + 0.8) / 3)
    assert confidence_gap([]) is None
