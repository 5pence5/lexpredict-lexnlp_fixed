"""Tests for calibration, text windows and the compact model format."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from lexnlp.ml.calibration import expected_calibration_error, fit_scale_and_none_score, scale_scores
from lexnlp.ml.document_windows import HeadText, text_windows
from lexnlp.ml.linear_text_model import TextBlock, build_features, load_linear_text_model, save_linear_text_model

TEXTS = [
    f"{word} agreement about {word} number {number}" for word in ("lease", "loan", "naïve option") for number in "1234"
]
LABELS = [label for label in ("LEASE", "LOAN", "OPTION") for _ in range(4)]


def fit(classifier, labels=LABELS) -> Pipeline:
    blocks = (TextBlock("title", 12), TextBlock("body", 200, max_features=50))
    return Pipeline([("features", build_features(blocks)), ("classifier", classifier)]).fit(TEXTS, labels)


def save(pipeline: Pipeline, path, scale: float = 1.0):
    classifier = pipeline.named_steps["classifier"]
    return save_linear_text_model(
        path,
        features=pipeline.named_steps["features"],
        classes=classifier.classes_,
        coefficients=classifier.coef_ * scale,
        intercepts=classifier.intercept_ * scale,
    )


class TestStoredModel:
    def test_round_trip_keeps_probabilities(self, tmp_path) -> None:
        pipeline = fit(LogisticRegression())
        path = save(pipeline, tmp_path / "nested" / "model")
        assert path.name == "model.npz"
        loaded = load_linear_text_model(path)
        assert loaded.predict_proba(TEXTS) == pytest.approx(pipeline.predict_proba(TEXTS), abs=1e-3)
        assert list(loaded.classes_) == ["LEASE", "LOAN", "OPTION"]

    def test_two_classes_keep_their_type(self, tmp_path) -> None:
        pipeline = fit(LogisticRegression(), labels=[label == "LEASE" for label in LABELS])
        loaded = load_linear_text_model(save(pipeline, tmp_path / "model.npz"))
        assert loaded.classes_.tolist() == [False, True]
        assert loaded.predict_proba(TEXTS) == pytest.approx(pipeline.predict_proba(TEXTS), abs=1e-3)

    def test_a_support_vector_model_gains_probabilities(self, tmp_path) -> None:
        pipeline = fit(LinearSVC())
        loaded = load_linear_text_model(save(pipeline, tmp_path / "model.npz", scale=2.0))
        assert list(loaded.predict(TEXTS)) == list(pipeline.predict(TEXTS))
        assert loaded.predict_proba(TEXTS).sum(axis=1) == pytest.approx(1.0)

    def test_unknown_version_is_refused(self, tmp_path) -> None:
        path = tmp_path / "model.npz"
        np.savez(path, settings=np.frombuffer(json.dumps({"version": 99}).encode(), dtype=np.uint8))
        with pytest.raises(ValueError, match="unsupported model format 99"):
            load_linear_text_model(path)


class TestCalibration:
    def test_scale_fixes_confidence_and_none_wins_where_it_should(self) -> None:
        rng = np.random.default_rng(0)
        labels = rng.integers(-1, 3, 800)
        scores = rng.normal(-0.1, 0.05, (800, 3))
        known = np.flatnonzero(labels >= 0)
        scores[known, labels[known]] += 0.15
        scale, none_score = fit_scale_and_none_score(scores, labels, np.ones(800))
        assert scale > 5

        def with_none(factor: float, constant: float) -> np.ndarray:
            odds = np.exp(np.column_stack([scores * factor, np.full(800, constant)]))
            return odds / odds.sum(axis=1, keepdims=True)

        fitted = with_none(scale, none_score)
        right = fitted.argmax(axis=1) == np.where(labels < 0, 3, labels)
        assert right[labels < 0].mean() > 0.75
        assert right[known].mean() > 0.75
        assert expected_calibration_error(fitted.max(axis=1), right) < 0.06
        assert (fitted[:, :3].argmax(axis=1) == scores.argmax(axis=1)).all()

    def test_heavier_unknown_documents_make_none_likelier(self) -> None:
        scores, labels = np.array([[1.0, 0.0], [0.0, 1.0], [0.4, 0.3], [0.5, 0.6]]), [0, 1, -1, 0]
        light = fit_scale_and_none_score(scores, labels, [1, 1, 0.5, 1])
        heavy = fit_scale_and_none_score(scores, labels, [1, 1, 3.0, 1])

        def none_share(scale: float, none_score: float) -> float:
            odds = np.exp(scores[2] * scale)
            return float(np.exp(none_score) / (odds.sum() + np.exp(none_score)))

        assert none_share(*heavy) > none_share(*light)

    @pytest.mark.parametrize(
        ("scores", "labels", "weights"),
        [([], [], []), ([[1.0, 2.0]], [0, 1], [1, 1]), ([[1.0, 2.0]], [0], [1, 1]), ([1.0], [0], [1])],
    )
    def test_bad_input_is_refused(self, scores, labels, weights) -> None:
        with pytest.raises(ValueError, match="one row, one label and one weight"):
            fit_scale_and_none_score(np.asarray(scores), labels, weights)

    def test_scale_scores_leaves_the_original_alone(self) -> None:
        pipeline = fit(LogisticRegression())
        before = pipeline.predict_proba(TEXTS)
        surer = scale_scores(pipeline, 5.0)
        assert surer.predict_proba(TEXTS).max(axis=1).mean() > before.max(axis=1).mean()
        assert list(surer.predict(TEXTS)) == list(pipeline.predict(TEXTS))
        assert (pipeline.predict_proba(TEXTS) == before).all()

    def test_scale_scores_checks_its_input(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            scale_scores(fit(LogisticRegression()), 0)
        with pytest.raises(TypeError, match="multi-class LogisticRegression"):
            scale_scores(fit(LinearSVC()), 2.0)

    def test_no_documents_means_no_error(self) -> None:
        assert expected_calibration_error(np.array([]), np.array([])) == 0.0


class TestWindows:
    def test_windows_cover_the_text(self) -> None:
        text = "".join(chr(97 + i % 26) for i in range(95))
        windows = text_windows(text, size=40, step=30)
        assert windows == [text[0:40], text[30:70], text[55:95]]
        assert text_windows("short", size=40, step=30) == ["short"]

    @pytest.mark.parametrize(("size", "step"), [(0, 1), (10, 0), (10, 11)])
    def test_bad_sizes_are_refused(self, size: int, step: int) -> None:
        with pytest.raises(ValueError, match="step must be"):
            text_windows("text", size=size, step=step)

    def test_head_text(self) -> None:
        step = HeadText(3)
        assert step.__sklearn_is_fitted__()
        assert step.fit(["abcdef"]).transform(["abcdef", "a"]) == ["abc", "a"]

    def test_padding_does_not_use_up_the_title(self) -> None:
        padded = "\n" * 60 + "=====\n\nLEASE -- AGREEMENT\n____\nmore"
        assert HeadText(15, words_only=True).transform([padded, "one"]) == ["LEASE AGREEMENT", "one"]
        assert HeadText(5, words_only=True).transform(["\n" * 60 + "LEASE"]) == [""]
