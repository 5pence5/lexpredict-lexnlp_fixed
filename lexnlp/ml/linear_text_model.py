"""Compact storage for bag-of-words linear classifiers that ship with LexNLP.

A model is one ``.npz`` file of plain arrays: words, weights and settings. It
cannot run code when loaded, does not depend on the scikit-learn version that
trained it, and is many times smaller than the pipeline it came from. Loading
gives back an ordinary scikit-learn pipeline.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from lexnlp.ml.document_windows import HeadText

SUFFIX = ".npz"
FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class TextBlock:
    """One set of word features, read from the start of the document.

    Args:
        name: Name of the block in the pipeline.
        characters: How much of the document this block reads.
        max_features: Number of words and word pairs to keep.
        min_df: Ignore words found in fewer documents than this.
    """

    name: str
    characters: int
    max_features: int | None = None
    min_df: int = 2

    def build(self) -> Pipeline:
        """Return the untrained feature step."""
        words = TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode",
            sublinear_tf=True,
            max_features=self.max_features,
            min_df=self.min_df,
        )
        return Pipeline([("head", HeadText(self.characters, words_only=True)), ("words", words)])


def build_features(blocks: Sequence[TextBlock]) -> FeatureUnion:
    """Return an untrained feature step that joins several blocks."""
    return FeatureUnion([(block.name, block.build()) for block in blocks])


def save_linear_text_model(
    path: str | Path,
    *,
    features: FeatureUnion,
    classes: Sequence[object],
    coefficients: np.ndarray,
    intercepts: np.ndarray,
) -> Path:
    """Write a fitted model.

    Args:
        path: Destination. The suffix becomes ``.npz``.
        features: A fitted result of :func:`build_features`.
        classes: Class of each coefficient row. For two classes there is one
            row, for the second class.
        coefficients: Weights, already multiplied by the calibration scale.
        intercepts: One per row, likewise scaled.
    """
    path = Path(path).with_suffix(SUFFIX)
    blocks, arrays = [], {}
    for name, step in features.transformer_list:
        words = step.named_steps["words"]
        blocks.append({"name": name, "characters": step.named_steps["head"].characters})
        arrays[f"words_{name}"] = _pack_words(words.get_feature_names_out())
        arrays[f"idf_{name}"] = np.asarray(words.idf_, dtype=np.float32)
    settings = {"version": FORMAT_VERSION, "blocks": blocks, "classes": [_plain(value) for value in classes]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        settings=np.frombuffer(json.dumps(settings).encode(), dtype=np.uint8),
        # Half precision keeps about three digits, far finer than the weights'
        # own uncertainty.
        coefficients=np.asarray(coefficients, dtype=np.float16),
        intercepts=np.asarray(intercepts, dtype=np.float32),
        **arrays,
    )
    return path


def load_linear_text_model(path: str | Path) -> Pipeline:
    """Read a model written by :func:`save_linear_text_model`."""
    with np.load(Path(path), allow_pickle=False) as stored:
        settings = json.loads(stored["settings"].tobytes())
        if settings.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported model format {settings.get('version')!r}")
        blocks = []
        for block in settings["blocks"]:
            step = TextBlock(block["name"], block["characters"]).build()
            words = step.named_steps["words"]
            words.vocabulary = {word: i for i, word in enumerate(_unpack_words(stored[f"words_{block['name']}"]))}
            words.idf_ = stored[f"idf_{block['name']}"].astype(np.float64)
            blocks.append((block["name"], step))
        classifier = LogisticRegression()
        classifier.classes_ = np.asarray(settings["classes"])
        classifier.coef_ = stored["coefficients"].astype(np.float64)
        classifier.intercept_ = stored["intercepts"].astype(np.float64)
    classifier.n_features_in_ = classifier.coef_.shape[1]
    return Pipeline([("features", FeatureUnion(blocks)), ("classifier", classifier)])


def _plain(value: object) -> object:
    """Convert numpy scalars to types that JSON can hold."""
    return value.item() if isinstance(value, np.generic) else value


def _pack_words(words: Sequence[str]) -> np.ndarray:
    # The tokeniser never yields a newline, so it is safe as the separator.
    return np.frombuffer("\n".join(words).encode(), dtype=np.uint8)


def _unpack_words(packed: np.ndarray) -> list[str]:
    return packed.tobytes().decode().split("\n")
