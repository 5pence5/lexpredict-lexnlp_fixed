"""A small model which tells defined terms from other quoted and bracketed text.

It replaces the bundled pair of token-level random forests. Those guessed the first and last word of a
term, so their answers were often a word too long or too short, and they failed on longer texts. Here
the candidates come from the punctuation and a linear model only accepts or rejects them.

The model is a JSON file of feature weights, so it can be read, reviewed and loaded with any version of
scikit-learn. Only training needs scikit-learn.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import json
import math
import os
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from lexnlp.extract.en.definition_structure import KIND_INLINE, DefinitionSpan
from lexnlp.extract.ml.en.definitions.definition_candidates import DefinitionCandidate, find_candidates, get_features
from lexnlp.extract.ml.environment import ENV_EN_DATA_DIRECTORY

BUNDLED_MODEL_PATH = os.path.join(ENV_EN_DATA_DIRECTORY, "definition_candidate_model.json")
MODEL_FORMAT = "lexnlp-definition-candidates-1"
# weights closer to zero than this do not change an answer
MIN_WEIGHT = 0.02


class DefinitionCandidateDetector:
    """
    Finds defined terms with a trained classifier.

    ``threshold`` is the lowest probability which is accepted. Raise it for fewer false terms and lower
    it for fewer missed ones.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.weights: dict[str, float] = {}
        self.intercept = 0.0
        self.initialized = False

    def load_compressed(self, file_path: str | Path = BUNDLED_MODEL_PATH) -> None:
        """Load a model written by :meth:`save`, by default the bundled one."""
        try:
            content = json.loads(Path(file_path).read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            content = None
        if not isinstance(content, dict) or content.get("format") != MODEL_FORMAT:
            raise ValueError(
                f"{file_path} is not a definition candidate model. "
                "Archives of the older layered models are read by LayeredDefinitionDetector."
            )
        self.weights = content["weights"]
        self.intercept = content["intercept"]
        self.initialized = True

    def save(self, file_path: str | Path) -> Path:
        """Write the model as JSON."""
        self._check_initialized()
        path = Path(file_path)
        content = {"format": MODEL_FORMAT, "intercept": self.intercept, "weights": self.weights}
        path.write_text(json.dumps(content, ensure_ascii=False, indent=0, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def score(self, text: str) -> list[tuple[DefinitionCandidate, float]]:
        """Give every candidate in ``text`` the probability that it is a defined term."""
        self._check_initialized()
        return [
            (candidate, self._get_probability(get_features(text, candidate))) for candidate in find_candidates(text)
        ]

    def find_definition_spans(self, text: str) -> list[DefinitionSpan]:
        """
        Find the defined terms in ``text``, in text order.

        A term the rules know too comes with its meaning, aliases and scope. Any other comes alone.
        """
        spans: list[DefinitionSpan] = []
        for candidate, probability in self.score(text):
            if probability < self.threshold:
                continue
            start, end = candidate.span
            if spans and start < spans[-1].term_span[1]:
                continue
            spans.append(candidate.structure or DefinitionSpan(text[start:end], (start, end), KIND_INLINE))
        return spans

    def train(
        self,
        rows: Sequence[tuple[dict[str, float | str], bool]],
        weights: Iterable[float] | None = None,
        min_count: int = 3,
        regularization: float = 1.0,
    ) -> None:
        """
        Train on the features of candidates and whether each is a defined term.

        :param rows: pairs of features (see :func:`get_features`) and the right answer
        :param weights: how much each row counts, 1 by default
        :param min_count: ignore features which occur in fewer rows, to keep the model small
        :param regularization: ``C`` of the logistic regression
        """
        # pylint: disable=import-outside-toplevel
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression

        named = [_name_features(features) for features, _ in rows]
        counts = Counter(name for features in named for name in features)
        vectorizer = DictVectorizer()
        matrix = vectorizer.fit_transform([{n: v for n, v in row.items() if counts[n] >= min_count} for row in named])
        model = LogisticRegression(C=regularization, max_iter=3000)
        model.fit(matrix, [int(answer) for _, answer in rows], None if weights is None else list(weights))
        self.weights = {
            str(name): round(float(weight), 3)
            for name, weight in zip(vectorizer.get_feature_names_out(), model.coef_[0], strict=True)
            if abs(weight) >= MIN_WEIGHT
        }
        self.intercept = round(float(model.intercept_[0]), 3)
        self.initialized = True

    def _get_probability(self, features: dict[str, float | str]) -> float:
        total = self.intercept
        for name, value in _name_features(features).items():
            total += self.weights.get(name, 0.0) * value
        return 1 / (1 + math.exp(-max(-500.0, min(500.0, total))))

    def _check_initialized(self) -> None:
        if not self.initialized:
            raise RuntimeError("Load or train the definition model first (load_compressed or train)")


def _name_features(features: dict[str, float | str]) -> dict[str, float]:
    """Give each word a feature of its own: ``{"after_1": "means"}`` becomes ``{"after_1=means": 1.0}``."""
    return {f"{n}={v}" if isinstance(v, str) else n: 1.0 if isinstance(v, str) else v for n, v in features.items()}
