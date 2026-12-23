"""Coverage tests for ml vectorizers."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
from numpy import ndarray

from lexnlp.ml.doc2vec import Doc2VecInference
from lexnlp.ml.vectorizers import Vectorizer, VectorizerDoc2Vec, VectorizerKeywordSearch


class _PassThrough(Vectorizer):
    def vectorize(self, tokens) -> ndarray:
        return super().vectorize(tokens)


def test_base_vectorize_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        _PassThrough().vectorize(["a"])


def test_keyword_search_init_stores_keywords_tuple() -> None:
    keywords = [("d", 1.0, 0.0), ("f", 2.0, -1.0)]
    vec = VectorizerKeywordSearch(keywords)
    assert vec.keywords == (("d", 1.0, 0.0), ("f", 2.0, -1.0))


def test_keyword_search_vectorize_marks_hits_and_misses() -> None:
    vec = VectorizerKeywordSearch([("d", 1.0, 0.0), ("f", 1.0, 0.0)])
    result = vec.vectorize(["a", "b", "c", "e", "f"])
    assert isinstance(result, ndarray)
    assert result.tolist() == [0.0, 1.0]


class _Model:
    def infer_vector(self, doc_words) -> list[int]:
        return [len(doc_words)]


def test_doc2vec_keeps_a_model_it_is_given() -> None:
    model = _Model()
    vectorizer = VectorizerDoc2Vec(model)
    assert vectorizer.doc2vec is model
    assert vectorizer.vectorize(["a", "b"]) == [2]


def test_doc2vec_loads_a_model_from_its_path() -> None:
    with mock.patch.object(Doc2VecInference, "load", return_value=_Model()) as load:
        vectorizer = VectorizerDoc2Vec(Path("some-model.bin"))
    load.assert_called_once_with(Path("some-model.bin"))
    assert vectorizer.vectorize(["a"]) == [1]


@pytest.mark.parametrize("value", ["not-a-model", 12345])
def test_doc2vec_refuses_anything_else(value) -> None:
    with pytest.raises(ValueError):
        VectorizerDoc2Vec(value)
