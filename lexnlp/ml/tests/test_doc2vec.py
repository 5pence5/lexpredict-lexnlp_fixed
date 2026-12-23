"""Doc2Vec inference without gensim, compared with vectors that gensim inferred."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import io
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest

from lexnlp.ml.doc2vec import MAX_DOCUMENT_WORDS, Doc2VecInference, SavedObject, load_pickle
from lexnlp.ml.model_io import load_model

# Written by make_doc2vec_models.py in the same directory, which explains the cases.
DATA = Path(__file__).parents[3] / "test_data" / "lexnlp" / "ml" / "doc2vec"
CASES = pickle.loads((DATA / "doc2vec_models.pickle").read_bytes())


def _model(name: str = "published") -> Doc2VecInference:
    return load_pickle(io.BytesIO(CASES[name]["model"]))


@pytest.mark.parametrize("name", CASES)
def test_same_vector_as_gensim(name: str) -> None:
    case = CASES[name]
    random = numpy.random.RandomState()
    random.set_state(case["random"])
    vector = _model(name).infer_vector(case["words"], start=case["start"], random=random)
    assert vector.dtype == numpy.float32
    numpy.testing.assert_allclose(vector, case["vector"], rtol=0, atol=1e-3 * abs(case["vector"]).max())


def test_same_document_gets_the_same_vector() -> None:
    model, words = _model(), CASES["published"]["words"]
    first = model.infer_vector(words)
    numpy.testing.assert_array_equal(model.infer_vector(words), first)
    numpy.testing.assert_array_equal(_model().infer_vector(words), first)
    # It is one of the vectors gensim could have given.
    expected = CASES["published"]["vector"]
    similarity = first @ expected / numpy.linalg.norm(first) / numpy.linalg.norm(expected)
    assert similarity > 0.8


@pytest.mark.parametrize("words", [[], ["unknown"], ["w1"]])
def test_documents_with_hardly_any_known_words(words: list[str]) -> None:
    assert numpy.isfinite(_model().infer_vector(words)).all()


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("alpha", [0.025, 2.0])
def test_words_computed_together_give_the_same_vector_as_one_by_one(
    monkeypatch: pytest.MonkeyPatch, name: str, alpha: float
) -> None:
    # The high learning rate moves the outputs in and out of the range of the sigmoid table.
    model, words = _model(name), CASES[name]["words"]
    together = model.infer_vector(words, alpha=alpha, epochs=5)
    monkeypatch.setattr("lexnlp.ml.doc2vec._WORDS_AT_ONCE", 1)
    one_by_one = model.infer_vector(words, alpha=alpha, epochs=5)
    numpy.testing.assert_allclose(together, one_by_one, rtol=0, atol=1e-3 * abs(one_by_one).max())


def test_words_beyond_the_limit_are_ignored() -> None:
    model = _model("sum")
    words = ["w1", "w2", "w3", "w4"] * (MAX_DOCUMENT_WORDS // 4)
    start = numpy.zeros(12)
    whole = model.infer_vector([*words, *["w5"] * 50], epochs=1, start=start)
    numpy.testing.assert_array_equal(model.infer_vector(words, epochs=1, start=start), whole)


def test_learning_rates_and_epochs_can_be_given() -> None:
    model, words = _model(), CASES["published"]["words"]
    default = model.infer_vector(words)
    numpy.testing.assert_array_equal(
        model.infer_vector(words, alpha=model.alpha, min_alpha=model.min_alpha, epochs=model.epochs), default
    )
    assert not numpy.array_equal(model.infer_vector(words, epochs=1), default)


def test_unsupported_input() -> None:
    model = _model()
    with pytest.raises(TypeError):
        model.infer_vector("one string")
    model.dm_concat = 1
    with pytest.raises(NotImplementedError):
        model.infer_vector(["w1"])


def test_from_gensim_shares_the_weights() -> None:
    model = _model()
    trained = SimpleNamespace(**vars(model))
    inference = Doc2VecInference.from_gensim(trained)
    assert inference.syn1neg is trained.syn1neg
    words = CASES["published"]["words"]
    numpy.testing.assert_array_equal(inference.infer_vector(words), model.infer_vector(words))


def test_load_reads_arrays_saved_in_separate_files(tmp_path: Path) -> None:
    # gensim's own ``save`` does this with arrays over ten million bytes.
    model, words = _model(), CASES["published"]["words"]
    expected = model.infer_vector(words)
    path = tmp_path / "model"
    numpy.save(f"{path}.syn1neg.npy", model.__dict__.pop("syn1neg"))
    numpy.save(f"{path}.wv.vectors.npy", model.wv.__dict__.pop("vectors"))
    vars(model).update({"__numpys": ["syn1neg"], "__recursive_saveloads": ["wv"]})
    vars(model.wv).update({"__numpys": ["vectors"], "__recursive_saveloads": []})
    path.write_bytes(pickle.dumps(model))
    numpy.testing.assert_array_equal(Doc2VecInference.load(path).infer_vector(words), expected)


def test_load_refuses_other_pickles(tmp_path: Path) -> None:
    path = tmp_path / "model"
    path.write_bytes(pickle.dumps({"not": "a model"}))
    with pytest.raises(ValueError, match="does not hold"):
        Doc2VecInference.load(path)


def test_cloudpickle_models_are_loaded_without_gensim(tmp_path: Path) -> None:
    path = tmp_path / "model.cloudpickle"
    path.write_bytes(CASES["published"]["model"])
    model = load_model(path)
    assert isinstance(model, Doc2VecInference)
    assert type(model.wv) is SavedObject


def test_everything_but_gensim_is_loaded_as_usual() -> None:
    assert load_pickle(io.BytesIO(pickle.dumps(Path("a")))) == Path("a")
