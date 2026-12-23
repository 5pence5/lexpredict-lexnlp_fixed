"""Doc2Vec inference without gensim.

The published ``pipeline/is-contract/0.1`` model holds a Doc2Vec model that gensim trained. Using it
takes a small part of gensim: turning the words of a document into a vector with fixed weights. This
module does that part with numpy, because gensim is compiled for each Python version and has no
build for Python 3.14.

- :class:`Doc2VecInference` holds the weights and infers vectors.
- :func:`load_pickle` reads a pickled model, such as a scikit-learn pipeline, and puts a
  ``Doc2VecInference`` where a gensim model was. gensim does not need to be installed.

Given the same random numbers, the vectors equal gensim's up to rounding. Unlike gensim, which draws
new random numbers for every call, the same document always gets the same vector.

Training is not supported. Use gensim for that, on a Python version it supports.
"""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import pickle
import zlib
from collections.abc import Sequence
from os import PathLike, fspath
from typing import IO, Any

import numpy

#: gensim reads this many known words of a document and ignores the rest.
MAX_DOCUMENT_WORDS = 10_000

#: Limits the memory for the weights that are looked up in advance.
_WORDS_AT_ONCE = 1000

# The sigmoid is looked up in a table, and an output beyond its ends teaches the model nothing.
_SIGMOID_RANGE = 6.0
_SIGMOID_STEPS = 1000
_SIGMOID_SCALE = 83  # 1000 / 6 / 2 in whole numbers
_x = numpy.exp((numpy.arange(_SIGMOID_STEPS) / _SIGMOID_STEPS * 2 - 1) * _SIGMOID_RANGE).astype(numpy.float32)
_SIGMOID = (_x / (_x + numpy.float32(1))).tolist()
del _x

# The linear congruential generator of java.util.Random, 48 bits wide.
_LCG_FACTOR = 25214903917
_LCG_MASK = (1 << 48) - 1


class _RandomStream:
    """The random numbers gensim draws while it reads one document once."""

    def __init__(self, random: numpy.random.RandomState) -> None:
        self._state = (1 << 24) * int(random.randint(0, 1 << 24)) + int(random.randint(0, 1 << 24))

    def draw(self, count: int) -> numpy.ndarray:
        """Return the next *count* numbers of up to 48 bits. The arithmetic wraps at 64 bits, which keeps the low 48."""
        if not count:
            return numpy.empty(0, dtype=numpy.uint64)
        factors = numpy.full(count + 1, _LCG_FACTOR, dtype=numpy.uint64)
        factors[0] = 1
        factors = numpy.multiply.accumulate(factors)
        increments = numpy.zeros(count + 1, dtype=numpy.uint64)
        increments[1:] = numpy.add.accumulate(factors[:-1]) * numpy.uint64(11)
        states = (factors * numpy.uint64(self._state) + increments) & numpy.uint64(_LCG_MASK)
        self._state = int(states[-1])
        return states[:-1] >> numpy.uint64(16)


class SavedObject:
    """Stands in for any other gensim class in a saved model. It holds the attributes and does nothing."""


class Doc2VecInference(SavedObject):
    """Infers document vectors with the weights of a gensim (4.0 or later) Doc2Vec model.

    An instance has the attributes of the gensim model it comes from. It is made by :func:`load_pickle`,
    :meth:`load` or :meth:`from_gensim`.
    """

    wv: Any
    dv: Any
    alpha: float
    min_alpha: float
    epochs: int

    @classmethod
    def from_gensim(cls, model: Any) -> Doc2VecInference:
        """Wrap a trained gensim model. The weights are shared, not copied."""
        inference = cls()
        inference.__dict__.update(model.__dict__)
        return inference

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Doc2VecInference:
        """Load a model saved with gensim's ``Doc2Vec.save``. Unpickling runs code, so load trusted files only."""
        name = fspath(path)
        with open(name, "rb") as file:
            model = load_pickle(file)
        if not isinstance(model, cls):
            raise ValueError(f"{name} does not hold a Doc2Vec model")
        _load_separate_arrays(model, name)
        return model

    def infer_vector(
        self,
        doc_words: Sequence[str],
        alpha: float | None = None,
        min_alpha: float | None = None,
        epochs: int | None = None,
        *,
        start: numpy.ndarray | None = None,
        random: numpy.random.RandomState | None = None,
    ) -> numpy.ndarray:
        """Infer the vector of a document.

        Args:
            doc_words: The words of the document.
            alpha: The first learning rate. By default the model's.
            min_alpha: The last learning rate. By default the model's.
            epochs: How often the document is read. By default the model's.
            start: The vector to start from. By default a small one that depends only on the words.
            random: The random numbers to use. By default the same for every call.
        """
        if isinstance(doc_words, str):
            raise TypeError("doc_words must be a list of words, not one string")
        if not self.sg and self.dm_concat:
            raise NotImplementedError("Doc2Vec models trained with dm_concat=1 need gensim")
        alpha = alpha or self.alpha
        epochs = epochs or self.epochs
        step = (alpha - (min_alpha or self.min_alpha)) / max(epochs - 1, 1)
        size = self.dv.vector_size
        if start is None:
            seed = zlib.crc32(" ".join(doc_words).encode("utf-8", errors="surrogatepass"))
            start = (numpy.random.Generator(numpy.random.SFC64(seed)).random(size).astype(numpy.float32) - 0.5) / size
        if random is None:
            random = numpy.random.RandomState(0)

        vector = numpy.array(start, dtype=numpy.float32)
        known = self.wv.key_to_index
        words = numpy.array([known[word] for word in doc_words if word in known], dtype=numpy.int64)
        for _ in range(epochs):
            self._read_document(vector, words, alpha, random)
            alpha -= step
        return vector

    def _read_document(
        self, vector: numpy.ndarray, words: numpy.ndarray, alpha: float, random: numpy.random.RandomState
    ) -> None:
        """Move *vector* towards predicting *words*, once through the document."""
        stream = _RandomStream(random) if self.negative or self.sample else None
        if self.sample:
            # Frequent words are left out at random.
            words = words[self.wv.expandos["sample_int"][words] >= stream.draw(len(words))]
        words = words[:MAX_DOCUMENT_WORDS]

        context, scale = (None, None) if self.sg else self._context(words, random)
        targets, wanted = self._negative_samples(words, stream) if self.negative else (None, None)
        for first in range(0, len(words), _WORDS_AT_ONCE):
            if targets is not None:
                compared = self.syn1neg[targets[first : first + _WORDS_AT_ONCE]]
            for index, word in enumerate(words[first : first + _WORDS_AT_ONCE].tolist()):
                position = first + index
                inputs, factor = vector, None
                if context is not None:
                    inputs, factor = context[position] + vector, scale[position]
                    if self.cbow_mean:
                        inputs, factor = inputs * factor, None
                changes = []
                if self.hs:
                    rows = self.syn1[self.wv.expandos["point"][word]]
                    answers = [1 - code for code in self.wv.expandos["code"][word].tolist()]
                    changes.append(_gradient(rows, inputs, answers, alpha))
                    if context is None:
                        # Without a context, gensim applies the first method before it computes the second.
                        vector += changes.pop()
                if targets is not None:
                    changes.append(_gradient(compared[index], inputs, wanted[position], alpha))
                for change in changes:
                    vector += change if factor is None else change * factor

    def _context(self, words: numpy.ndarray, random: numpy.random.RandomState) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return the sum of the vectors around each word, and one over how many there are with the document's own."""
        count = len(words)
        # Each word gets a window of a random size up to the largest.
        windows = numpy.full(count, self.window)
        if self.shrink_windows:
            windows -= random.randint(0, self.window, count)
        vectors = self.wv.vectors[words]
        # The sum of any stretch of words is the difference of two running totals.
        totals = numpy.zeros((count + 1, vectors.shape[1]))
        numpy.cumsum(vectors, axis=0, out=totals[1:])
        first = numpy.maximum(numpy.arange(count) - windows, 0)
        last = numpy.minimum(numpy.arange(count) + windows + 1, count)
        around = (totals[last] - totals[first] - vectors).astype(numpy.float32)
        # The word itself is left out and the document's own vector added, so the number stays the same.
        return around, (1 / (last - first)).astype(numpy.float32)

    def _negative_samples(self, words: numpy.ndarray, stream: _RandomStream) -> tuple[numpy.ndarray, list]:
        """Return, for each word, the words to compare it with (itself first) and what the model should answer."""
        cumulative = self.cum_table
        draws = stream.draw(len(words) * self.negative) % numpy.uint64(cumulative[-1])
        others = numpy.searchsorted(cumulative, draws).reshape(len(words), self.negative)
        # The word itself is no negative example, so it is skipped when it is drawn.
        wanted = numpy.where(others == words[:, None], None, 0).tolist()
        return numpy.column_stack([words, others]), [[1, *answers] for answers in wanted]


def _gradient(rows: numpy.ndarray, inputs: numpy.ndarray, wanted: list[int | None], alpha: float) -> numpy.ndarray:
    """Return the change to *inputs* that brings the outputs of *rows* closer to *wanted*, ignoring those of None."""
    # There are few rows, and for few numbers plain Python is faster than numpy.
    weights = [
        (answer - _SIGMOID[int((output + _SIGMOID_RANGE) * _SIGMOID_SCALE)]) * alpha
        if answer is not None and -_SIGMOID_RANGE < output < _SIGMOID_RANGE
        else 0.0
        for output, answer in zip((rows @ inputs).tolist(), wanted, strict=True)
    ]
    return numpy.array(weights, dtype=numpy.float32) @ rows


class _Unpickler(pickle.Unpickler):
    """Reads pickles that mention gensim, without importing it."""

    def find_class(self, module: str, name: str) -> Any:
        if module.split(".")[0] == "gensim":
            return Doc2VecInference if name == "Doc2Vec" else SavedObject
        return super().find_class(module, name)


def load_pickle(file: IO[bytes]) -> Any:
    """Unpickle *file* (also from cloudpickle), with each gensim Doc2Vec model as a :class:`Doc2VecInference`.

    Unpickling runs code, so load trusted files only.
    """
    return _Unpickler(file).load()


def _load_separate_arrays(saved: SavedObject, name: str) -> None:
    """Read the large arrays that gensim saves in files of their own, next to the model."""
    for attribute in getattr(saved, "__recursive_saveloads", []):
        _load_separate_arrays(getattr(saved, attribute), f"{name}.{attribute}")
    for attribute in getattr(saved, "__numpys", []):
        setattr(saved, attribute, numpy.load(f"{name}.{attribute}.npy", allow_pickle=False))


__all__ = ["Doc2VecInference", "SavedObject", "load_pickle"]
