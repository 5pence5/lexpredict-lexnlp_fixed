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

#: How many words are computed together. More words need more rounds, see :func:`_changes`.
_WORDS_AT_ONCE = 32

# The sigmoid is looked up in a table, and an output beyond its ends teaches the model nothing.
_SIGMOID_RANGE = 6.0
_SIGMOID_STEPS = 1000
_SIGMOID_SCALE = 83  # 1000 / 6 / 2 in whole numbers
_x = numpy.exp((numpy.arange(_SIGMOID_STEPS) / _SIGMOID_STEPS * 2 - 1) * _SIGMOID_RANGE).astype(numpy.float32)
_x /= _x + numpy.float32(1)
#: The error for each step of the table: first for a wanted output of 0, then for 1. Both have a 0 added at each end.
_ERRORS = numpy.concatenate([numpy.pad(wanted - _x[: 12 * _SIGMOID_SCALE], 1) for wanted in (0, 1)])
_LAST_STEP = len(_ERRORS) // 2 - 1
del _x

#: ``_BEFORE[i, j]`` is 1 if word j of a block comes before word i.
_BEFORE = numpy.tri(_WORDS_AT_ONCE, k=-1, dtype=numpy.float32)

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

        # gensim draws these in the same order.
        windows = None if self.sg else self._windows(len(words), random)
        methods = []
        if self.hs:
            methods.append((self.syn1, *self._path_samples(words)))
        if self.negative:
            methods.append((self.syn1neg, *self._negative_samples(words, stream)))

        if self.sg and len(methods) > 1:
            # Here gensim applies the first method before it computes the second, one word at a time.
            blocks = [(slice(i, i + 1), [method]) for i in range(len(words)) for method in methods]
        else:
            blocks = [(slice(i, i + _WORDS_AT_ONCE), methods) for i in range(0, len(words), _WORDS_AT_ONCE)]
        for block, used in blocks:
            rows = numpy.concatenate([weights.take(samples[block], axis=0) for weights, samples, _, _ in used], axis=1)
            wanted = numpy.concatenate([answers[block] for _, _, answers, _ in used], axis=1)
            rates = numpy.concatenate([counted[block] for _, _, _, counted in used], axis=1) * numpy.float32(alpha)
            fixed, scale = numpy.float32(0), numpy.float32(1)
            if windows is not None:
                around, scale = self._context(words, windows, block)
                fixed = numpy.matvec(rows, around)
            if self.sg or self.cbow_mean:
                # The model reads the mean of the context and the document's own vector.
                changes = _changes(rows, fixed * scale, scale, wanted, rates, vector)
            else:
                # It reads their sum, and each gets an equal share of the change.
                changes = _changes(rows, fixed, numpy.float32(1), wanted, rates * scale, vector)
            vector += changes.sum(axis=0)

    def _windows(self, count: int, random: numpy.random.RandomState) -> numpy.ndarray:
        """Return how far the context of each word reaches: a random distance up to the largest."""
        windows = numpy.full(count, self.window)
        if self.shrink_windows:
            windows -= random.randint(0, self.window, count)
        return windows

    def _context(
        self, words: numpy.ndarray, windows: numpy.ndarray, block: slice
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return the sum of the vectors around each word of a block, and one over their number."""
        windows = windows[block, None]
        positions = numpy.arange(block.start, block.start + len(windows))[:, None]
        first = max(block.start - self.window, 0)
        nearby = words[first : block.stop + self.window]
        distances = numpy.abs(numpy.arange(first, first + len(nearby)) - positions)
        inside = (distances <= windows).astype(numpy.float32)
        # The word itself is left out and the document's own vector added, so the number stays the same.
        scale = 1 / inside.sum(axis=1, keepdims=True)
        inside[distances == 0] = 0
        return inside @ self.wv.vectors.take(nearby, axis=0), scale

    def _path_samples(self, words: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Return the path to each word in the tree of all words, in the form of :meth:`_negative_samples`."""
        points, codes = self.wv.expandos["point"], self.wv.expandos["code"]
        shape = len(words), max((len(points[word]) for word in words), default=0)
        samples = numpy.zeros(shape, dtype=numpy.int64)
        answers = numpy.zeros(shape, dtype=numpy.float32)
        counted = numpy.zeros(shape, dtype=numpy.float32)
        for index, word in enumerate(words):
            length = len(points[word])
            samples[index, :length] = points[word]
            answers[index, :length] = 1 - codes[word].astype(numpy.float32)
            counted[index, :length] = 1
        return samples, answers, counted

    def _negative_samples(
        self, words: numpy.ndarray, stream: _RandomStream
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Return the words to compare each word with (itself first), the right answers, and 0 for each to ignore."""
        cumulative = self.cum_table
        draws = stream.draw(len(words) * self.negative) % numpy.uint64(cumulative[-1])
        others = numpy.searchsorted(cumulative, draws).reshape(len(words), self.negative)
        samples = numpy.column_stack([words, others])
        answers = numpy.zeros(samples.shape, dtype=numpy.float32)
        answers[:, 0] = 1
        # The word itself is no negative example, so it is skipped when it is drawn.
        counted = numpy.ones(samples.shape, dtype=numpy.float32)
        counted[:, 1:] = others != words[:, None]
        return samples, answers, counted


def _changes(
    rows: numpy.ndarray,
    fixed: numpy.ndarray,
    scale: numpy.ndarray,
    wanted: numpy.ndarray,
    rates: numpy.ndarray,
    vector: numpy.ndarray,
) -> numpy.ndarray:
    """Return how each word of a block changes *vector*, each word starting from the changes of those before it.

    Done word by word, this is slow in Python. So all words are computed at once with a guess for the
    changes before them, at first none, and again with the changes that gives, until nothing moves. Each
    change is small, so that takes three or four rounds. The outcome is the one of going word by word: the
    first word never depends on a guess, so after one round the second does not either, and so on.

    Args:
        rows: The weights to compare with, for each word.
        fixed: The part of the outputs that does not depend on *vector*.
        scale: The factor of *vector* in the outputs.
        wanted: The right answers.
        rates: The learning rate of each output, 0 to ignore it.
        vector: The vector before the block.
    """
    before = _BEFORE[: len(rows), : len(rows)]
    middle = numpy.float32(_SIGMOID_RANGE * _SIGMOID_SCALE + 1)
    offsets = wanted.astype(numpy.int32) * (_LAST_STEP + 1)
    outputs = fixed + (rows @ vector) * scale
    previous = changes = None
    while True:
        steps = numpy.clip(outputs * _SIGMOID_SCALE + middle, 0, _LAST_STEP).astype(numpy.int32)
        if previous is not None and steps.tobytes() == previous.tobytes():
            return changes
        previous = steps
        changes = numpy.vecmat(_ERRORS.take(steps + offsets) * rates, rows)
        outputs = numpy.matvec(rows, before @ changes + vector)
        outputs *= scale
        outputs += fixed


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
