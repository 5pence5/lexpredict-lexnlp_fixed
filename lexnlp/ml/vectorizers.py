""" """

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# standard library
from abc import ABC, abstractmethod
from collections.abc import Iterable
from os import PathLike
from typing import TYPE_CHECKING

# third-party imports
from numpy import fromiter, ndarray

from lexnlp.ml.doc2vec import Doc2VecInference

if TYPE_CHECKING:
    from gensim.models.doc2vec import Doc2Vec


class Vectorizer(ABC):
    @abstractmethod
    def vectorize(self, tokens) -> ndarray:
        raise NotImplementedError


class VectorizerKeywordSearch(Vectorizer):
    """
    Searches an iterable of strings for an exact matches of keywords.
    If a keyword is in the iterable of elements, then its positive value is returned
    (index=1). Otherwise, the negative value is returned.

    Example:

        tokens = ['a', 'b', 'c', 'e', 'f']

        keywords = [('d', 1.0, 0.0), ('f', 1.0, 0.0)]

        vectorize(tokens) => array([0.0, 1.0])
    """

    def __init__(self, keywords: Iterable[tuple[str, float, float]]) -> None:
        """
        Args:
            keywords (Iterable[Tuple[str, float, float]]):
                An iterable of tuples in the form of (keyword, value_if_present, value_if_absent).
                Example: ('keyword', 1.0, 0.0)
        """
        self.keywords: tuple[tuple[str, float, float]] = tuple(keywords)

    def vectorize(self, tokens: Iterable[str]) -> ndarray:
        return fromiter(
            iter=(
                value_present if keyword in tokens else value_absent
                for keyword, value_present, value_absent in self.keywords
            ),
            dtype=float,
            count=len(self.keywords),
        )


class VectorizerDoc2Vec(Vectorizer):
    """
    Vectorizes an iterable of strings using a Doc2Vec language model trained with Gensim.

    Gensim itself is not needed, unless its own model object is passed.
    """

    def __init__(self, doc2vec: Doc2Vec | Doc2VecInference | PathLike) -> None:
        self.doc2vec: Doc2Vec | Doc2VecInference = self._load_doc2vec(doc2vec)

    @staticmethod
    def _load_doc2vec(doc2vec: Doc2Vec | Doc2VecInference | PathLike) -> Doc2Vec | Doc2VecInference:
        """
        Args:
            doc2vec:
                A Doc2Vec language model, or the path of one saved with Gensim's `Doc2Vec.save(...)`.

        Returns:
            A Doc2Vec language model that can infer vectors.

        Raises:
            ValueError if `doc2vec` is neither.
        """
        if isinstance(doc2vec, PathLike):
            return Doc2VecInference.load(doc2vec)
        if hasattr(doc2vec, "infer_vector"):
            return doc2vec
        raise ValueError("doc2vec must be a Doc2Vec model or the path of one")

    def vectorize(self, tokens) -> ndarray:
        return self.doc2vec.infer_vector(doc_words=tokens)
