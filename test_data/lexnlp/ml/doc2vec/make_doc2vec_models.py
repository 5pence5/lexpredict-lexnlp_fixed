"""Rebuild ``doc2vec_models.pickle``: small gensim models, and the vectors gensim infers with them.

Needs Python 3.13 or earlier and ``pip install "lexpredict-lexnlp[doc2vec-training]"``. The tests
read the file on every Python version, so that they compare with gensim where gensim does not exist::

    python test_data/lexnlp/ml/doc2vec/make_doc2vec_models.py
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path

from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from gensim.models.keyedvectors import pseudorandom_weak_vector

OUTPUT = Path(__file__).with_name("doc2vec_models.pickle")
WORDS = [f"w{i}" for i in range(60)]
WEIGHTS = [1 / (i + 1) for i in range(60)]
#: One model for each path through the algorithm. The first has the settings of the published is-contract model.
SETTINGS = {
    "published": {"dm": 1, "negative": 5, "sample": 1e-3, "window": 10},
    "sum": {"dm": 1, "negative": 5, "dm_mean": 0, "sample": 0},
    "fixed-window": {"dm": 1, "negative": 5, "sample": 0, "shrink_windows": False},
    "softmax": {"dm": 1, "negative": 0, "hs": 1, "sample": 0},
    "softmax-and-negative": {"dm": 1, "negative": 5, "hs": 1, "dm_mean": 0, "sample": 0},
    "bag": {"dm": 0, "negative": 5, "sample": 1e-2},
    "bag-softmax-and-negative": {"dm": 0, "negative": 5, "hs": 1, "sample": 0},
}


def main() -> None:
    source = random.Random(0)
    documents = [TaggedDocument(source.choices(WORDS, WEIGHTS, k=80), [i]) for i in range(100)]
    cases = {}
    for name, settings in SETTINGS.items():
        model = Doc2Vec(documents, vector_size=12, min_count=1, epochs=20, workers=1, seed=1, **settings)
        # gensim 4.4 overwrites this setting while it creates the model, but follows it afterwards.
        model.cbow_mean = settings.get("dm_mean", 1)
        words = [*source.choices(WORDS, WEIGHTS, k=200), "unknown"]
        case = {
            "model": pickle.dumps(model),
            "words": words,
            "start": pseudorandom_weak_vector(12, seed_string=" ".join(words)),
            "random": model.random.get_state(),
        }
        case["vector"] = model.infer_vector(words)
        cases[name] = case
    OUTPUT.write_bytes(pickle.dumps(cases))


if __name__ == "__main__":
    main()
