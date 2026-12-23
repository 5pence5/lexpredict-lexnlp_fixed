"""Optional GLiNER2.5 model for names of organisations and people.

The company rules (``lexnlp.extract.en.entities``) read a name from its legal form, so they cannot see "Johns Hopkins
University" or "Stephen A. Schwarzman". GLiNER2.5-small (Apache-2.0, 74 million parameters) finds such names, runs on a
CPU and returns positions. It needs the ``[gliner]`` extra::

    uv pip install "lexnlp[gliner]"

The weights (about 300 MB) are downloaded from the Hugging Face Hub at the first call. ``LEXNLP_GLINER_MODEL`` selects
another GLiNER2.5 model or a local folder, and ``HF_HUB_OFFLINE=1`` keeps the hub library from going online.

* :func:`extract_gliner_entities` returns what the model finds.
* :func:`extract_names` adds it to the company rules. The rules win wherever both cover the same place.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os
from functools import lru_cache
from typing import Any

import regex as re

from lexnlp.extract.ner import HybridNERMatch

DEFAULT_MODEL = "fastino/gliner2.5-small-v1"
#: The reviewed version of the default model. A later upload does not change results.
DEFAULT_REVISION = "b5d42bf7dc7d01c40304ae4ed43c2f13c325a75b"
DEFAULT_THRESHOLD = 0.8

#: What the model is asked for, and the label it is reported under. "contract role" catches "Distributor" and the like,
#: which the model would otherwise report as people.
_LABELS = {"company": "ORG", "person": "PERSON", "contract role": None}
_CHUNK_WORDS = 384
_CHUNK_OVERLAP = 64

_QUOTES = "\"'“”‘’"
_DEFINED_TERM_RE = re.compile(
    rf"[{_QUOTES}]\s*(?:the\s+)?([\p{{L}}\p{{N}}][^{_QUOTES}\n]{{0,60}}?)\s*[,.]?[{_QUOTES}]", re.I
)


def gliner_is_available() -> bool:
    """Return True when the ``[gliner]`` extra is installed."""
    try:
        import gliner2  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=2)
def _load_model(name: str) -> Any:
    try:
        from gliner2 import AutoExtractor
    except ImportError as error:
        raise ImportError('GLiNER is not installed. Install it with: uv pip install "lexnlp[gliner]"') from error
    options = {"revision": DEFAULT_REVISION} if name == DEFAULT_MODEL else {}
    model = AutoExtractor.from_pretrained(name, map_location="cpu", **options)
    model.eval()
    return model


def extract_gliner_entities(
    text: str, *, threshold: float = DEFAULT_THRESHOLD, model_name: str | None = None
) -> list[HybridNERMatch]:
    """
    Find organisations ("ORG") and people ("PERSON") with GLiNER, in the order of the text.

    :param text: a text of any length, read in overlapping parts
    :param threshold: the lowest score to report, from 0 to 1
    :param model_name: a model of the GLiNER2.5 family, by default ``LEXNLP_GLINER_MODEL`` or GLiNER2.5-small
    :raises ImportError: if the ``[gliner]`` extra is not installed
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text.strip():
        return []
    model = _load_model(model_name or os.getenv("LEXNLP_GLINER_MODEL") or DEFAULT_MODEL)
    found = model.extract_entities_long(
        text,
        list(_LABELS),
        threshold=min(threshold, 0.5),
        chunk_size=_CHUNK_WORDS,
        chunk_overlap=_CHUNK_OVERLAP,
        include_confidence=True,
        include_spans=True,
    )["entities"]
    matches = [
        HybridNERMatch(
            start=item["start"],
            end=item["end"],
            text=text[item["start"] : item["end"]],
            label=label,
            backend="gliner",
            score=float(item["confidence"]),
        )
        for name, label in _LABELS.items()
        if label
        for item in found.get(name, [])
        if item["confidence"] >= threshold
    ]
    return _without_overlaps(matches)


def _without_overlaps(matches: list[HybridNERMatch]) -> list[HybridNERMatch]:
    """Keep the match with the best score of those which cover the same place."""
    kept: list[HybridNERMatch] = []
    for match in sorted(matches, key=lambda item: (-(item.score or 0), item.start)):
        if not any(match.start < other.end and other.start < match.end for other in kept):
            kept.append(match)
    return sorted(kept, key=lambda item: item.start)


def _is_name(match: HybridNERMatch, defined_terms: set[str]) -> bool:
    """Return False for what the model takes for a name although it is a defined term, a role or a description."""
    from lexnlp.extract.en.entities.legal_form_names import GENERIC_WORDS, STOP_WORDS

    words = re.findall(r"[\p{L}'’&]+", match.text.lower())
    return (
        len(words) > 1
        and match.text[0].isupper()
        and " ".join(match.text.lower().split()) not in defined_terms
        and not all(word in GENERIC_WORDS or word in STOP_WORDS for word in words)
    )


def extract_names(
    text: str, *, threshold: float = DEFAULT_THRESHOLD, model_name: str | None = None
) -> list[HybridNERMatch]:
    """
    Find the names of organisations and people in an English contract, in the order of the text.

    Companies come from the rules (``backend="rules"``, no score). GLiNER adds the organisations without a legal form
    and the people (``backend="gliner"``). Defined terms such as "Seller" are left out.

    The parameters are those of :func:`extract_gliner_entities`.
    """
    from lexnlp.extract.en.entities.nltk_maxent import get_company_annotations

    names = [
        HybridNERMatch(start=start, end=end, text=text[start:end], label="ORG", backend="rules")
        for start, end in (company.coords for company in get_company_annotations(text))
    ]
    defined_terms = {" ".join(term.lower().split()) for term in _DEFINED_TERM_RE.findall(text)}
    for match in extract_gliner_entities(text, threshold=threshold, model_name=model_name):
        if any(match.start < name.end and name.start < match.end for name in names):
            continue
        if _is_name(match, defined_terms):
            names.append(match)
    return sorted(names, key=lambda item: item.start)
