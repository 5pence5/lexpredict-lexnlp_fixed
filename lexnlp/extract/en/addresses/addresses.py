"""
Addresses extraction for English language.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os
import re
from collections.abc import Generator

from lexnlp.extract.common.annotations.address_annotation import AddressAnnotation
from lexnlp.extract.en.addresses import address_features
from lexnlp.extract.en.addresses.postal_addresses import find_postal_addresses
from lexnlp.extract.en.preprocessing.span_tokenizer import SpanTokenizer
from lexnlp.utils.unpickler import renamed_load

NGRAM_CLASSIFIER_FN = os.path.join(os.path.dirname(__file__), "addresses_clf.pickle")


class Address:
    def __init__(self, zip_code: str, country: str, state: str, city: str, addr1: str, addr2: str) -> None:
        super().__init__()
        self.zip_code = zip_code
        self.country = country
        self.state = state
        self.city = city
        self.addr1 = addr1
        self.addr2 = addr2 if addr2 != addr1 else None

    def __str__(self) -> str:
        return f"{self.addr1}, {self.addr2}, {self.city}, {self.state}, {self.country}, {self.zip_code}"

    def members(self):
        return self.zip_code, self.country, self.state, self.city, self.addr1, self.addr2

    def __eq__(self, other):
        if type(other) is type(self):
            return self.members() == other.members()
        return False

    def __hash__(self):
        return hash(self.members())


class NGramType:
    OTHER = 0
    ADDR_START = 1
    ADDR_MIDDLE = 2
    ADDR_END = 3


TOKENIZER = SpanTokenizer()


def _safe_index(sentence, token, point, safe: bool = False):
    try:
        return sentence.index(token, point)
    except ValueError:
        if safe:
            return None
        raise ValueError(f'Substring "{token}" not found in:\n"{sentence}"\nSearch start pos: {point}')


def align_tokens(tokens, sentence):
    """
    Copy of the same function from nltk fixing processing of double quotes.
    :param tokens:
    :param sentence:
    :return:
    """
    point = 0
    offsets = []
    for token in tokens:
        if token in ("``", "''"):
            start = _safe_index(sentence, '"', point, True)
            if start is None:
                start = _safe_index(sentence, "'", point)
            point += 1
        else:
            start = _safe_index(sentence, token, point)
            point = start + len(token)
        offsets.append((start, point))
    return offsets


def load_classifier():
    """Load the n-gram address classifier, preferring the skops sibling.

    A re-exported ``addresses_clf.skops`` produced by
    ``scripts/reexport_bundled_sklearn_models.py`` is preferred when it
    exists, because the legacy pickle still references the pre-1.0
    ``sklearn.tree.tree`` module path through :class:`RenameUnpickler`.
    """

    skops_path = os.path.join(os.path.dirname(__file__), "addresses_clf.skops")
    if os.path.exists(skops_path):
        from lexnlp.ml.model_io import OWN_ARTIFACT_EXTRA_TRUSTED, load_model

        return load_model(skops_path, trusted=True, extra_trusted=OWN_ARTIFACT_EXTRA_TRUSTED)
    with open(NGRAM_CLASSIFIER_FN, "rb") as f:
        return renamed_load(f)


NGRAM_CLASSIFIER = load_classifier()
NGRAM_WINDOW_HALF_WIDTH = 10
NGRAM_WINDOW_STEP = 1


def prepare_ngrams_in_text(
    text: str, window_half_width: int, window_step: int
) -> Generator[tuple[list[int], str, int, int]]:
    words2 = []

    for word, pos_token, word_start_pos, word_end_pos in TOKENIZER.get_token_spans(text):
        features = address_features.get_word_features(word, pos_token)
        # our tokenizer returns exact word_end_pos and we need it so that text[word_start_pos:word_end_pos] == word
        words2.append((word, pos_token, word_start_pos, word_end_pos + 1, features))

    i = 0
    len_words2 = len(words2)
    while i < len_words2:
        word, pos_token, word_start_pos, word_end_pos, _ = words2[i]
        features = []
        for j in range(i - window_half_width, i + window_half_width):
            if 0 <= j < len_words2:
                features.extend(words2[j][4])
            else:
                features.extend(address_features.ZERO_FEATURES)
        yield features, word, word_start_pos, word_end_pos
        i += window_step


_MARGIN_TOLERANCE = 2


def cleanup(address: str) -> str:
    address = address.strip("?:!.,;-_ \t")
    address = re.sub(r"\s+", " ", address)
    return address


def get_address_annotations(text: str) -> Generator[AddressAnnotation]:
    """
    Find postal addresses and their parts.

    :param text: the text to search
    :return: annotations whose ``text`` has its line breaks and repeated spaces replaced by single spaces
    """
    for address in find_postal_addresses(text):
        yield AddressAnnotation(
            coords=(address.start, address.end),
            locale="en",
            text=cleanup(address.text),
            street=address.street,
            city=address.city,
            region=address.region,
            postcode=address.postcode,
            country=address.country,
            country_code=address.country_code,
        )


def get_addresses(text: str) -> Generator[str]:
    for addr, _start, _end in get_address_spans(text):
        yield addr


def get_address_spans(text: str) -> Generator[tuple[str, int, int]]:
    """Yield the text, start and end of each postal address."""
    for address in find_postal_addresses(text):
        yield cleanup(address.text), address.start, address.end


def get_address_spans_by_classifier(text: str) -> Generator[tuple[str, int, int]]:
    """
    Yield address spans as the n-gram classifier of earlier versions finds them.

    It misses most addresses in contracts and reports much that is not one; ``get_address_spans`` replaces it.
    """
    possible_address_start = None
    possible_address_end = None
    margin = 0
    for ngram_features, _word, word_start_pos, word_end_pos in prepare_ngrams_in_text(
        text, NGRAM_WINDOW_HALF_WIDTH, NGRAM_WINDOW_STEP
    ):
        ngram_type = NGRAM_CLASSIFIER.predict([ngram_features])

        if possible_address_start is None:
            if ngram_type in (NGramType.ADDR_START, NGramType.ADDR_MIDDLE):
                possible_address_start = word_start_pos
                possible_address_end = word_end_pos
                margin = 0
        else:
            if ngram_type in (NGramType.ADDR_MIDDLE, NGramType.ADDR_END):
                possible_address_end = word_end_pos
                margin = 0
            elif ngram_type == NGramType.OTHER:
                if margin >= _MARGIN_TOLERANCE:
                    if possible_address_end - possible_address_start >= 20:
                        possible_address = text[possible_address_start:possible_address_end]
                        yield cleanup(possible_address), possible_address_start, possible_address_end
                    possible_address_end = None
                    possible_address_start = None
                    margin = 0
                else:
                    margin += 1
            else:  # ngram start again
                possible_address_end = word_end_pos
                possible_address_start = word_start_pos
                margin = 0

    if possible_address_start is not None:  # text ends with address
        possible_address = text[possible_address_start:possible_address_end]
        yield cleanup(possible_address), possible_address_start, possible_address_end
