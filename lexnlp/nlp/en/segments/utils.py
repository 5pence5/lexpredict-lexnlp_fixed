"""Utility methods for segmentation classifiers

This module implements utility methods for segmentation, such as shared methods to generate
document character distributions.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import string

from lexnlp.utils.decorators import handle_invalid_text


def normalize_line_endings(text: str) -> str:
    """
    Replace Windows line endings, which the segmentation models haven't seen: a document has to give the same
    character distribution whichever line endings it is saved with. The result must not be used for offsets.
    """
    return text.replace("\r\n", "\n")


def feature_lines_count(lines_count: int, line_window_pre: int, line_window_post: int) -> int:
    """
    Return the line count to derive a segmenter's feature columns from.

    The feature-name builders drop window offsets that a short document cannot
    reach. The bundled models were trained on every offset and do not check the
    width of their input, so a narrower row makes scikit-learn read past the end
    of the array and return arbitrary predictions. Never going below the window
    keeps every column; offsets without a line are then filled with -1, which is
    how lines near the edge of longer documents are already represented.
    """
    return max(lines_count, line_window_pre + 1, line_window_post + 1)


@handle_invalid_text(return_value={})
def build_document_distribution(text: str, characters=string.printable, norm=True) -> dict[str, int | float]:
    """
    Build document character distribution based on fixed character, optionally norming.
    :param text:
    :param characters:
    :param norm:
    :return:
    """
    # Build character vector
    char_vector = {}
    for character in characters:
        char_vector[f"doc_char_{character}"] = text.count(character)

    # Norm if requested
    if norm:
        total = float(sum(char_vector.values()))
        # ``total`` is zero when the text has none of ``characters`` at all, as
        # with a document written entirely in a non-Latin script.
        for key in char_vector:
            char_vector[key] = char_vector[key] / total if total else 0.0

    return char_vector


@handle_invalid_text(return_value={})
def build_document_line_distribution(text: str, characters=string.printable, norm=True) -> dict[str, int | float]:
    """
    Build document and line character distribution for section segmenting based
    on fixed character, optionally normalizing vector.
    """

    # Build character vector
    feature_vector = {}
    for character in characters:
        feature_vector[f"doc_char_{character}"] = text.count(character)
        feature_vector[f"doc_startchar_{character}"] = 0
    feature_vector["doc_startchar_other"] = 0

    # Build line start vector
    for line in text.splitlines():
        if len(line.strip()) > 0:
            character = line.strip()[0]
            if character in characters:
                feature_vector[f"doc_startchar_{character}"] += 1
            else:
                feature_vector["doc_startchar_other"] += 1
        else:
            continue

    # Norm if requested
    if norm:
        total_char = float(sum([b for a, b in feature_vector.items() if a.startswith("doc_char")]))
        total_startchar = float(sum([b for a, b in feature_vector.items() if a.startswith("doc_startchar")]))

        for character in feature_vector:
            if character.startswith("doc_char"):
                feature_vector[character] = feature_vector[character] / total_char if total_char else 0.0
            elif character.startswith("doc_startchar"):
                feature_vector[character] = (
                    feature_vector[character] / total_startchar if total_startchar != 0.0 else 0.0
                )

    return feature_vector
