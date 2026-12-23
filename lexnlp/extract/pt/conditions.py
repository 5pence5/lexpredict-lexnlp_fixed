"""Condition extraction for Portuguese."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

from lexnlp.extract.common.annotations.condition_annotation import ConditionAnnotation
from lexnlp.extract.common.clauses import clause_extraction
from lexnlp.extract.pt.clause_grammar import GRAMMAR


def get_condition_annotations(text: str) -> Generator[ConditionAnnotation]:
    """Find conditions in Portuguese text, see :func:`lexnlp.extract.common.clauses.clause_extraction.get_condition_annotations`."""
    yield from clause_extraction.get_condition_annotations(text, GRAMMAR)


def get_condition_annotation_list(text: str) -> list[ConditionAnnotation]:
    """:return: the same as :func:`get_condition_annotations`, as a list"""
    return list(get_condition_annotations(text))


def get_conditions(text: str) -> Generator[tuple[str | None, str | None, str | None]]:
    """Yield the cue of each condition and the text before and after it."""
    for annotation in get_condition_annotations(text):
        yield annotation.condition, annotation.pre, annotation.post
