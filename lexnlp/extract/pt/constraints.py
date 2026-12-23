"""Constraint extraction for Portuguese."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

from lexnlp.extract.common.annotations.constraint_annotation import ConstraintAnnotation
from lexnlp.extract.common.clauses import clause_extraction
from lexnlp.extract.pt.clause_grammar import GRAMMAR


def get_constraint_annotations(text: str) -> Generator[ConstraintAnnotation]:
    """Find constraints in Portuguese text, see :func:`lexnlp.extract.common.clauses.clause_extraction.get_constraint_annotations`."""
    yield from clause_extraction.get_constraint_annotations(text, GRAMMAR)


def get_constraint_annotation_list(text: str) -> list[ConstraintAnnotation]:
    """:return: the same as :func:`get_constraint_annotations`, as a list"""
    return list(get_constraint_annotations(text))


def get_constraints(text: str) -> Generator[tuple[str | None, str | None, str | None]]:
    """Yield the cue of each constraint and the text before and after it."""
    for annotation in get_constraint_annotations(text):
        yield annotation.constraint, annotation.pre, annotation.post
