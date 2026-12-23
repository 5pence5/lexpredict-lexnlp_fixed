"""Condition extraction for English.

This module implements basic condition extraction functionality in English.

Todo:
  * Improved unit tests and case coverage
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.condition_annotation import ConditionAnnotation
from lexnlp.extract.en.trigger_phrases import find_triggers, join_phrases

CONDITION_PHRASES = [
    "if",
    "if not",
    "when",
    "when not",
    "where",
    "where not",
    "unless and until",
    "unless",
    "unless not",
    "until",
    "until not",
    "as soon as",
    "as soon as not",
    "provided that",
    "provided that not",
    "subject to",
    "not subject to",
    "upon the occurrence",
    "conditioned on",
    "conditioned upon",
    "conditional on",
    "conditional upon",
    "contingent on",
    "contingent upon",
    "in the event",
    "in the event of",
    "in the event that",
    "except as",
    "except if",
    "except that",
    "except to the extent",
    "except when",
    "except where",
    "notwithstanding",
    "so long as",
    "as long as",
    "to the extent",
    "to the extent that",
    "provided however",
    "provided however that",
    "provided further",
    "provided further that",
    "provided, that",
    "provided, however",
    "provided, however, that",
    "provided, further",
    "provided, further, that",
]

# The pattern holds nothing but the phrases and their boundaries. Wildcards around them, which the
# first versions had, backtrack catastrophically on trigger-free text (see find_triggers).
CONDITION_PATTERN_TEMPLATE = r"""(?<![\w\-])(?P<condition>{condition_pattern})(?![\w\-])"""


# ================================
# Patterns for condition matching
# ================================
def create_condition_pattern(condition_pattern_template, condition_phrases):
    """
    Create condition pattern.
    :param condition_pattern_template:
    :param condition_phrases:
    :return:
    """
    return condition_pattern_template.format(condition_pattern=join_phrases(condition_phrases))


# Materialize pattern and create regex
CONDITION_PATTERN = create_condition_pattern(CONDITION_PATTERN_TEMPLATE, CONDITION_PHRASES)
RE_CONDITION = re.compile(CONDITION_PATTERN, re.IGNORECASE | re.UNICODE | re.DOTALL | re.MULTILINE | re.VERBOSE)


def get_conditions(
    text: str,
    strict: bool = True,
) -> Generator[tuple[str | None, str | None, str | None]]:
    """
    Get conditions possible conditions from natural language.

    Args:
        text (str):
            An input string to search for conditions.

        strict (bool=True):

    Yields:
        Tuples representing conditions.
    """
    for ant in get_condition_annotations(text, strict):
        yield ant.condition, ant.pre, ant.post


def get_condition_list(text, strict: bool = True) -> list[tuple[str | None, str | None, str | None]]:
    """
    Get a list of conditions possible conditions from natural language.

    Args:
        text (str):
            An input string to search for conditions.

        strict (bool=True):


    Yields:
        Tuples representing conditions.
    """
    return list(get_conditions(text, strict))


def get_condition_annotations(text: str, strict: bool = True) -> Generator[ConditionAnnotation]:
    """
    Get ConditionAnnotations.

    Args:
        text (str):
            An input string to search for conditions.

        strict (bool=True):
            Skip a trigger phrase which stands alone in its sentence.

    Yields:
        ConditionAnnotation: ``pre`` and ``post`` reach to the neighbouring trigger phrases or to the
        bounds of the sentence, ``coords`` cover ``pre`` and the trigger phrase.
    """

    for trigger in find_triggers(text, RE_CONDITION, "condition"):
        if strict and not trigger.pre and not trigger.post:
            continue
        yield ConditionAnnotation(
            coords=trigger.coords,
            condition=trigger.phrase,
            pre=trigger.pre,
            post=trigger.post,
        )


def get_condition_annotation_list(text: str, strict: bool = True) -> list[ConditionAnnotation]:
    """
    Get a list of ConditionAnnotations.

    Args:
        text (str):
            An input string to search for conditions.

        strict (bool=True):


    Returns:
        A list of ConditionAnnotations
    """
    return list(get_condition_annotations(text, strict))
