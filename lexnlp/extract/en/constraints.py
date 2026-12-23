"""Constraint extraction for English.

This module implements basic constraint extraction functionality in English.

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

from lexnlp.extract.common.annotations.constraint_annotation import ConstraintAnnotation
from lexnlp.extract.en.constraint_limits import find_limit
from lexnlp.extract.en.trigger_phrases import find_triggers, join_phrases

CONSTRAINT_PHRASES = [
    "after",
    "at least",
    "at most",
    "before",
    "equal to",
    "exactly",
    "first of",
    "greater",
    "greater of",
    "greater than",
    "greater than or equal to",
    "greatest of",
    "last of",
    "least of",
    "lesser",
    "lesser of",
    "lesser than",
    "less than",
    "less than or equal to",
    "maximum of",
    "maximum",
    "minimum of",
    "minimum",
    "more than",
    "more than or equal to",
    "no earlier than",
    "no later than",
    "no less than",
    "no more than",
    "not equal to",
    "not to exceed",
    "earlier than",
    "later than",
    "within",
    "exceed",
    "exceeds",
    "prior to",
    "highest",
    "least",
]

# "not less than" is the opposite of "less than", so the negation is a part of the constraint.
_NEGATED_COMPARISONS = [
    f"{word} than" for word in ("less", "lesser", "more", "greater", "fewer", "later", "earlier", "sooner")
]
CONSTRAINT_PHRASES += [
    "fewer than",
    "not exceed",
    "not exceeding",
    "not before",
    "not after",
    "not prior to",
    *(
        f"{negation} {comparison}"
        for negation in ("no", "not", "not be", "in no event", "in no event be")
        for comparison in _NEGATED_COMPARISONS
        if f"{negation} {comparison}" not in CONSTRAINT_PHRASES
    ),
]

CONSTRAINT_PHRASES += [
    "up to",
    "up to a maximum of",
    "up to and including",
    "not more frequently than",
    "no more frequently than",
    "no longer than",
    "not longer than",
    "no fewer than",
    "not fewer than",
    "no greater than",
    "not greater than",
    "in excess of",
    "not in excess of",
    "exceeding",
    "reaches",
    "or more",
    "or less",
    "or fewer",
    "or greater",
    "or earlier",
    "or later",
    "on or before",
    "on or after",
    "on or prior to",
    "by",
    "by no later than",
    "until no later than",
    "following",
    "for a period of",
    "for a term of",
    "for a minimum of",
    "for a maximum of",
    "at a minimum of",
    "a minimum of",
    "a maximum of",
    "capped at",
    "limited to",
    "one and only",
]

# These words limit something only when an amount or a date is next to them
_NEEDS_LIMIT = frozenset(
    (
        "up to",
        "exceeding",
        "in excess of",
        "reaches",
        "or more",
        "or less",
        "or fewer",
        "or greater",
        "or earlier",
        "or later",
    )
    + ("by", "following", "for a period of", "for a term of", "limited to", "capped at", "one and only")
)

# The pattern holds nothing but the phrases and their boundaries. Wildcards around them, which the
# first versions had, backtrack catastrophically on trigger-free text (see find_triggers).
CONSTRAINT_PATTERN_TEMPLATE = r"""(?<![\w\-])(?P<constraint>{constraint_pattern})(?![\w\-])"""


def _is_constraint(text: str, start: int, end: int) -> bool:
    """Words which need a limit do not split the text around the other triggers when they have none, "by" above all."""
    phrase = " ".join(text[start:end].lower().split())
    return (
        phrase not in _NEEDS_LIMIT
        or find_limit(text, phrase, (start, end), (max(0, start - 200), end + 200)) is not None
    )


# ================================
# Patterns for duration matching
# ================================
def create_constraint_pattern(constraint_pattern_template, constraint_phrases):
    """
    Create constraint pattern.
    :param constraint_pattern_template:
    :param constraint_phrases:
    :return:
    """
    return constraint_pattern_template.format(constraint_pattern=join_phrases(constraint_phrases))


# Materialize pattern and create regex
CONSTRAINT_PATTERN = create_constraint_pattern(CONSTRAINT_PATTERN_TEMPLATE, CONSTRAINT_PHRASES)
RE_CONSTRAINT = re.compile(CONSTRAINT_PATTERN, re.IGNORECASE | re.UNICODE | re.DOTALL | re.MULTILINE | re.VERBOSE)


def get_constraints(
    text: str,
    strict: bool = False,
) -> Generator[tuple[str | None, str | None, str | None]]:
    """
    Find possible constraints in natural language.
    :param text:
    :param strict:
    :return:
    """

    # Iterate through all potential matches
    for ant in get_constraint_annotations(text, strict):
        yield ant.constraint, ant.pre, ant.post


def get_constraint_list(
    text: str,
    strict: bool = False,
) -> list[tuple[str | None, str | None, str | None]]:
    """
    Find possible constraints in natural language.
    :param text:
    :param strict:
    :return:
    """
    return list(get_constraints(text, strict))


def get_constraint_annotations(text: str, strict: bool = False) -> Generator[ConstraintAnnotation]:
    """
    Find possible constraints in natural language.

    ``operator`` and ``value`` of an annotation say what the limit is. They are None when the phrase is there but limits
    nothing ("within the Territory"). ``pre`` and ``post`` reach to the neighbouring trigger phrases or to the bounds of
    the sentence, and ``coords`` cover ``pre`` and the trigger phrase.

    :param text: the text to search
    :param strict: skip a trigger phrase which stands alone in its sentence
    :return: the annotations in text order
    """
    for trigger in find_triggers(text, RE_CONSTRAINT, "constraint", _is_constraint):
        if strict and not trigger.pre and not trigger.post:
            continue

        limit = find_limit(text, trigger.phrase, trigger.span, trigger.sentence)
        if not limit and trigger.phrase in _NEEDS_LIMIT:
            continue

        # "shall not be less than" constrains in the same way as "not less than"
        constraint = trigger.phrase.replace(" be ", " ")
        pre = trigger.pre.lower()

        # A trailing word of ``pre`` may complete a longer phrase, e.g. "no,less than"
        combined = f"{pre.rstrip(' ,.;')} {constraint}"
        if combined in CONSTRAINT_PHRASES:
            constraint = combined

        yield ConstraintAnnotation(
            coords=trigger.coords,
            constraint=constraint,
            pre=pre,
            post=trigger.post.lower(),
            cue_coords=trigger.span,
            operator=limit.operator if limit else None,
            value=text[slice(*limit.span)] if limit else None,
            value_coords=limit.span if limit else None,
            value_type=limit.value_type if limit else None,
        )


def get_constraint_annotation_list(text: str, strict: bool = False) -> list[ConstraintAnnotation]:
    """
    Find possible constraints in natural language.
    :param text:
    :param strict:
    :return: A list of ConstraintAnnotations
    """
    return list(get_constraint_annotations(text, strict))
