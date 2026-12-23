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
from lexnlp.extract.en.condition_clauses import find_condition_clause, find_governed_clause, get_condition_kind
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
    "provided",
    "subject only to",
    "subject always to",
    "subject in all respects to",
    "subject exclusively to",
    "if and as",
    "if and when",
    "if and to the extent",
    "in case",
    "in case of",
    "in the case of",
    "in default of",
    "once",
    "while",
    "during",
    "throughout",
    "upon",
    "whenever",
    "assuming",
    "depending on",
    "depending upon",
    "to the fullest extent",
    "to the maximum extent",
    "only if",
    "only to the extent",
    "even if",
    "except",
    "except for",
    "except in",
    "except with respect to",
    "other than",
    "excluding",
    "exclusive of",
    "save as",
    "save for",
    "with the exception of",
    "without limiting",
    "without prejudice to",
    "regardless of",
    "irrespective of",
]

# The same words in another role: "the state where it is located", "based upon", "the Services provided by"
_NOT_A_CONDITION = {
    "where": re.compile(
        r"(?<=\b(?:states?|places?|locations?|premises|jurisdictions?|countr(?:y|ies)|offices?|address(?:es)?|sites?|areas?|territor(?:y|ies)"
        r"|court|city|county|instances?|room|facility|facilities)\s+)where|where(?=\s+(?:indicated|shown|marked))",
        re.IGNORECASE,
    ),
    "provided": re.compile(
        r"(?<![,;(]\s*)provided|provided(?=\s+(?:by|to|for|in|under|herein|hereunder|on|at|with|from|pursuant|above|below|as|and|or|through|therein)\b)",
        re.IGNORECASE,
    ),
    # "upon" introduces a condition only when an event follows
    "upon": re.compile(
        r"(?<=\b(?:based|expires?|solely|relied|rely|relying|agreed|agreeing|depend(?:s|ed|ent)?|call(?:ed)?|incumbent|binding|imposed|conferred|levied)\s+)upon"
        r"|upon(?!\s+(?:(?:the|an?|any|such|its|their|either|written|prior|\w+['’]s?|full|final|successful|satisfactory|mutual|early|earlier|later|of|occurrence|\w+ly)\s+){0,4}"
        r"(?:terminat|expir|receipt|receiv|request|notice|notif|occur|complet|execut|deliver|approv|accept|breach|default|payment|closing|consummat|earlier|later"
        r"|happen|death|dissol|bankrupt|insolv|consent|discover|written|demand|commence|exercis|effective|conclusion|satisf|fail|agreement|sale|transfer|merger|change|declar|determin|submission|issuance|filing|purchase|achiev|learning|becoming|cessation|surrender|return|publication|signature|signing|launch|shipment|entry|\w+ing\b))",
        re.IGNORECASE,
    ),
    # "the Tenant is in default of the Lease" states a breach
    "in default of": re.compile(
        r"(?<=\b(?:is|are|was|were|be|been|being|not|remains?|then|party|materially)\s+)in", re.IGNORECASE
    ),
    "once": re.compile(
        r"(?<=\b(?:at|than|more|only|not|least)\s+)once|once(?=\s+(?:every|per|a|each|in|again|or)\b|\s*[,.;)])",
        re.IGNORECASE,
    ),
    "while": re.compile(r"(?<=\b(?:a|the|worth|short)\s+)while", re.IGNORECASE),
    "excluding": re.compile(r"(?<=\b(?:of|by|for|from)\s+)excluding", re.IGNORECASE),
}


def _is_condition(text: str, start: int, end: int) -> bool:
    other_role = _NOT_A_CONDITION.get(text[start:end].lower())
    return not other_role or not other_role.match(text, start)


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
        ConditionAnnotation: ``clause`` is the condition itself and ``governed`` what depends on it. ``pre`` and ``post`` reach to the neighbouring trigger phrases or to the
        bounds of the sentence, ``coords`` cover ``pre`` and the trigger phrase.
    """

    for trigger in find_triggers(text, RE_CONDITION, "condition", _is_condition):
        if strict and not trigger.pre and not trigger.post:
            continue
        clause = find_condition_clause(text, trigger.phrase, trigger.span, trigger.sentence)
        governed = find_governed_clause(text, trigger.span, clause, trigger.sentence)
        yield ConditionAnnotation(
            coords=trigger.coords,
            condition=trigger.phrase,
            pre=trigger.pre,
            post=trigger.post,
            kind=get_condition_kind(trigger.phrase),
            cue_coords=trigger.span,
            clause=text[slice(*clause)] if clause else None,
            clause_coords=clause,
            governed=text[slice(*governed)] if governed else None,
            governed_coords=governed,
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
