.. _extract_en_durations:

========================================================
:mod:`lexnlp.extract.en.durations`: Extracting durations
========================================================

The :mod:`lexnlp.extract.en.durations` module contains methods that allow for the extraction
of durations from text.  Durations that are covered by default in this module include:

 * nine (9) months
 * 5 years and 6 months
 * 48 hours
 * 10 business days

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_durations


.. currentmodule:: lexnlp.extract.en.durations


Extracting durations
--------------------
.. autofunction:: get_durations

Example ::

    >>> import lexnlp.extract.en.durations
    >>> text = "This Agreement shall terminate in nine (9) months."
    >>> print(list(lexnlp.extract.en.durations.get_durations(text)))
    [('month', Decimal('9.0'), Decimal('270.0'))]

    >>> import lexnlp.extract.en.durations
    >>> text = "The period shall not exceed a dozen seconds."
    >>> print(list(lexnlp.extract.en.durations.get_durations(text)))
    [('second', Decimal('12.0'), Decimal('0.0001'))]

The results are the unit, the amount and the number of days. A month counts as 30 days and a year as
365. The days are rounded to four decimal places. Parts of one duration are added up ::

    >>> text = "The term is 5 years and 6 months."
    >>> print(list(lexnlp.extract.en.durations.get_durations(text)))
    [('day', Decimal('2005.0'), Decimal('2005.0'))]

Business, working, banking and trading days have their own type. Five of them count as a week, and
public holidays are not counted ::

    >>> text = "Payment is due within 10 business days."
    >>> print(list(lexnlp.extract.en.durations.get_durations(text)))
    [('business day', Decimal('10.0'), Decimal('14.0'))]

Customizing duration statement extraction
-----------------------------------------
Duration statement extraction can be customized.  Three attributes of the class
`EnDurationParser` store the configuration:

 * `DURATION_MAP`: This `Dictionary` stores the units and the number of days in each.
 * `DURATION_PTN`: This `String` stores the regular expression pattern that drives matching in this module.
 * `DURATION_PTN_RE`: The compiled pattern.

The example below demonstrates a simple addition of a new unit::

    >>> # Out of the box behavior
    >>> import lexnlp.extract.en.durations
    >>> text = "The Agreement shall terminate in two fortnights."
    >>> print(list(lexnlp.extract.en.durations.get_durations(text)))
    []

    >>> # Customize the durations
    >>> from fractions import Fraction
    >>> import regex as re
    >>> parser = lexnlp.extract.en.durations.EnDurationParser
    >>> parser.DURATION_MAP["fortnight"] = Fraction(14)
    >>> parser.DURATION_PTN = parser.DURATION_PTN.replace("(?P<unit>", "(?P<unit>fortnight|")
    >>> parser.DURATION_PTN_RE = re.compile(
    ...     parser.DURATION_PTN,
    ...     re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

    >>> # Run the `get_durations` method again to test
    >>> print(list(lexnlp.extract.en.durations.get_durations(text)))
    [('fortnight', Decimal('2.0'), Decimal('28.0'))]
