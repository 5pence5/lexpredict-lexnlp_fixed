.. _extract_en_distances:

========================================================
:mod:`lexnlp.extract.en.distances`: Extracting distances
========================================================

The :mod:`lexnlp.extract.en.distances` module contains methods that allow for the extraction
of distance references from text.  Distances that are covered by default in this module include:

 * km
 * kilometer, kilometers
 * kilometre, kilometres
 * mile
 * miles
 * mi

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/lexnlp/extract/en/tests/test_distance.py


.. currentmodule:: lexnlp.extract.en.distances


Extracting distances
--------------------
.. autofunction:: get_distances

Example ::

    >>> import lexnlp.extract.en.distances
    >>> text = "Within 50 miles of office."
    >>> print(list(lexnlp.extract.en.distances.get_distances(text)))
    [(Decimal('50.0'), 'mile')]


Units
-----
Inch, foot, yard, mile, nautical mile, millimeter, centimeter, meter and kilometer are recognised, with
their plurals and abbreviations.  To add a unit,
for the whole process:

    >>> from lexnlp.extract.common.numbers.extractors import add_unit
    >>> add_unit("en", "furlong", "length", ["furlong", "furlongs"])
    >>> print(lexnlp.extract.en.distances.get_distance_list("3 furlongs"))
    [(Decimal('3.0'), 'furlong')]

For areas, volumes, masses and energy, see
:mod:`lexnlp.extract.en.measures`.
