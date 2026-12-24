.. _extract_en_dates:

==========================================================
:mod:`lexnlp.extract.en.dates`: Extracting date references
==========================================================

The :mod:`lexnlp.extract.en.dates` module contains methods that allow for the extraction
of dates from text.  Sample formats that are handled by this module include:

 * February 1, 1998
 * 2017-06-01
 * 1st day of June, 2017
 * 31 October 2016
 * 15th of March 2000

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_dates


.. currentmodule:: lexnlp.extract.en.dates


Extracting dates
----------------
.. autofunction:: get_dates

Example ::

    >>> import lexnlp.extract.en.dates
    >>> text = "This agreement shall terminate on the 15th day of March, 2020."
    >>> print(list(lexnlp.extract.en.dates.get_dates(text)))
    [datetime.date(2020, 3, 15)]
    >>> text = "This agreement shall terminate on the 2nd of Apr 2030."
    >>> print(list(lexnlp.extract.en.dates.get_dates(text)))
    [datetime.date(2030, 4, 2)]

.. function:: get_date_annotations(text, strict=None, locale="", base_date=None, threshold=0.50)

    Yields a ``DateAnnotation`` for each date, with its position in ``coords``. The parameters are those of
    :func:`get_dates`.

.. note::
    English dates are read by the grammar in :mod:`lexnlp.extract.en.date_grammar`.  Where the
    text leaves out the day or the year, it is filled in, and ``DateAnnotation.implied_parts``
    names it: "June 2017" gives the first of June with ``("day",)``, and "March 31" gives
    the year of ``base_date`` with ``("year",)``.  Pass ``strict=True`` for complete dates only, or
    ``threshold=0.8`` to leave out those whose year is a guess.  ``score`` is fixed for each kind
    of mention and is not a probability.  A bare "12/21" is not reported, and neither are
    dates which recur ("March 31 of each year") or have a blank ("March __, 2021").
    ``DateAnnotation.time_zone`` names the zone of a time of day, and ``date`` itself carries none.



Advanced usage and customization
--------------------------------
For other locales than English, this module uses a cross-validated logistic classifier whose inputs are
the one-character and two-character sequence distributions within a 5-character window
of the potential date match.  The training and assessment data used can be found
in `train_default_model` and unit tests.

.. autofunction:: get_raw_date_list

.. autofunction:: get_raw_dates

.. autofunction:: get_date_features

.. autofunction:: build_date_model

.. autofunction:: train_default_model
