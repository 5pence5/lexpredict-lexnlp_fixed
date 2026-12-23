.. _extract_en_courts:

============================================================
:mod:`lexnlp.extract.en.courts`: Extracting court references
============================================================

The :mod:`lexnlp.extract.en.courts` module contains methods that allow for the extraction
of court or venue references from text.

.. attention::
    The list of courts is part of the package. It comes from the LexPredict Legal Dictionary repository:
    https://github.com/LexPredict/lexpredict-legal-dictionary

    It includes:
     * US Federal and State courts
     * Canadian courts
     * Australian courts

    For German courts, see :mod:`lexnlp.extract.de.courts`.

    This data is governed by a separate Creative Commons Attribution Share Alike 4.0 license here:
    https://github.com/LexPredict/lexpredict-legal-dictionary/blob/1.0.7/LICENSE


The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_courts


.. currentmodule:: lexnlp.extract.en.courts


Extracting courts
-----------------
.. autofunction:: get_courts

Example ::

    >>> import lexnlp.extract.en.courts
    >>> text = "The case will be heard in E.D. Va. next month"
    >>> print(list(lexnlp.extract.en.courts.get_courts(text)))
    [{'attrs': {'start': 26, 'end': 34},
      'tags': {'Extracted Entity Type': 'court',
               'Extracted Entity Court Name': 'Eastern District of Virginia',
               'Extracted Entity Text': 'E.D. Va.',
               'Extracted Entity Court Type': 'Federal District Court',
               'Extracted Entity Court Jurisdiction': 'Virginia'}}]

    >>> text = "To be heard in either E.D. Va. or S.D.N.Y."
    >>> for court in lexnlp.extract.en.courts.get_court_annotations(text):
    ...     print(court.name, court.coords)
    Eastern District of Virginia (22, 30)
    Southern District of New York (34, 42)


Identifying courts
------------------
Each annotation of :func:`get_court_annotations` has the attributes ``court_id``, ``citation``, ``start_date``,
``end_date``, ``is_ambiguous`` and ``candidate_ids``. ``get_courts(text, with_ids=True)`` adds them to the dictionaries.
The ids are those of CourtListener and the ``courts-db`` package. Courts which these lack have ids that start with
``lexnlp:``. If a text fits several courts, ``court_id`` is empty and ``candidate_ids`` has all of them.

.. autofunction:: resolve_court
.. autofunction:: get_court_by_id

Example ::

    >>> from lexnlp.extract.en.courts import resolve_court
    >>> resolve_court("Bankr. D. Del.").court_id
    'deb'
    >>> resolve_court("Tex. App.—Houston").status
    'ambiguous'
    >>> resolve_court("Court of Appeals of the District of Columbia", year=1920).court_id
    'cadc'
