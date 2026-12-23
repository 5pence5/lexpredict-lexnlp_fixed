.. _extract_de_citations:

========================================================
:mod:`lexnlp.extract.de.citations`: Extracting citations
========================================================

The :mod:`lexnlp.extract.de.citations` module contains methods that allow for the extraction
of "BGBl" citations from text.  Sample citations that are covered by this module include:

 * BGBl. I S. 434
 * Artikel 2 des Gesetzes vom 20. Juli 2017 (BGBl. I S. 2789)
 * Artikel 2 Absatz 1 Satz 1 Nr. 1 bis 3 Buchstabe b und c des Gesetzes v. 2. Januar 2002, BGBl. I S. 2477

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/lexnlp/extract/de/tests/test_citations.py


.. currentmodule:: lexnlp.extract.de.citations

Extracting citations
--------------------
.. autofunction:: get_citation_list

Example ::

    >>> import lexnlp.extract.de.citations
    >>> text = "Artikel 2 des Gesetzes vom 20. Juli 2017 (BGBl. I S. 2789)"
    >>> print(lexnlp.extract.de.citations.get_citation_list(text))
    [{'location_start': 0,
      'location_end': 58,
      'text': 'Artikel 2 des Gesetzes vom 20. Juli 2017 (BGBl. I S. 2789)',
      'article': '2',
      'number': '',
      'sentence': '',
      'date': '20. Juli 2017',
      'page': '2789',
      'year': '',
      'letter': '',
      'paragraph': '',
      'subparagraph': '',
      'part': 'I'}]
