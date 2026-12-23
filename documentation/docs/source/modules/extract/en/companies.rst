.. _extract_en_companies:

===================================================================
:mod:`lexnlp.extract.en.entities.nltk_maxent`: Extracting companies
===================================================================

The :mod:`lexnlp.extract.en.entities.nltk_maxent` module extracts the names of
companies, persons and places.

A company is found by the legal form that ends its name, such as "Inc." or "GmbH". From there the name
is read backwards, word by word, until something that cannot belong to it. A company without
a legal form is not found this way.

Representative inputs include:

* ``Deutsche Bank Securities Inc.``
* ``ACME, INC.``
* ``Wells Fargo Bank Minnesota, National Association``
* ``LexPredict LLC``

.. currentmodule:: lexnlp.extract.en.entities.nltk_maxent

Extracting companies
--------------------

.. autofunction:: get_companies

Example ::

    >>> from lexnlp.extract.en.entities.nltk_maxent import get_companies
    >>> print(list(get_companies("This contract is between Acme Corp. and LexPredict LLC.")))
    [('Acme', 'Corp'), ('LexPredict', 'LLC')]

.. autofunction:: get_company_annotations

The position of a company covers its name and its legal form ::

    >>> from lexnlp.extract.en.entities.nltk_maxent import get_company_annotations
    >>> text = "This contract is between Acme Corp. and LexPredict LLC."
    >>> print([text[slice(*company.coords)] for company in get_company_annotations(text)])
    ['Acme Corp.', 'LexPredict LLC']

.. autofunction:: get_parties_as

Example ::

    >>> from lexnlp.extract.en.entities.nltk_maxent import get_parties_as
    >>> print(list(get_parties_as("This lease is between Acme, Inc., as Landlord, and Globex LLC, as Tenant.")))
    [('Acme', 'Inc', None, 'Landlord'), ('Globex', 'LLC', None, 'Tenant')]

Extracting persons and places
-----------------------------
These functions use the named-entity chunker of NLTK.

.. autofunction:: get_persons

.. autofunction:: get_geopolitical

Example ::

    >>> from lexnlp.extract.en.entities.nltk_maxent import get_geopolitical, get_persons
    >>> print(list(get_persons("This Agreement is signed by John Smith.")))
    ['John Smith']
    >>> print(list(get_geopolitical("incorporated in Delaware, United States")))
    ['Delaware, United States']

For other statistical models, see :mod:`lexnlp.extract.ner`.
