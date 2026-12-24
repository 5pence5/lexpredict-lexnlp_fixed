.. _extract_en_pii:

==================================================================================
:mod:`lexnlp.extract.en.pii`: Extracting personally-identifiable information (PII)
==================================================================================

The :mod:`lexnlp.extract.en.pii` module contains methods that allow for the extraction
of personally identifying information from text.  Examples include:

 * US phone numbers
 * US social security numbers

With ``extended=True`` it also finds the other personal data types of
:mod:`lexnlp.extract.en.identifiers`, such as bank accounts, passports, dates of
birth and e-mail addresses.

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_pii


.. currentmodule:: lexnlp.extract.en.pii


Extracting PII
--------------
Numbers that cannot have been issued, such as an SSN that starts with 9, are left out.

.. autofunction:: get_pii

Example ::

    >>> import lexnlp.extract.en.pii
    >>> text = "John Doe (401-33-9876)"
    >>> print(list(lexnlp.extract.en.pii.get_pii(text)))
    [('ssn', '401-33-9876')]
    >>> text = "Mary Doe (212-555-0134), born 03/04/1962"
    >>> print(list(lexnlp.extract.en.pii.get_pii(text)))
    [('us_phone', '(212) 555-0134')]
    >>> print(list(lexnlp.extract.en.pii.get_pii(text, extended=True)))
    [('us_phone', '(212) 555-0134'), ('date_of_birth', '1962-03-04')]


.. autofunction:: get_ssns

.. autofunction:: get_us_phones
