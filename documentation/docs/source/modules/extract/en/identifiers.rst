.. _extract_en_identifiers:

==============================================================================
:mod:`lexnlp.extract.en.identifiers`: Extracting identifiers and personal data
==============================================================================

.. automodule:: lexnlp.extract.en.identifiers

.. currentmodule:: lexnlp.extract.en.identifiers


Types
-----

 * people: ``ssn``, ``itin``, ``tin`` (one of SSN, ITIN and EIN, undecided), ``partial_ssn``,
   ``passport``, ``date_of_birth``, ``email``, ``phone``
 * accounts: ``bank_account``, ``partial_account``, ``routing_number``, ``iban``, ``bic``, ``payment_card``
 * companies: ``ein``, ``lei``
 * securities: ``cusip`` (with CINS and private placement numbers), ``isin``, ``sedol``, ``figi``
 * filings: ``us_patent``, ``us_patent_application``, ``us_patent_publication``, ``us_trademark_serial``,
   ``us_trademark_registration``, ``us_copyright_registration``


Extracting identifiers
----------------------
.. autofunction:: get_identifier_annotations

.. autofunction:: get_identifiers

Example ::

    >>> from lexnlp.extract.en.identifiers import get_identifier_list
    >>> get_identifier_list("CUSIP No. 037833101")
    [{'location_start': 10,
      'location_end': 19,
      'type': 'cusip',
      'text': '037833101',
      'value': '037833101',
      'check': 'failed',
      'context': 'CUSIP No.',
      'confidence': 'low',
      'reason': "labelled 'CUSIP No.'; the check digit does not match"}]


Redacting identifiers
---------------------
.. autofunction:: redact_identifiers

Example ::

    >>> from lexnlp.extract.en.identifiers import redact_identifiers
    >>> redact_identifiers("Jane Roe (SSN 401-33-9876)")
    ('Jane Roe (SSN [SSN])', [Redaction(identifier_type='ssn', start=14, end=25, redacted_start=14, redacted_end=19)])
