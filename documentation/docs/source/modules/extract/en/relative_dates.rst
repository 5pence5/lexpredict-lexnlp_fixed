.. _extract_en_relative_dates:

==================================================================
:mod:`lexnlp.extract.en.relative_dates`: Extracting relative dates
==================================================================

The :mod:`lexnlp.extract.en.relative_dates` module finds dates given by their distance from another
date or from an event, such as "the third anniversary of the Effective Date" or "within 30 days after
receipt of the invoice".

.. currentmodule:: lexnlp.extract.en.relative_dates

.. autofunction:: get_relative_date_annotations

Example ::

    >>> from lexnlp.extract.en.relative_dates import get_relative_date_annotations
    >>> text = 'Dated as of January 31, 2019 (the "Effective Date"). It ends one month after the Effective Date.'
    >>> for found in get_relative_date_annotations(text):
    ...     print(found.offset, found.direction, found.anchor_text, found.anchor_date, found.date)
    {'month': 1} after the Effective Date 2019-01-31 2019-02-28

``date`` is computed if the text says when the anchor is: the date itself, a term defined for a date, or
the date of the agreement.  Otherwise ``anchor_date`` and ``date`` are ``None``, and ``anchor_text`` names the event.
Business days are counted without public holidays, which ``is_estimate`` marks.

.. autofunction:: add_offset
