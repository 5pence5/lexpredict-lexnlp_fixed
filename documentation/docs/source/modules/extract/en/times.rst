.. _extract_en_times:

========================================================
:mod:`lexnlp.extract.en.times`: Extracting times of day
========================================================

The :mod:`lexnlp.extract.en.times` module finds times of day and their time zones.

.. currentmodule:: lexnlp.extract.en.times

.. autofunction:: get_times

Example ::

    >>> from lexnlp.extract.en.times import get_time_list
    >>> get_time_list("no later than 5:00 p.m., New York City time")
    [(datetime.time(17, 0), 'America/New_York')]

Zones are given by their IANA names.  Contracts write "EST" all year round for the time in New York, so
abbreviations stand for the place and not for a fixed offset.  If the place is not known, the zone is ``None``, and
``TimeAnnotation.time_zone_text`` holds the words of the text.

.. autofunction:: get_time_annotations
