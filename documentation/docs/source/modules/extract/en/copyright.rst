.. _extract_en_copyright:

===================================================================
:mod:`lexnlp.extract.en.copyright`: Extracting copyright references
===================================================================

The :mod:`lexnlp.extract.en.copyright` module extracts copyright statements
and can optionally retain their source text.

.. currentmodule:: lexnlp.extract.en.copyright

Extracting copyright references
-------------------------------

.. autofunction:: get_copyrights

Example ::

    >>> from lexnlp.extract.en.copyright import get_copyrights
    >>> text = "(C) Copyright 1993-1996 Hughes Information Systems Company"
    >>> print(list(get_copyrights(text)))
    [('Copyright', '1993-1996', 'Hughes Information Systems Company')]
