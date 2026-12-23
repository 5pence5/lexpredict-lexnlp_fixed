.. _nlp_en_segments_outline:

================================================================================
:mod:`lexnlp.nlp.en.segments.outline`: Finding clauses, headings and their order
================================================================================

The :mod:`lexnlp.nlp.en.segments.outline` module finds the clauses of a contract, their headings
and how they nest, and also the title, table of contents, signature blocks and attached schedules.

Example ::

    >>> from lexnlp.nlp.en.segments.outline import get_clauses
    >>> text = "ARTICLE 1. PAYMENT\n\n1.1 Buyer shall pay $500.\n\n1.2 Payment is due in 30 days.\n"
    >>> [(clause.path, clause.heading) for clause in get_clauses(text)]
    [(('1',), 'PAYMENT'), (('1', '1.1'), None), (('1', '1.2'), None)]

.. automodule:: lexnlp.nlp.en.segments.outline
    :members: get_outline, get_clauses, Outline, Clause, Region
