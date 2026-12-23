.. _extract_clauses:

=======================================================================
Definitions, conditions and constraints in German, Spanish, Portuguese
=======================================================================

The modules ``definitions``, ``conditions`` and ``constraints`` of :mod:`lexnlp.extract.de`,
:mod:`lexnlp.extract.es` and :mod:`lexnlp.extract.pt` have the same functions and return the same annotations::

    >>> from lexnlp.extract.es.conditions import get_condition_annotations
    >>> text = "Si el arrendatario no paga la renta, el arrendador podrá resolver el contrato."
    >>> for ant in get_condition_annotations(text):
    ...     print((ant.condition, ant.kind, ant.clause, ant.governed))
    ('si', 'condition', 'el arrendatario no paga la renta', 'el arrendador podrá resolver el contrato')

    >>> from lexnlp.extract.de.constraints import get_constraint_annotations
    >>> for ant in get_constraint_annotations("Der Bericht ist innerhalb von zwei Wochen vorzulegen."):
    ...     print((ant.operator, ant.value, ant.value_type))
    ('<=', 'zwei Wochen', 'duration')

    >>> from lexnlp.extract.pt.definitions import get_definition_annotations
    >>> text = "A Modelo S.A., doravante denominada CONTRATADA, presta os serviços."
    >>> for ant in get_definition_annotations(text):
    ...     print((ant.name, ant.kind, ant.definition))
    ('CONTRATADA', 'inline', 'Modelo S.A.')

``lexnlp.extract.all_locales.conditions`` and ``constraints`` choose the language by a locale such as ``"es-MX"``.

One engine serves all three languages. What it knows about a language is in ``clause_grammar`` and
``definition_grammar`` of that language: lists of cue phrases and a few patterns.

.. automodule:: lexnlp.extract.common.clauses.clause_extraction
   :members: ClauseGrammar, ConditionCue, LimitCue, get_condition_annotations, get_constraint_annotations

.. automodule:: lexnlp.extract.common.clauses.definition_extraction
   :members: DefinitionGrammar, get_definition_annotations
