.. _extract_en_definitions:

======================================================================
:mod:`lexnlp.extract.en.definitions`: Extracting definition statements
======================================================================

The :mod:`lexnlp.extract.en.definitions` module contains methods that allow for the extraction
of definitional statements from text.  Example statements that are covered by default in this module are:

 * X shall [not] include ...
 * X shall have the meaning ...
 * X is hereby changed to ...
 * X shall be interpreted ...
 * X shall for purposes ...
 * X shall be deemed to ...
 * X shall refer to ...
 * X shall mean ...
 * X is defined ...
 * The word “X” includes every description of ...
 * The term “X” means ...
 * Description of term (the "x")

The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_definitions


.. currentmodule:: lexnlp.extract.en.definitions


Extracting definitions
----------------------
.. autofunction:: get_definitions

Example ::

    >>> import lexnlp.extract.en.definitions
    >>> text = 'and Acme, LLC ("Client")'
    >>> print(list(lexnlp.extract.en.definitions.get_definitions(text)))
    ['Client']
    >>> text = "“Advance” means a Revolving Credit Advance"
    >>> print(list(lexnlp.extract.en.definitions.get_definitions(text)))
    ['Advance']

.. autofunction:: get_definitions_explicit

This function also returns the source sentence and the position of the term ::

    >>> print(list(lexnlp.extract.en.definitions.get_definitions_explicit('"Losses" is defined in Section 8.')))
    [('Losses', '"Losses" is defined in Section 8.', (1, 7))]

Terms and their meanings
------------------------
.. autofunction:: get_definition_annotations

An annotation says how the term is defined (``kind`` is ``means``, ``reference`` or ``inline``) and what
it means. ``aliases`` lists other terms with the same meaning, and ``scope`` the part of the document the
definition is limited to::

    >>> text = '"Affiliate" means any entity that controls a party.'
    >>> for ant in lexnlp.extract.en.definitions.get_definition_annotations(text):
    ...     print((ant.name, ant.kind, ant.definition))
    ('Affiliate', 'means', 'any entity that controls a party')


Finding terms with a trained model
----------------------------------

The rules above are the default and are a little more accurate. A small trained model finds the same kinds of
terms, and its ``threshold`` trades missed terms for false ones::

    >>> from lexnlp.extract.common.annotation_locator_type import AnnotationLocatorType
    >>> from lexnlp.extract.en.definitions import get_definitions, parser_ml_classifier
    >>> parser_ml_classifier.load_compressed()
    >>> print(list(get_definitions(text, locator_type=AnnotationLocatorType.MlWordVectorBased)))
    ['Affiliate']

``scripts/train_definition_model.py`` trains it.
