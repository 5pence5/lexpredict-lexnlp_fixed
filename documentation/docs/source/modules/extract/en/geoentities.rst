.. _extract_en_geoentities:

=====================================================================================
:mod:`lexnlp.extract.en.geoentities`: Extracting geographic and geopolitical entities
=====================================================================================

The :mod:`lexnlp.extract.en.geoentities` module contains methods that allow for the extraction
of geopolitical or geographic references from text.

.. attention::
    The methods in this module need a list of entities to look for. One is in the LexPredict Legal Dictionary repository:
    https://github.com/LexPredict/lexpredict-legal-dictionary

    This data is governed by a separate Creative Commons Attribution Share Alike 4.0 license here:
    https://github.com/LexPredict/lexpredict-legal-dictionary/blob/1.0.7/LICENSE


The full list of current unit test cases can be found here:
https://github.com/LexPredict/lexpredict-lexnlp/tree/master/test_data/lexnlp/extract/en/tests/test_geoentities


.. currentmodule:: lexnlp.extract.en.geoentities


Extracting geographic entities
------------------------------
.. autofunction:: get_geoentities

Example ::

    >>> from lexnlp.extract.en.dict_entities import DictionaryEntry, DictionaryEntryAlias
    >>> from lexnlp.extract.en.geoentities import get_geoentities, get_geoentity_annotations
    >>> virginia = DictionaryEntry(id=1, name="Virginia", aliases=[DictionaryEntryAlias("Commonwealth of Virginia")])
    >>> text = "The company is registered in the Commonwealth of Virginia."
    >>> for entity, alias in get_geoentities(text, [virginia]):
    ...     print(entity.name, "-", alias.alias)
    Virginia - Commonwealth of Virginia
    >>> print([text[slice(*place.coords)] for place in get_geoentity_annotations(text, [virginia])])
    ['Commonwealth of Virginia']

.. note::
    For examples of loading and using entities from the LexPredict Legal Dictionary repository,
    please refer to the source code examples here:
    https://github.com/LexPredict/lexpredict-lexnlp/blob/master/lexnlp/extract/en/tests/test_geoentities.py
