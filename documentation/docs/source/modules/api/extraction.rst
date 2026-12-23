.. _extraction_api:

Additional extraction APIs
==========================

The locale-specific guides cover the most commonly used extractors. This page
documents the cross-locale dispatch layer and the maintained extractors that do
not yet have dedicated guides.

Cross-locale dispatch
---------------------

These functions take the locale first and the text second, for example
``get_money_annotations("pt-BR", text)``. An empty locale means English. A
language without an extractor of its own raises ``UnsupportedLocaleError``.
The function for geographic entities also needs the list of entities to look for.

.. automodule:: lexnlp.extract.all_locales.amounts
   :members:
   :show-inheritance:

.. autofunction:: get_amount_annotations

.. automodule:: lexnlp.extract.all_locales.citations
   :members:
   :show-inheritance:

.. autofunction:: get_citation_annotations

.. automodule:: lexnlp.extract.all_locales.copyrights
   :members:
   :show-inheritance:

.. autofunction:: get_copyright_annotations

.. automodule:: lexnlp.extract.all_locales.court_citations
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.all_locales.courts
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.all_locales.dates
   :members:
   :show-inheritance:

.. autofunction:: get_date_annotations

.. automodule:: lexnlp.extract.all_locales.definitions
   :members:
   :show-inheritance:

.. autofunction:: get_definition_annotations

.. automodule:: lexnlp.extract.all_locales.durations
   :members:
   :show-inheritance:

.. autofunction:: get_duration_annotations

.. automodule:: lexnlp.extract.all_locales.geoentities
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.all_locales.languages
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.all_locales.money
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.all_locales.percents
   :members:
   :show-inheritance:

Many documents at once
----------------------

``executor="process"`` spreads the work over CPU cores. The script then has to
start its work under ``if __name__ == "__main__":``. The default runs in one
background thread. More threads make LexNLP's own extractors slower.

.. automodule:: lexnlp.extract.batch.async_extract
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.batch.progress
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.batch.pandas_output
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.batch.fuzzy_dates
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.batch.fuzzy_patterns
   :members:
   :show-inheritance:

Named entities with statistical models
--------------------------------------

.. automodule:: lexnlp.extract.ner
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.ner.gliner_backend
   :members:
   :show-inheritance:

HTML
----

.. automodule:: lexnlp.extract.common.preprocessing.html_cleaner
   :members:
   :show-inheritance:

English
-------

.. automodule:: lexnlp.extract.en.addresses.addresses
   :members:
   :show-inheritance:

.. autofunction:: get_addresses

.. automodule:: lexnlp.extract.en.contracts.predictors
   :members:
   :show-inheritance:

.. currentmodule:: lexnlp.extract.en.dict_entities

.. autoclass:: DictionaryEntryAlias

.. autoclass:: DictionaryEntry

.. autoclass:: AliasBanRecord

.. autoclass:: AliasBanList

.. autoclass:: SearchResultPosition

.. autoclass:: DictionaryEntity

.. autofunction:: normalize_text

.. autofunction:: alias_is_banlisted

.. autofunction:: conflicts_take_first_by_id

.. autofunction:: conflicts_top_by_priority

.. autofunction:: prepare_alias_banlist_dict

.. automodule:: lexnlp.extract.en.entities.nltk_re
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.en.entities.nltk_tokenizer
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.en.entities.stanford_ner
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.en.preprocessing.span_tokenizer
   :members:
   :show-inheritance:

German
------

.. automodule:: lexnlp.extract.de.copyrights
   :members:
   :show-inheritance:

.. currentmodule:: lexnlp.extract.de.court_citations

.. autofunction:: get_court_citation_annotations

.. autofunction:: get_court_citation_annotation_list

.. autofunction:: get_court_citations

.. autofunction:: get_court_citation_list

.. automodule:: lexnlp.extract.de.courts
   :members:
   :show-inheritance:

.. autofunction:: get_court_annotation_list

.. autofunction:: get_courts

.. autofunction:: get_court_list

.. currentmodule:: lexnlp.extract.de.definitions

.. autofunction:: get_definition_annotations

.. autofunction:: get_definition_annotation_list

.. autofunction:: get_definitions

.. autofunction:: get_definition_list

.. automodule:: lexnlp.extract.de.geoentities
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.de.identifiers
   :members:
   :show-inheritance:

The functions for laws find nothing until ``lexnlp.extract.de.laws.parser`` is set
to a ``LawsParser`` with your own tables of laws.

.. automodule:: lexnlp.extract.de.laws
   :members:
   :show-inheritance:

.. autoclass:: LawsParser

.. autofunction:: get_law_annotation_list

.. autofunction:: get_laws

.. autofunction:: get_law_list

.. currentmodule:: lexnlp.extract.de.money

.. autofunction:: get_money

.. autofunction:: get_money_list

.. autofunction:: get_money_annotations

.. autofunction:: get_money_annotation_list

Spanish
-------

.. automodule:: lexnlp.extract.es.copyrights
   :members:
   :show-inheritance:

.. autofunction:: get_copyright_annotations

.. autofunction:: get_copyright_annotation_list

.. autofunction:: get_copyrights

.. autofunction:: get_copyright_list

.. automodule:: lexnlp.extract.es.courts
   :members:
   :show-inheritance:

.. currentmodule:: lexnlp.extract.es.definitions

.. autofunction:: get_definition_annotations

.. autofunction:: get_definition_annotation_list

.. autofunction:: get_definitions

.. autofunction:: get_definition_list

.. automodule:: lexnlp.extract.es.identifiers
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.es.numbers
   :members:
   :show-inheritance:

.. currentmodule:: lexnlp.extract.es.regulations

.. autofunction:: get_regulation_annotations

.. autofunction:: get_regulation_annotation_list

.. autofunction:: get_regulations

.. autofunction:: get_regulation_list

Portuguese
----------

.. automodule:: lexnlp.extract.pt.amounts
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.citations
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.copyrights
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.courts
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.dates

.. autofunction:: get_dates

.. autofunction:: get_date_annotations

.. autofunction:: get_date_annotation_list

.. automodule:: lexnlp.extract.pt.definitions
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.distances
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.durations
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.identifiers
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.money
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.percents
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.pii
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.ratios
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.regulations
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.trademarks
   :members:
   :show-inheritance:

.. automodule:: lexnlp.extract.pt.urls
   :members:
   :show-inheritance:
