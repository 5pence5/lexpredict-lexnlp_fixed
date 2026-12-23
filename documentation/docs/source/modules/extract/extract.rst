.. _extract:

========================================================================
:mod:`lexnlp.extract`: Extracting structured data from unstructured text
========================================================================

The :mod:`lexnlp.extract` package contains legal-text extractors grouped by
ISO two-character locale. English, German, Spanish, and Portuguese components share common
annotation and parsing infrastructure while preserving locale-specific rules.

Extraction methods generally follow a ``get_X`` generator pattern. Most modules
also have these variants:

* ``get_X_list`` returns a list instead of a generator;
* ``get_X_annotations`` yields annotation objects. Their ``coords`` give the start
  and the end of the match in the text;
* ``get_X_annotation_list`` returns the annotations as a list.

A few names in the English modules differ: ``get_dates_list``,
``get_acts_annotations``, ``get_acts_annotations_list`` and
``get_duration_annotations_list``. Definitions and dates have no function that
returns a list of annotations.

For example:

.. code-block:: python

   import lexnlp.extract.en.amounts

   text = "There are ten cows in the 2 acre pasture."
   print(list(lexnlp.extract.en.amounts.get_amounts(text)))

To choose the language by its code, use the functions in
``lexnlp.extract.all_locales``. To run an extractor on many documents, use
:mod:`lexnlp.extract.batch`. Both are described under :ref:`extraction_api`.

Pattern-based extraction
------------------------

English documentation covers:

* :ref:`acts <extract_en_acts>`
* :ref:`amounts <extract_en_amounts>`
* :ref:`citations <extract_en_citations>`
* :ref:`companies, persons and places <extract_en_companies>`
* :ref:`conditions <extract_en_conditions>`
* :ref:`constraints <extract_en_constraints>`
* :ref:`copyright references <extract_en_copyright>`
* :ref:`courts <extract_en_courts>`
* :ref:`CUSIP identifiers <extract_en_cusip>`
* :ref:`dates <extract_en_dates>`
* :ref:`definitions <extract_en_definitions>`
* :ref:`distances <extract_en_distances>`
* :ref:`durations <extract_en_durations>`
* :ref:`relative dates <extract_en_relative_dates>`
* :ref:`times of day <extract_en_times>`
* :ref:`geographic entities <extract_en_geoentities>`
* :ref:`identifiers and personal data <extract_en_identifiers>`
* :ref:`money <extract_en_money>`
* :ref:`percentages <extract_en_percents>`
* :ref:`personally identifiable information <extract_en_pii>`
* :ref:`ratios <extract_en_ratios>`
* :ref:`regulations <extract_en_regulations>`
* :ref:`trademarks <extract_en_trademarks>`
* :ref:`URLs <extract_en_urls>`

Addresses and contract classifiers are described under :ref:`extraction_api`.

German documentation covers:

* :ref:`amounts <extract_de_amounts>`
* :ref:`citations <extract_de_citations>`
* :ref:`dates <extract_de_dates>`
* :ref:`durations <extract_de_durations>`
* :ref:`percentages <extract_de_percents>`

Copyrights, courts, court citations, definitions, geographic entities,
identifiers, laws and money are described under :ref:`extraction_api`.

Spanish date extraction is described under :ref:`extract_es_dates`. Amounts,
copyrights, courts, definitions, identifiers, money, percentages and
regulations are described under :ref:`extraction_api`.

The Portuguese extractors are for Brazilian texts and are described under
:ref:`extraction_api`. They cover amounts, citations, copyrights, courts, dates,
definitions, distances, durations, identifiers, money, percentages, phone
numbers and e-mail addresses, ratios, regulations, trademarks and URLs.

NLP-assisted extraction
-----------------------

Named-entity extraction is available through NLTK maximum-entropy models,
legal-domain regular expressions, optional spaCy and GLiNER models
(:mod:`lexnlp.extract.ner`), and the optional Stanford NER integration.
The Stanford path requires separately bootstrapped, verified assets and Java;
it is not required by core pattern extractors.

Some extractors can use bundled classifiers to reject false positives.
Pipeline classifiers are reproducibly built or re-exported from pinned model
and corpus inputs; see the repository migration runbook for provisioning and
compatibility policy.

.. toctree::
   :hidden:
   :glob:

   de/*
   en/*
   es/*
   clauses
