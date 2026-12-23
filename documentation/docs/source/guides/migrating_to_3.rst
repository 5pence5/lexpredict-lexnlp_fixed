.. _migrating_to_3:

Moving from 2.x to 3.0
======================

.. warning::
    This is a draft.  LexNLP 3.0 is not released, and parts of it may still change.
    ``lexnext`` stands for its package name, which is not chosen yet.

LexNLP 3.0 is a new package with one function, ``extract()``, in place of the separate
``get_*`` functions.  It installs beside LexNLP 2.x under its own name, so you can move one
extractor at a time and compare the two on your own documents.

Should you move?
----------------

* **Move** if you want typed values, links between results, one JSON format, or a
  permissive licence: 3.0 is under the MIT licence, and 2.x under the AGPL.
* **Stay on 2.x for now** if you need a language or extractor which the table below
  marks as missing, or the classifiers.

The same task in both versions
------------------------------

2.x ::

    from lexnlp.extract.en.money import get_money, get_money_annotations

    text = "The Supplier shall pay £1.5 million within 30 days."
    list(get_money(text))
    # [(Decimal('1500000.0'), 'GBP')]

    annotation = next(get_money_annotations(text))
    annotation.coords, annotation.amount, annotation.currency
    # ((23, 35), Decimal('1500000.0'), 'GBP')

3.0 ::

    from lexnext import extract

    text = "The Supplier shall pay £1.5 million within 30 days."
    result = extract(text, locale="en-GB", kinds=["money"])
    money = result.of_kind("money")[0]
    money.start, money.end, money.text
    # (23, 35, '£1.5 million')
    money.value
    # MoneyValue(amount=Decimal('1500000.0'), currency='GBP')

What works differently
----------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Subject
     - 2.x
     - 3.0
   * - Functions
     - One module and up to four functions for each extractor and language
     - ``extract(text, locale=..., kinds=[...])``
   * - Language
     - Chosen by the module, or by a ``locale``.  An empty one means English
     - ``locale`` is required.  In both, an unsupported one raises ``UnsupportedLocaleError``
   * - Results
     - Tuples, dictionaries or annotations, depending on the function
     - Always an ``Extraction`` with ``kind``, ``start``, ``end``, ``text`` and ``value``
   * - Positions
     - ``annotation.coords``
     - ``start`` and ``end``.  ``text[start:end] == extraction.text`` always holds
   * - Values
     - Plain tuples
     - Types such as ``MoneyValue`` and ``DateValue``, with exact decimals
   * - Percentages
     - The number and its fraction
     - ``PercentValue.percent`` is 5.5 for "5.5%", and ``fraction`` is 0.055
   * - Durations
     - Also converted to days
     - Count and unit as written.  A month is not turned into 30 days
   * - Incomplete dates
     - The missing day or year is filled in
     - ``DateValue`` leaves the missing part as ``None``
   * - Unclear values
     - One reading is chosen
     - ``value`` holds one reading and ``alternatives`` the others
   * - Confidence
     - A model score, or none
     - A measured probability, or ``None``
   * - Links
     - None
     - ``result.relations`` connects, for example, a use of a term to its definition
   * - Several documents
     - ``extract_batch(..., executor="process")``
     - ``extract_many(documents, locale=...)``
   * - Saving results
     - ``annotations_to_dataframe`` and your own code
     - ``result.to_json()`` and ``ExtractionResult.from_dict(data, text)``

Which kind replaces which function
----------------------------------

"Built" means that the extractor exists and runs in development, in English unless noted.
"Planned" means that the name is reserved and nothing finds it yet.

.. list-table::
   :header-rows: 1
   :widths: 44 32 24

   * - 2.x function
     - 3.0 kind
     - State
   * - ``get_money``
     - ``money``
     - Built
   * - ``get_percents``
     - ``percent``
     - Built
   * - ``get_ratios``
     - ``ratio``
     - Built
   * - ``get_amounts``, ``get_distances``
     - ``number``, ``distance``
     - Planned
   * - ``get_dates``, ``get_durations``
     - ``date``, ``duration``
     - Planned
   * - ``get_definitions``
     - ``term.definition``
     - Built
   * - ``get_companies``, ``get_parties_as``
     - ``party``, ``organization``
     - ``party`` built
   * - ``get_persons``
     - ``person``
     - Planned
   * - ``get_addresses``, ``get_geoentities``
     - ``address``, ``place``
     - Planned
   * - ``get_conditions``
     - The ``condition`` part of ``obligation``, ``permission`` and ``prohibition``
     - Built
   * - ``get_constraints``
     - ``money.cap`` and ``money.floor`` for money.  No general replacement
     - Built for money
   * - ``get_citations``, ``get_court_citations``
     - ``citation.case``
     - Planned
   * - ``get_acts``, ``get_laws``, ``get_regulations``
     - ``citation.legislation``, ``citation.rule``
     - Planned
   * - ``get_courts``
     - ``citation.court``
     - Planned
   * - ``get_cusip``, ``get_ssns``
     - ``identifier.security``, ``identifier.person``
     - Planned
   * - ``get_copyrights``, ``get_trademarks``, ``get_urls``, ``get_us_phones``
     - None
     - Not decided
   * - ``is_contract``, contract type
     - None
     - Not decided

``supported()`` in 3.0 returns the kinds and languages which are installed.

Errors
------

In 2.x, many functions hide an error and return fewer results.  3.0 raises ``ExtractorError``
when an extractor fails.  With ``on_error="collect"`` it carries on, leaves out that
extractor's results and records the failure in ``result.issues``.

Confidence is ``None`` until it has been measured on labelled documents.  Asking for
``min_confidence`` without it raises ``UncalibratedError``.  Pass
``on_uncalibrated="keep"`` or ``"drop"`` to choose what happens.

Several documents
-----------------

2.x ::

    from lexnlp.extract.batch import extract_batch
    from lexnlp.extract.en.money import get_money_annotations

    if __name__ == "__main__":
        results = extract_batch(get_money_annotations, texts, executor="process")

3.0 ::

    from lexnext import extract_many

    if __name__ == "__main__":
        for result in extract_many(texts, locale="en", kinds=["money"], on_error="collect"):
            print(len(result), result.issues)

Moving step by step
-------------------

1. Upgrade to the last 2.x release first.  Its :ref:`changelog <changes>` lists the results
   which change, and several match 3.0, such as positions which cover the match only.
2. Install 3.0 beside it.
3. For one extractor, run both on a sample of your documents and compare positions and
   values.  Differences are expected, because 3.0 shares no code with 2.x.
4. Replace the calls for that extractor and store the new JSON.  Results saved from 2.x
   cannot be converted, because they do not record what 3.0 needs.
5. Repeat.  Remove 2.x when nothing imports ``lexnlp``.

Licences
--------

3.0 is written from a specification and contains no 2.x code.  LexNLP 2.x stays under the
AGPL, and a program which imports both must still follow the AGPL.
