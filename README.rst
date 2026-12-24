|CI| |Python| |Docs|

LexNLP by LexPredict
====================

Information retrieval and extraction for real, unstructured legal text
----------------------------------------------------------------------

LexNLP is a library for working with real, unstructured legal text,
including contracts, plans, policies, procedures, and other material.

LexNLP provides functionality such as:

-  Segmentation and tokenization, such as

   -  A sentence parser that is aware of common legal abbreviations like
      LLC. or F.3d.
   -  Pre-trained segmentation models for legal concepts such as pages
      or sections.

-  Pre-trained classifiers that tell whether a document is a contract, and which type

-  Broad range of fact extraction, such as:

   -  Monetary amounts, non-monetary amounts, percentages, ratios
   -  Conditional statements and constraints, like "less than" or "later
      than"
   -  Dates and durations
   -  Companies, persons, and places
   -  Courts, regulations, and citations

-  Extractors for English, German, Spanish, and Portuguese. English has
   the most.
-  Lossless document segmentation: a hierarchy whose leaves concatenate
   back to the source character for character, with deterministic chunking
   and embedding payloads
-  Classifiers that tell whether a document is a contract, and of which
   type
-  Tools for building new clustering and classification methods

.. figure:: https://s3.amazonaws.com/lexpredict.com-marketing/graphics/lexpredict_lexnlp_logo_horizontal_1.png
   :alt: Logo

Installing
----------

LexNLP needs Python 3.13 or 3.14.

.. code:: bash

   pip install lexnlp

Many extractors use NLTK data, which is not part of the package. Download
it once:

.. code:: bash

   python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng maxent_ne_chunker_tab words wordnet

The extractors need nothing else. For some features there are optional
extras:

==============  ============================  ====================================================================
Extra           Installs                      Used for
==============  ============================  ====================================================================
``[arrow]``     ``pyarrow>=17``               ``read_csv_arrow`` and data frames with PyArrow types
``[gliner]``    ``gliner2[local]>=2.2,<3``    ``lexnlp.extract.ner.gliner_backend``. Also installs PyTorch
``[hub]``       ``huggingface_hub>=0.25``     ``lexnlp.ml.catalog.hub``, downloads from the Hugging Face Hub
``[ner]``       ``spacy>=3.7``                The spaCy backend of ``lexnlp.extract.ner``
``[tika]``      ``tika>=2.6.0``               The Apache Tika client. LexNLP itself does not call it
``[stanford]``  nothing                       Kept for compatibility. Stanford NLP has to be downloaded separately
==============  ============================  ====================================================================

Install them with, for example, ``pip install "lexnlp[ner,arrow]"``. The
extras ``[audit]``, ``[dev]``, ``[docs]`` and ``[test]`` are for work on
LexNLP itself.

A first example
---------------

.. code:: python

   >>> from lexnlp.extract.en.dates import get_dates_list
   >>> from lexnlp.extract.en.durations import get_duration_list
   >>> from lexnlp.extract.en.entities.nltk_maxent import get_companies
   >>> from lexnlp.extract.en.money import get_money_annotations, get_money_list
   >>> text = (
   ...     "This Agreement is made on March 15, 2024 between Acme Corp. and Globex LLC. "
   ...     "Globex LLC shall pay $1,500,000 within thirty (30) days."
   ... )
   >>> list(get_companies(text))
   [('Acme', 'Corp'), ('Globex', 'LLC'), ('Globex', 'LLC')]
   >>> get_dates_list(text)
   [datetime.date(2024, 3, 15)]
   >>> get_money_list(text)
   [(Decimal('1500000.0'), 'USD')]
   >>> get_duration_list(text)
   [('day', Decimal('30.0'), Decimal('30.0'))]

The ``get_..._annotations`` functions also give the position in the text:

.. code:: python

   >>> [text[slice(*money.coords)] for money in get_money_annotations(text)]
   ['$1,500,000']

What else there is
------------------

Many documents at once
~~~~~~~~~~~~~~~~~~~~~~

``extract_batch`` runs an extractor on many documents and returns one
result for each. With ``executor="process"`` it uses several CPU cores. The
default is one background thread.

.. code:: python

   from lexnlp.extract.batch import extract_batch
   from lexnlp.extract.en.money import get_money_annotations

   if __name__ == "__main__":  # needed because this starts new processes
       documents = ["The price is $500.", "The fee is EUR 20."]
       for result in extract_batch(get_money_annotations, documents, executor="process"):
           print(result.index, result.annotations, result.error)

Starting the processes takes a few seconds, so this helps only when the
work takes longer than that.

Names without a legal form
~~~~~~~~~~~~~~~~~~~~~~~~~~

``get_companies`` starts from a legal form such as "Inc." or "GmbH".
``lexnlp.extract.ner`` looks for people, organisations and places with a
statistical model:

.. code:: python

   from lexnlp.extract.ner import augment_rule_matches, extract_entities

   text = "The contract was signed by John Smith in Boston"

   # The default backend is NLTK:
   matches = extract_entities(text)

   # spaCy, if the [ner] extra and the model en_core_web_sm are installed.
   # Otherwise this uses NLTK too:
   matches = extract_entities(text, prefer_spacy=True)

   # Leave out what overlaps by half or more with spans you already have:
   merged = augment_rule_matches([(27, 37, "PERSON")], matches)

Contract classifiers
~~~~~~~~~~~~~~~~~~~~

The models come with LexNLP:

.. code:: python

   from lexnlp.extract.en.contracts.predictors import ProbabilityPredictorIsContract

   ProbabilityPredictorIsContract().is_contract("This Agreement is made between ...")

.. FEATURE-CATALOG-START (generated by scripts/generate_feature_catalog.py)

More examples
-------------

Each call is followed by what it returns. A long result is cut and ends in ``…``.

**Numbers, money and quantities**

.. code:: python

   >>> from lexnlp.extract.en.amounts import get_amounts, get_amount_list, get_amount_annotation_list
   >>> from lexnlp.extract.en.money import get_money_list, get_money_annotation_list
   >>> from lexnlp.extract.en.percents import get_percent_list
   >>> from lexnlp.extract.en.ratios import get_ratio_list
   >>> from lexnlp.extract.en.distances import get_distance_list
   >>> from lexnlp.extract.en.durations import get_duration_list
   >>> list(get_amounts("ten thousand dollars"))
   [Decimal('10000.0')]
   >>> get_amount_list("They ordered 2,500 units and 3.5 tons")
   [Decimal('2500.0'), Decimal('3.5')]
   >>> list(get_amounts("one hundred twenty-three"))
   [Decimal('123.0')]
   >>> list(get_amounts("a dozen widgets"))
   [Decimal('12.0')]
   >>> get_amount_list("one quarter of the shares")
   [Decimal('0.25')]
   >>> get_money_list("The price is $1,500,000.00")
   [(Decimal('1500000.00'), 'USD')]
   >>> get_money_list("EUR 250,000 payable in arrears")
   [(Decimal('250000.0'), 'EUR')]
   >>> get_money_list("fifty thousand dollars")
   [(Decimal('50000.0'), 'USD')]
   >>> get_percent_list("an increase of 7.5%")
   [('%', Decimal('7.5'), Decimal('0.075'))]
   >>> get_percent_list("twenty percent of net revenue")
   [('percent', Decimal('20.0'), Decimal('0.2'))]
   >>> get_ratio_list("a debt-to-equity ratio of 3:1")
   [(Decimal('3.0'), Decimal('1.0'), Decimal('3.0'))]
   >>> get_distance_list("within 50 miles of the premises")
   [(Decimal('50.0'), 'mile')]
   >>> get_distance_list("a 2.5 kilometer exclusion zone")
   [(Decimal('2.5'), 'kilometer')]
   >>> get_duration_list("for a term of thirty (30) days")
   [('day', Decimal('30.0'), Decimal('30.0'))]
   >>> get_duration_list("a period of 5 years and 6 months")
   [('day', Decimal('2005.0'), Decimal('2005.0'))]
   >>> get_duration_list("48 hours written notice")
   [('hour', Decimal('48.0'), Decimal('2.0'))]
   >>> len(get_amount_annotation_list("5 tons, 3 units, 12 boxes"))
   3
   >>> get_money_annotation_list("$99.95")[0].amount
   Decimal('99.95')
   >>> get_money_annotation_list("$99.95")[0].currency
   'USD'

**Dates**

.. code:: python

   >>> from lexnlp.extract.en.dates import get_dates_list, get_raw_date_list
   >>> from lexnlp.extract.en.times import get_time_list
   >>> from lexnlp.extract.en.relative_dates import get_relative_date_annotation_list
   >>> from lexnlp.extract.all_locales.dates import get_date_annotations as get_date_annotations_locale
   >>> get_dates_list("Effective as of January 1, 2020")
   [datetime.date(2020, 1, 1)]
   >>> get_dates_list("dated 03/15/2019 and 2021-06-30")
   [datetime.date(2019, 3, 15), datetime.date(2021, 6, 30)]
   >>> get_dates_list("on the 15th day of March, 2022")
   [datetime.date(2022, 3, 15)]
   >>> get_time_list("no later than 5:00 p.m., New York City time")
   [(datetime.time(17, 0), 'America/New_York')]
   >>> [(a.offset, a.direction, a.anchor_text) for a in get_relative_date_annotation_list("the third anniversary of the Effective Date")]
   [({'year': 3}, 'after', 'the Effective Date')]
   >>> get_raw_date_list("signed February 2, 2018")
   [datetime.date(2018, 2, 2)]
   >>> get_dates_list("Section 1.1 of Article 12.31 governs")  # section numbers are not dates
   []
   >>> [a.date for a in get_date_annotations_locale("es", "1 de enero de 2020")]
   [datetime.datetime(2020, 1, 1, 0, 0)]
   >>> [a.date for a in get_date_annotations_locale("de", "1. Januar 2020")]
   [datetime.datetime(2020, 1, 1, 0, 0)]

**Definitions and drafting constructs**

.. code:: python

   >>> from lexnlp.extract.en.definitions import get_definitions, get_definitions_explicit
   >>> from lexnlp.extract.en.conditions import get_condition_list
   >>> from lexnlp.extract.en.constraints import get_constraint_list
   >>> list(get_definitions('"Agreement" means this contract.'))
   ['Agreement']
   >>> list(get_definitions('The term "Buyer" shall mean Acme Corp.'))
   ['Buyer']
   >>> list(get_definitions_explicit('"Losses" is defined in Section 8.'))
   [('Losses', '"Losses" is defined in Section 8.', (1, 7))]
   >>> get_condition_list("Buyer may terminate if Seller defaults")
   [('if', 'Buyer may terminate', 'Seller defaults')]
   >>> get_condition_list("Seller may cancel unless Buyer pays")
   [('unless', 'Seller may cancel', 'Buyer pays')]
   >>> get_constraint_list("no later than 30 days after closing")
   [('no later than', '', '30 days'), ('after', '30 days', 'closing')]
   >>> get_constraint_list("an amount not less than $10,000")
   [('not less than', 'an amount', '$10,000')]

**Citations, courts and regulations**

.. code:: python

   >>> from lexnlp.extract.en.citations import get_citation_list
   >>> from lexnlp.extract.en.regulations import get_regulation_list
   >>> from lexnlp.extract.en.acts import get_act_list
   >>> get_citation_list("see Bush v. Gore, 531 U.S. 98 (2000)")
   [(531, 'U.S.', 'United States Supreme Court Reports', 98, None, None, 2000)]
   >>> get_citation_list("reported at 347 F.3d 672")
   [(347, 'F.3d', 'Federal Reporter', 672, None, None, None)]
   >>> get_regulation_list("pursuant to 17 CFR 240.10b-5")
   [('Code of Federal Regulations', '17 CFR 240.10b-5')]
   >>> get_regulation_list("under 15 U.S.C. 78j")
   [('United States Code', '15 USC 78j')]
   >>> get_act_list("the Securities Exchange Act of 1934")
   [{'location_start': 4, 'location_end': 35, 'act_name': 'Securities Exchange Act', 'section': ''…
   >>> get_act_list("the Sarbanes-Oxley Act of 2002")
   [{'location_start': 4, 'location_end': 30, 'act_name': 'Sarbanes-Oxley Act', 'section': '', 'ye…

**Identifiers and intellectual property**

.. code:: python

   >>> from lexnlp.extract.en.copyright import get_copyright_list
   >>> from lexnlp.extract.en.cusip import get_cusip_list, is_cusip_valid
   >>> from lexnlp.extract.en.trademarks import get_trademark_list
   >>> from lexnlp.extract.en.urls import get_url_list
   >>> get_cusip_list("CUSIP No. 037833100")
   [{'location_start': 10, 'location_end': 19, 'text': '037833100', 'issuer_id': '037833', 'issue_…
   >>> is_cusip_valid("037833100")
   True
   >>> is_cusip_valid("037833101")
   False
   >>> get_trademark_list("LexNLP(TM) and ContraxSuite(R)")
   ['LexNLP (TM)', 'ContraxSuite (R)']
   >>> get_copyright_list("Copyright (C) 2020 Acme Corp")
   [('(C)', '2020', 'Acme Corp')]
   >>> get_url_list("see https://example.com/terms for details")
   ['https://example.com/terms']

**Personally identifiable information**

.. code:: python

   >>> from lexnlp.extract.en.pii import get_ssn_list, get_us_phone_list, get_pii
   >>> get_ssn_list("SSN 123-45-6789 on file")
   ['123-45-6789']
   >>> get_us_phone_list("call (212) 555-0100")
   ['(212) 555-0100']
   >>> list(get_pii("SSN 123-45-6789, tel 212-555-0100"))
   [('ssn', '123-45-6789'), ('us_phone', '(212) 555-0100')]

**Entities**

.. code:: python

   >>> from lexnlp.extract.en.entities.nltk_maxent import get_companies, get_persons, get_geopolitical
   >>> from lexnlp.extract.ner import extract_entities
   >>> list(get_companies("Acme Corp. and Globex LLC entered into"))
   [('Acme', 'Corp'), ('Globex', 'LLC')]
   >>> list(get_persons("executed by John Smith and Jane Doe"))
   ['John Smith', 'Jane Doe']
   >>> list(get_geopolitical("incorporated in Delaware, United States"))
   ['Delaware, United States']
   >>> [(m.text, m.label) for m in extract_entities("The contract was signed by John Smith in Boston")]
   [('John Smith', 'PERSON'), ('Boston', 'GPE')]

**Tokens, stems and parts of speech**

.. code:: python

   >>> from lexnlp.nlp.en.tokens import (
   ...     get_token_list,
   ...     get_stem_list,
   ...     get_lemma_list,
   ...     get_nouns,
   ...     get_verbs,
   ...     get_adjectives,
   ...     get_adverbs,
   ... )
   >>> get_token_list("The Buyer shall promptly pay all invoices")
   ['The', 'Buyer', 'shall', 'promptly', 'pay', 'all', 'invoices']
   >>> get_token_list("The Buyer shall pay", lowercase=True)
   ['the', 'buyer', 'shall', 'pay']
   >>> get_stem_list("The Buyer shall promptly pay all invoices")
   ['the', 'buyer', 'shall', 'prompt', 'pay', 'all', 'invoic']
   >>> get_lemma_list("The parties are executing these agreements")
   ['The', 'party', 'be', 'execute', 'these', 'agreement']
   >>> list(get_nouns("The Buyer shall promptly pay all invoices"))
   ['Buyer', 'invoices']
   >>> list(get_verbs("The Buyer shall promptly pay all invoices"))
   ['pay']
   >>> list(get_adjectives("a material adverse change occurred"))
   ['material', 'adverse']
   >>> list(get_adverbs("Buyer shall promptly and fully pay"))
   ['promptly', 'fully']

**Distributions and n-grams**

.. code:: python

   >>> from lexnlp.nlp.en.transforms.tokens import (
   ...     get_token_distribution,
   ...     get_stem_distribution,
   ...     get_bigram_distribution,
   ...     get_trigram_distribution,
   ... )
   >>> from lexnlp.nlp.en.transforms.characters import (
   ...     get_character_distribution,
   ...     get_character_ngram_distribution,
   ... )
   >>> sorted(get_token_distribution("pay pay now").items())
   [('now', 1), ('pay', 2)]
   >>> sorted(get_stem_distribution("paying payments").items())
   [('pay', 1), ('payment', 1)]
   >>> sorted(get_bigram_distribution("buyer shall pay").items())[:2]
   [(('buyer', 'shall'), 1), (('shall', 'pay'), 1)]
   >>> sorted(get_trigram_distribution("the buyer shall pay").items())[:1]
   [(('buyer', 'shall', 'pay'), 1)]
   >>> sorted(get_character_distribution("abcabc").items())
   [('a', 2), ('b', 2), ('c', 2)]
   >>> sorted(get_character_ngram_distribution("abcabc", n=2).items())[:2]
   [(('a', 'b'), 2), (('b', 'c'), 2)]

**Segmentation**

.. code:: python

   >>> from lexnlp.nlp.en.segments.sentences import (
   ...     get_sentence_list,
   ...     get_sentence_span_list,
   ...     normalize_text,
   ... )
   >>> from lexnlp.nlp.en.segments.paragraphs import get_paragraph_list, splitlines_with_spans
   >>> from lexnlp.nlp.en.segments.outline import get_clauses
   >>> from lexnlp.nlp.en.segments.pages import get_pages
   >>> CONTRACT = ("ARTICLE 1. DEFINITIONS\n\n"
   ...             "1.1 \"Agreement\" means this Master Services Agreement.\n\n"
   ...             "1.2 The term \"Effective Date\" shall mean January 1, 2020.\n\n"
   ...             "ARTICLE 2. PAYMENT\n\n"
   ...             "2.1 Buyer shall pay $1,500,000.00 within thirty (30) days.\n")
   >>> get_sentence_list("Buyer shall pay. Seller shall deliver.")
   ['Buyer shall pay.', 'Seller shall deliver.']
   >>> get_sentence_list("The case is reported at 347 F.3d 672 (9th Cir. 2003). Acme Corp. appealed.")
   ['The case is reported at 347 F.3d 672 (9th Cir. 2003).', 'Acme Corp. appealed.']
   >>> get_sentence_span_list("Buyer pays. Seller ships.")
   [(0, 11, 'Buyer pays.'), (12, 25, 'Seller ships.')]
   >>> get_paragraph_list("One para.\n\nTwo para.")
   ['One para.\n\n', 'Two para.']
   >>> splitlines_with_spans("a\nbb")
   (['a', 'bb'], [(0, 2), (2, 4)])
   >>> [(clause.path, clause.heading) for clause in get_clauses(CONTRACT)]
   [(('1',), 'DEFINITIONS'), (('1', '1.1'), None), (('1', '1.2'), None), (('2',), 'PAYMENT'), (('2…
   >>> len(list(get_pages("A\n\n<PAGE>\n\nB")))
   2
   >>> normalize_text("The   Buyer  shall  pay")
   'The Buyer shall pay'

**Lossless document hierarchy**

.. code:: python

   >>> from lexnlp.nlp.en.segments.hierarchy import (
   ...     segment_document,
   ...     iter_document_segments,
   ...     SegmentKind,
   ...     StructureProfile,
   ... )
   >>> CONTRACT = ("ARTICLE 1. DEFINITIONS\n\n"
   ...             "1.1 \"Agreement\" means this Master Services Agreement.\n\n"
   ...             "1.2 The term \"Effective Date\" shall mean January 1, 2020.\n\n"
   ...             "ARTICLE 2. PAYMENT\n\n"
   ...             "2.1 Buyer shall pay $1,500,000.00 within thirty (30) days.\n")
   >>> segment_document(CONTRACT).root.kind
   <SegmentKind.DOCUMENT: 'document'>
   >>> "".join(s.text(CONTRACT) for s in segment_document(CONTRACT).leaves()) == CONTRACT
   True
   >>> len(list(segment_document(CONTRACT).segments()))
   21
   >>> sorted({s.kind.value for s in segment_document(CONTRACT).segments()})
   ['clause', 'document', 'paragraph', 'section', 'sentence', 'separator']
   >>> [s.text(CONTRACT)[:22] for s in iter_document_segments(CONTRACT, kind=SegmentKind.SECTION)][:1]
   ['ARTICLE 1. DEFINITIONS']
   >>> len([s for s in segment_document(CONTRACT).segments(SegmentKind.PARAGRAPH)])
   5
   >>> segment_document(CONTRACT).manifest.schema_version
   1
   >>> len(segment_document(CONTRACT).manifest.tree_sha256)
   64
   >>> segment_document(CONTRACT, structure_profile=StructureProfile.STATUTE).root.end
   217
   >>> segment_document("A\xa0\nB").root.end
   4
   >>> max(s.level for s in segment_document(CONTRACT).segments() if s.level is not None)
   2

**HTML contracts**

.. code:: python

   >>> from lexnlp.extract.en.money import get_money_list
   >>> from lexnlp.extract.common.preprocessing.html_cleaner import (
   ...     html_to_text,
   ...     clean_html,
   ...     extract_clauses,
   ... )
   >>> HTML = "<div><p>ARTICLE 1</p><p>Buyer shall pay $500.</p><script>x()</script></div>"
   >>> html_to_text(HTML)
   'ARTICLE 1\nBuyer shall pay $500.'
   >>> html_to_text(HTML, separator=" | ")
   'ARTICLE 1 | Buyer shall pay $500.'
   >>> extract_clauses(HTML)
   ['ARTICLE 1', 'Buyer shall pay $500.']
   >>> "script" in clean_html(HTML)
   False
   >>> get_money_list(html_to_text(HTML))
   [(Decimal('500.0'), 'USD')]

**German (de)**

.. code:: python

   >>> from lexnlp.extract.all_locales.dates import get_date_annotations as get_date_annotations_locale
   >>> from lexnlp.extract.de.amounts import get_amount_list as get_amount_list_de
   >>> from lexnlp.extract.de.percents import get_percent_list as get_percent_list_de
   >>> from lexnlp.extract.de.durations import get_duration_list as get_duration_list_de
   >>> from lexnlp.extract.de.definitions import get_definition_list as get_definition_list_de
   >>> get_amount_list_de("zehntausend")
   [Decimal('10000.0')]
   >>> get_percent_list_de("15 Prozent des Umsatzes")
   [{'location_start': 0, 'location_end': 10, 'source_text': '15 Prozent', 'unit_name': 'prozent',…
   >>> get_duration_list_de("30 Tage")
   [{'location_start': 0, 'location_end': 7, 'source_text': '30 Tage', 'unit_name_local': 'tage', …
   >>> get_definition_list_de('sind Diensteanbieter jede natürliche oder juristische Person')[0]['tags']['Extracted Entity Definition Name']
   'Diensteanbieter'
   >>> get_amount_list_de("1.000,50 Euro")
   [Decimal('1000.50')]
   >>> [a.date for a in get_date_annotations_locale("de", "1. Januar 2020")]
   [datetime.datetime(2020, 1, 1, 0, 0)]

**Spanish (es)**

.. code:: python

   >>> from lexnlp.extract.all_locales.dates import get_date_annotations as get_date_annotations_locale
   >>> from lexnlp.extract.all_locales.amounts import (
   ...     get_amount_annotations as get_amount_annotations_locale,
   ... )
   >>> from lexnlp.extract.es.copyrights import get_copyright_list as get_copyright_list_es
   >>> len(get_copyright_list_es("Derechos de autor \u00a9 2020 Acme Corp"))
   1
   >>> get_copyright_list_es("Copyright 2020 Acme Corp")[0]["tags"]["Extracted Entity Name"]
   'Acme Corp'
   >>> [a.date for a in get_date_annotations_locale("es", "15 de marzo de 2019")]
   [datetime.datetime(2019, 3, 15, 0, 0)]
   >>> [a.value for a in get_amount_annotations_locale("es", "2.000")]
   [Decimal('2000.0')]

**Portuguese (pt-BR)**

.. code:: python

   >>> from lexnlp.extract.all_locales.dates import get_date_annotations as get_date_annotations_locale
   >>> from lexnlp.extract.all_locales.amounts import (
   ...     get_amount_annotations as get_amount_annotations_locale,
   ... )
   >>> from lexnlp.extract.pt.definitions import get_definition_list as get_definition_list_pt
   >>> len(get_definition_list_pt('"Contrato" significa este instrumento.'))
   1
   >>> [a.date for a in get_date_annotations_locale("pt", "1 de janeiro de 2020")]
   [datetime.datetime(2020, 1, 1, 0, 0)]
   >>> [a.value for a in get_amount_annotations_locale("pt", "mil")]
   [Decimal('1000.0000')]

**Locale-dispatching facade**

.. code:: python

   >>> from lexnlp.extract.all_locales.dates import get_date_annotations as get_date_annotations_locale
   >>> from lexnlp.extract.all_locales.durations import (
   ...     get_duration_annotations as get_duration_annotations_locale,
   ... )
   >>> from lexnlp.extract.all_locales.percents import (
   ...     get_percent_annotations as get_percent_annotations_locale,
   ... )
   >>> from lexnlp.extract.all_locales.copyrights import (
   ...     get_copyright_annotations as get_copyright_annotations_locale,
   ... )
   >>> [a.date for a in get_date_annotations_locale("en", "January 1, 2020")]
   [datetime.date(2020, 1, 1)]
   >>> [a.amount for a in get_duration_annotations_locale("en", "30 days")]
   [Decimal('30.0')]
   >>> [a.amount for a in get_percent_annotations_locale("en", "15%")]
   [Decimal('15.0')]
   >>> [a.company for a in get_copyright_annotations_locale("en", "Copyright 2020 Acme Corp")]
   ['Acme Corp']

**Dictionary-driven extraction**

.. code:: python

   >>> import pandas
   >>> from lexnlp.utils.parse_df import get_entity_list
   >>> DF = pandas.DataFrame([{"name": "Acme Corp"}])
   >>> get_entity_list("Acme Corp is a party here", DF, ["name"])
   [{'location_start': 0, 'location_end': 10, 'source': 'Acme Corp'}]

**Model I/O**

.. code:: python

   >>> from lexnlp.ml.model_io import is_skops_path
   >>> from pathlib import Path
   >>> is_skops_path(Path("model.skops"))
   True
   >>> is_skops_path(Path("model.pickle"))
   False

.. FEATURE-CATALOG-END

Links
-----

-  Documentation: https://lexpredict-lexnlp.readthedocs.io/en/latest/
-  Changelog: https://lexpredict-lexnlp.readthedocs.io/en/latest/changes.html
-  Source code: https://github.com/LexPredict/lexpredict-lexnlp
-  ContraxSuite web application:
   https://github.com/LexPredict/lexpredict-contraxsuite
-  ContraxSuite pre-trained models and "knowledge sets":
   https://github.com/LexPredict/lexpredict-legal-dictionary
-  ContraxSuite agreement samples:
   https://github.com/LexPredict/lexpredict-contraxsuite-samples
-  ContraxSuite deployment automation:
   https://github.com/LexPredict/lexpredict-contraxsuite-deploy
-  ContraxSuite: https://contraxsuite.com/
-  LexPredict: https://lexpredict.com/
-  Contact: support@contraxsuite.com

Licensing
---------

LexNLP is available under a dual-licensing model. By default, this
library can be used under AGPLv3 terms as detailed in the repository
LICENSE file; however, organizations can request a release from the AGPL
terms or a non-GPL evaluation license by contacting ContraxSuite Licensing at
<license@contraxsuite.com>.

.. |CI| image:: https://github.com/5pence5/lexpredict-lexnlp_fixed/actions/workflows/ci.yml/badge.svg
   :target: https://github.com/5pence5/lexpredict-lexnlp_fixed/actions/workflows/ci.yml
.. |Python| image:: https://img.shields.io/badge/python-3.13%20%7C%203.14-blue
   :target: https://github.com/5pence5/lexpredict-lexnlp_fixed
.. |Docs| image:: https://readthedocs.org/projects/lexpredict-lexnlp/badge/?version=latest
   :target: https://lexpredict-lexnlp.readthedocs.io/en/latest/
