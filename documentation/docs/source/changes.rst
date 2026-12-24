.. _changes:

=========
Changelog
=========

Unreleased
----------

Before you upgrade
~~~~~~~~~~~~~~~~~~

* Python 3.13 or 3.14 is needed.  2.3.0 also ran on Python 3.9 to 3.12, where this version
  cannot be installed.
* Many results change, mostly because wrong ones are gone.  On 176 English contracts,
  ``get_ssns`` used to report 73 social security numbers, which were postcodes, file numbers
  and loan numbers, and ``get_addresses`` 1,710 addresses, where there are now 175.
* If your code counts results, compares positions or stores them, run both versions on some
  of your documents and compare before you switch.
* Nearly everything is faster.  Amounts, addresses, conditions, constraints and copyrights
  take a small part of the time they took.  Distances, ratios and percentages
  take somewhat longer if you ask for only one of them.  The text is read once if
  you ask for several.

Results that change
~~~~~~~~~~~~~~~~~~~

The same text can give different results from 2.3.0.  Compare them on your own
documents before you upgrade.

Positions

* Positions cover the match only, without surrounding spaces or punctuation.
* Positions of conditions and constraints count from the start of the document,
  not of the sentence, and the text after the cue is filled in.

Dates and durations

* English dates are read by a grammar (``lexnlp.extract.en.date_grammar``) instead
  of ``DateFinder`` and its classifier.  ``DateAnnotation.implied_parts`` names the
  day or year which the text does not state, scores are fixed for each kind of
  mention, a bare "12/21" is no longer a date, and times carry no
  ``tzinfo``.
* English business, working, banking and trading days have the duration type
  ``business day`` instead of ``day``, and count as 7/5 of a calendar day in
  ``duration_days``: "10 business days" is 14 days, not 10.  Public holidays are
  not counted, so this is an estimate: ``DurationAnnotation.has_business_days`` marks it,
  also in sums such as "2 weeks and 3 business days", and ``value_dict`` keeps the
  stated number.
* English points in time, such as "the fifth business day" and "the third
  anniversary", are no longer reported as durations.  Pass
  ``include_positions=True`` to get them; ``DurationAnnotation.is_position`` marks them.
* Dates which recur ("March 31 of each year") or have a blank day are not reported.
* A combined duration ("2 years and 6 months") is reported in days.

Numbers, money and percentages

* Amounts such as ``£1.5m``, ``4 1/4%`` and ``-$45,000`` have the right value, and
  amounts joined by "and" are all found.
* The fraction of a German percentage is a real fraction: 5.5% is 0.055, not 5.5.
* Portuguese "R$ 5 milhões" is 5,000,000, not 5.  Spanish "1.500 euros" is 1,500,
  not 1.5.  Mexico and its neighbours use "1,500.50".
* "One Million Dollars ($1,000,000)" is one result.  If the words and figures disagree,
  both are returned.
* Both ends of a range get the scale and currency: "$5 to $10 million" is 5,000,000 and
  10,000,000.
* "$" follows the currency the document defines, then the country of the locale.  In
  ``es-MX`` it is ``MXN``.
* A bare number near "price" or "cost" is money only next to the word or with two decimals.
* Multiples such as "3.5x" are ratios.
* A number in words is limited to 40 words.
* Numbers no longer depend on the languages installed on the computer.  Without
  ``en_US.UTF-8``, which most containers lack, 2.3.0 silently left out amounts and percentages
  such as 2.5.
* The source text of an amount takes its unit from the words next to it, not from
  elsewhere in the document.

Companies

* A company name is read backwards from its legal form in the source text.  Text in
  capitals, accented names, names over two lines and more legal forms are found, and
  neighbouring companies are separate results.
* The position includes the full stop of "Inc." and "L.P.", and
  ``return_source=True`` returns the name as it stands in the text.

People, addresses and places

* ``get_persons``, ``get_addresses`` and ``get_geopolitical`` use rules and name lists
  that ship with the package, instead of NLTK's chunker and the address classifier, so
  most of their results change.
* "John Smith and Jane Doe" is two people, not one.  A surname alone keeps its title, as
  in "Mr. Doe".
* A town is joined only with its own state or country, and words such as "Agreement" are
  no longer places.  ``window`` has no effect any more.
* Addresses include the postcode and the country.  The old classifier is
  ``get_address_spans_by_classifier``.

Distances and ratios

* ``get_distances`` returns more units: foot, yard, inch, meter, centimeter, millimeter
  and nautical_mile.  Areas and speeds are left out.
* Ranges and docket numbers such as "Months 25 to 36" are not ratios.  "two-for-one"
  splits are.

Courts, laws, marks and identifiers

* ``get_acts`` returns full names ("Americans with Disabilities Act", not "Disabilities
  Act"), and also codes, named laws and initials such as ERISA.
* ``get_regulations`` finds many more kinds of reference, and each section in a list is
  a result of its own.
* "(c)" is a copyright notice only with a year, "All rights reserved" or a company.  It
  used to match the third item of every list.
* Trademarks no longer include neighbouring names, "Section 15(R)" is not one, and
  "(SM)" and ℠ are recognised.
* A bare "Supreme Court" or "Bankruptcy Court" has an empty jurisdiction.  It used to
  get the first one in the table, such as Alabama.  One court is reported once.
* Nine digits without dashes are a social security number only when the text says so.
* Nine digits or characters are a CUSIP only when the text says "CUSIP" nearby.
* A phone number written only with spaces needs a word such as "Tel" nearby or a
  leading 1.
* Numbers which cannot exist are left out: social security numbers that begin with 9, 000
  or 666, and phone numbers such as 212-123-4567, whose middle part begins with 0 or 1.
* More courts are identified, and some court names and jurisdictions change, because the
  longest reference wins.
* With the optional ``lexnlp[citations]`` installed, ``get_citations`` finds citations with
  eyecite, which finds more.  It is as fast as the built-in patterns on contracts and
  about four times slower on court opinions.  Pass
  ``engine="regex"`` to get the same results whether or not it is installed.

Sentences, sections and pages

* ``get_sentence_span`` and the functions built on it now use NUPunkt (MIT, no
  dependencies of its own) for full stops and LexNLP rules for layout.  Clause
  numbers such as ``8.`` stay with their heading, a sentence continues over a
  page break, and Windows line endings work.  The earlier splitter remains as
  ``get_punkt_sentence_span``.  The default sentence backend identity of the
  hierarchy is now ``lexnlp.sentences.get_sentence_span:v2``, so manifests and
  chunk identities change.
* Splitting Spanish text with the English splitter now joins a clause number to its
  clause, where it used to be a sentence of its own.
* In ``lexnlp.nlp.en.segments.sections``, articles rank above sections:
  ``abs_level`` is 3 for articles (was 5) and 4 for sections (was 3).
* Text without page breaks is one page, and text with Windows line endings has
  sections.  Both used to give nothing.
* ``get_titles`` gives the name of the document first, and gives each title once.
* ``get_paragraphs`` and ``get_pages`` read the layout instead of asking a classifier.
  Paragraphs are also found where a text has no blank lines, and pages by page numbers,
  ruled lines and form feeds.  ``get_page_spans`` gives the positions.  The earlier versions
  remain as ``get_model_paragraph_spans`` and ``get_model_pages``, and are used if
  ``window_pre``, ``window_post`` or ``score_threshold`` is given.

Words and tokens

* The newer NLTK splits words at a long dash, so "1—The" is three tokens, not one.  Tokens,
  stems, lemmas and their counts change in such texts.

Definitions, conditions and constraints

* Definitions come in a fixed order.  It used to vary between runs of Python.
* All three return more results, because many more phrases are recognised.

German, Spanish and Portuguese

* A language without rules raises ``UnsupportedLocaleError``.  It used to be read with
  the English rules, which made "5,125%" in a French text 5125 percent.  An empty locale
  still means English.  Court citations have German rules only, so
  ``all_locales.court_citations`` raises it for every other language, where it used to return
  nothing.  Catch the error if you go through a list of languages.
* The region counts: ``de-AT``, ``de-CH``, ``es-MX`` or ``pt-PT`` chooses the courts,
  laws, currency and identifier formats.
* Dates, durations, courts, laws, citations, identifiers and definitions are read by new
  rules, so most of these results change.
* A law reference is one result: "art. 5º, XXXV, da Constituição Federal".
* The position of a definition covers the term without its quotes, and ``name`` has no
  quotes either.  Statements such as "the contract is void" are no longer definitions.
* Business days have the type ``business day`` and are not added to calendar days.
* Ministries and agencies are no longer regulations.  In Spanish,
  ``RegulationsParser(include_authorities=True)`` brings them back.
* A court type alone, such as "BFH" or "Tribunal de Contas", is not a court.
* A Portuguese "quinzena" is 15 days.

Contract models

* ``is_contract`` uses a new bundled model, which reads the start of the text only.
  Blank text is never a contract.
* Contract-type probabilities are calibrated.  The previous default model was so
  unsure of right answers that ``detect_contract_type`` almost never answered on
  full documents.  The default ``min_probability`` moves from 0.15 to 0.4 to
  match the new probabilities.
* The contract-type model has no "NOT A CONTRACT" type any more.  Use
  ``is_contract`` first.
* The contract-type predictor no longer trains a model on first use when the
  released one cannot be loaded.

Changes to calls
~~~~~~~~~~~~~~~~

* The inner methods of ``PtDateParser``, ``ESDateParser``, ``DeCitationParser``,
  ``CourtCitationsParser`` and ``CopyrightEsParser`` changed.
* These modules are gone: ``lexnlp.compat``, which patched older versions of scikit-learn
  and Python, and ``lexnlp.extract.en.date_validation``.
* These functions and classes are gone: ``get_np`` in ``lexnlp.extract.de.amounts``,
  ``setup_de_parser`` in ``lexnlp.extract.de.courts``, ``CopyrightNPExtractor`` in
  ``lexnlp.extract.en.copyright``, and ``CandidateDate`` and ``CandidateOutcome`` in
  ``lexnlp.extract.en.dates``.
* ``AddressAnnotation`` no longer takes ``name``.  The parameter ``l`` of
  ``TypedLineOrPhrase.wrap_line`` is now ``line_or_phrase``.
* ``extract_batch`` and ``extract_batch_async`` take ``executor="process"`` to use
  every processor core.  With threads, the default for ``max_workers`` is 1, not 8,
  because more threads made extraction slower.
* The bundled models load when first used.  Names such as
  ``PAGE_SEGMENTER_MODEL`` refer to a stand-in, so ``isinstance`` checks on them fail.
* ``SENTENCE_SPLITTERS``, ``SENTENCE_SPLITTERS_LOWER_EXCLUDE``, ``NOT_SENTENCES`` and
  ``STRIP_GROUP`` are gone from ``lexnlp.nlp.en.segments.sentences``.
* ``safe_failure`` hides errors but no longer ``KeyboardInterrupt``, ``SystemExit`` or
  a timeout raised as a ``BaseException``.
* gensim is no longer installed with LexNLP.  Saved Doc2Vec models still work, without it
  and on Python 3.14.  Training a new one needs ``lexnlp[doc2vec-training]`` on
  Python 3.13.
* ``lexnlp.extract.common.money_detector`` is gone, and so are module tables and
  patterns such as ``DISTANCE_TOKEN_MAP``, ``DISTANCE_PTN``, ``RATIO_PTN``,
  ``PERCENT_UNIT_MAP`` and ``CURRENCY_TOKEN_MAP``.  To add a unit, call ``add_unit`` from
  ``lexnlp.extract.common.numbers.extractors``.  Currencies and percentage signs cannot
  be changed.
* ``elasticsearch`` is no longer installed with LexNLP, which did not use it.
  ``nupunkt``, ``courts-db``, ``phonenumbers`` and ``python-stdnum`` are new dependencies.  scikit-learn must be older than 1.10, which cannot
  load the bundled models.

Added
~~~~~

* Importing an extractor no longer loads models it may not use.  Importing the English
  dates takes 0.5 seconds instead of 3.3.
* ``lexnlp.extract.ner.gliner_backend`` finds organisations and people with an optional
  small model.  Install it with ``lexnlp[gliner]``.
* Spanish has amounts, money, percentages, ratios, distances, durations, citations, laws,
  trademarks and URLs.  German has identifiers, personal data, ratios, distances,
  trademarks and URLs.  German laws and courts work without loading a dictionary first.
* ``all_locales`` has laws, identifiers, personal data, distances, ratios, trademarks and
  URLs.
* ``measures`` finds areas, volumes, masses and energy in all four languages.  It still
  misses many English volumes.
* ``lexnlp.extract.en.identifiers`` finds identifiers and personal data in
  English text, checks their check digits, and says why each one was accepted.
  ``redact_identifiers`` replaces them with their types.  ``get_pii`` takes
  ``extended=True`` to return the new personal data types.
* ``get_cusip`` finds CINS codes, which begin with a letter.  ``get_ssns`` and
  ``get_us_phones`` accept non-breaking hyphens, and
  ``get_us_phones`` finds a number inside parentheses.
* Identifiers and phone numbers are found in more of the forms that real
  contracts use: an area code before a slash, a code run together with the next
  word, a number whose label follows it on a cover page, and tables of patents
  and trademarks.
* English definition annotations carry the meaning of the term, how it is
  defined, its aliases and its scope.  Condition annotations carry their kind,
  the clause they introduce and the clause they govern.  Constraint annotations
  carry an operator and the limit.  Many more trigger phrases are recognised.
* A new definition model.  ``parser_ml_classifier`` is now a
  ``DefinitionCandidateDetector``: ``load_compressed()`` loads the bundled JSON
  model, annotations have the same shape as those of the rules, and texts over
  127 words no longer fail.  ``definition_model_layered.skops.zip`` is no longer
  bundled.  ``LayeredDefinitionDetector`` still reads models trained by users.
* Conditions and constraints in German, Spanish and Portuguese, in
  ``lexnlp.extract.{de,es,pt}.conditions`` and ``constraints``, with the same
  fields as the English ones.
* German, Spanish and Portuguese definitions are found by a new grammar, which
  reads glossaries, operators such as "significa" and party labels such as
  "nachfolgend", and gives the meaning, kind and aliases.
  The ``make_*_definitions_parser`` functions still give the old results.
* ``scripts/score_clauses.py`` and labelled contract passages in
  ``benchmarks/labels`` measure all of this.
* ``get_person_annotations`` and ``get_place_annotations`` are new.  A place has its
  country, its kind and its use in the contract, such as governing law.  Address
  annotations have street, city, region, postcode and country.
* An experimental lossless English legal-document hierarchy with exact source
  spans, conservative and statute profiles, composable structural, paragraph
  and sentence backends, and realised-tree manifests.  Every character of the
  source is accounted for, and the leaves concatenate back to the input byte
  for byte.
* Deterministic chunking over that hierarchy, in character or explicit
  token-counter mode, with strict budgets, structure-preserving and dense
  container policies, explicit overlap, content-versus-overlap provenance,
  canonical manifests and digest-qualified chunk identities.
* A versioned embedding-payload serialiser for traced headings and table
  headers, with exact caller-tokeniser validation, canonical payload metadata
  identities and typed overflow.
* An opt-in caller-owned Segment Any Text adapter.  It requires a pinned
  backend identity and performs no model import or download of its own.
* ``scripts/segmentation_quality_gate.py`` and
  ``scripts/segmentation_benchmark.py``, which run on a bare interpreter with
  no third-party packages installed.
* Hermetic exact-span, structural, retrieval-plumbing and character/token
  operational regression gates with canonical evidence digests and a dedicated
  statute-profile scaling lane.  These small synthetic fixtures are not
  held-out SOTA evidence; representative legal, layout and multilingual
  evaluation remains a promotion gate.
* Dates given by their distance from another date
  (``lexnlp.extract.en.relative_dates``): "the third anniversary of the Effective
  Date", "within 10 business days after receipt of the invoice".  The date is
  computed if the text says when the anchor is.
* Times of day with their time zones (``lexnlp.extract.en.times``), and
  ``DateAnnotation.time_zone`` for the zone of a dated time.
* Both contract models now ship inside the package, so ``is_contract`` and
  ``detect_contract_type`` work without a download, a training run or gensim.
  ``is_contract(..., scan_whole_document=True)`` also finds a contract that
  starts later in the text.
* ``scripts/contract_benchmark.py`` scores the contract models on contracts,
  court opinions and government notices they were not trained on.  CI fails when
  a score drops below its limit.  Only labels, links and checksums are stored.
* ``detect_contract_type`` answers "OTHER CONTRACT" when a contract fits none of
  the types the model knows.  The model also knows more types, including UK
  tenancies, grants, frameworks and data sharing agreements.
* ``scripts/train_bundled_contract_models.py`` rebuilds the bundled models from
  openly licensed documents.  ``data/CREDITS.md`` beside the models lists them.
* ``lexnlp.nlp.en.segments.outline``: ``get_outline`` finds the clauses of a contract,
  their headings and how they nest, and the title, table of contents, signature blocks and
  attached schedules.  It reads the numbering as a sequence, so it also works where many
  clauses share one line.  ``segment_document(..., structure_profile="contract")`` builds
  the lossless hierarchy from it.

Security
~~~~~~~~

* Minimum versions of ``lxml``, ``requests``, ``skops`` and ``pyarrow`` rise past known
  vulnerabilities.  The one in ``skops`` let a model file run code when it was loaded.
* Acts, trademarks, URLs, companies, copyrights, section titles, German court citations and
  numbers in words no longer take quadratic time on repetitive text.
* Splitting paragraphs takes linear time.  32,000 characters on one line took 26 seconds.
* Sentence splitting takes linear time.  32 KB of widely spaced text took
  several seconds.
* Model downloads are verified against a reviewed manifest of SHA256 digests
  shipped in the package.  Previously the only integrity check was an optional
  ``Content-MD5`` response header, supplied by the same server as the bytes it
  attested to.  Repository and asset URLs must be HTTPS, the asset host must
  match the manifest repository, release tags are validated as safe relative
  catalog paths so a tag cannot escape the catalog directory or traverse a
  symlink, and the install is atomic.  A tag absent from the manifest is
  refused before any network request.
* ``nltk`` moves to ``>=3.10.4``, clearing 35 known vulnerabilities in the
  previously pinned line.  ``click``, ``pygments`` and ``soupsieve`` move with
  it, clearing three more.
* Catastrophic backtracking is gone from the condition and constraint
  extractors.  Both wrapped their trigger alternation in wildcard groups, so
  trigger-free text backtracked quadratically: 10,000 characters took 2.1
  seconds in each.  It is now 0.0006 seconds and linear.  This was a
  denial-of-service exposure on attacker-supplied document text.

Fixed
~~~~~

* ``get_parties_as`` and ``get_address_annotations`` raised on every text in which they
  found something.
* German dates through ``all_locales``, and Spanish ``get_date_list`` without a locale, raised
  ``TypeError`` on every text.
* Places found with a dictionary had shifted positions after straight quotes.
* German, Spanish and Portuguese dates and German court citations could mix up
  documents when several threads ran at once.
* Finding trademarks or noun phrases changed NLTK's own tokenizer for the whole program,
  so that later calls missed names.
* "The 2010 calendar year" is not 2010 years, prices and dates in front of a unit are
  not its number, and "two London Banking Days" is found.
* Both dates of "9/28/12-10/31/12" and "13-14 April 2016" are found.
* "The first four weeks" are four weeks, not five, and
  "April 1, 2020 Six months" is not 2026 months.
* Spanish and Portuguese periods and clock times ("5 dias", "13d-3", "10:30") are no
  longer reported as dates counted from the current day.
* German, Spanish and Portuguese dates start at the day, not at the preposition in front
  of it, and pieces of Brazilian case numbers are not dates.
* The multi-locale date dispatcher was unusable outside English.  It passed
  five positional arguments to parsers that accept three, so German, Spanish
  and Portuguese raised ``TypeError`` on every call.
* German amounts silently lost precision.  The English and German routines take
  their parameters in different orders, and positional dispatch handed German
  ``extended_sources=True`` as ``float_digits``, rounding to one decimal place
  instead of four.
* Court citations recorded no language when the caller did not name one.
* The layered definition detector could not load its own artifact: the asset
  pipeline ships a skops archive while the loader and its tests still pointed
  at the retired pickle.
* A clock-time guard in Portuguese ratios could be evaded by backtracking, so
  "10:30 a.m." was extracted as the ratio 10/3.
* ``SectionSegmentizerTrainManager.train_logistic_regression`` asked the
  ``lbfgs`` solver for an ``l1`` penalty, which it does not support, so the
  method raised on every call and could never return a model.
* The test suite no longer writes debug output into the tracked ``test_data``
  tree, which left the working copy dirty after every run.
* Portuguese was unreachable through the locale dispatchers.  ``lexnlp.extract.pt``
  ships native money, percent, amount, duration and citation extractors, but the
  matching ``all_locales`` dispatchers registered only ``en`` and ``de``, so
  ``"pt"`` and ``"pt-BR"`` fell through to the English routine.  Brazilian reais
  were reported as US dollars -- ``R$ 1.500.000,00`` came back with currency
  ``USD`` -- and Portuguese durations were not extracted at all.  The
  dispatchers now resolve the effective language before branching on calling
  convention, so an unregistered locale can no longer take a branch that does
  not match the routine it selected.
* Courts whose name began with the dictionary keyword were silently discarded.
  ``UniversalCourtsParser`` guarded on the keyword with
  ``pattern.search(text, re.IGNORECASE)``, but the second positional parameter
  of ``re.Pattern.search`` is ``pos``, not ``flags``.  ``re.IGNORECASE`` is
  ``2``, so every scan started at offset 2.  Spanish court extraction was
  effectively dead -- all 17 entries in ``es_courts.csv`` begin with
  ``Tribunal`` -- and Portuguese lost ``Tribunal Superior do Trabalho`` while
  ``Supremo Tribunal Federal`` kept working.  Affected ``de``, ``en``, ``es``
  and ``pt`` alike.

Infrastructure
~~~~~~~~~~~~~~

* Dependency upper bounds, so a breaking major release downstream cannot
  silently break installs.  Python support remains ``>=3.13,<3.15``.
* CI feeds every extractor damaged and repetitive text, and fails on an error or a
  slowdown.
* CI installs the package on Linux, macOS and Windows with Python 3.13 and 3.14, and
  extracts real text with it.  GitHub Actions are pinned to exact commits.
* Three CI jobs: a documentation build with warnings fatal, a ``pip-audit``
  supply-chain audit over the exported runtime lock, and the segmentation
  quality and performance gate.
* ``ci/check_dist_contents.py`` gains sdist and wheel parity checking,
  duplicate-member and forbidden-member detection.
* The documentation build is warning-clean under ``-W``; it previously emitted
  181 warnings.  ``sphinx.ext.napoleon`` and ``sphinx.ext.todo`` are enabled,
  and ``docs`` and ``audit`` extras declare the dependencies the build and the
  audit actually need.
* Retired ``.travis.yml`` and replaced the broken ``readthedocs.yml``, which
  pinned Python 3.8 and installed from a requirements file that no longer
  exists, with ``.readthedocs.yaml``.
* A ``dependabot.yml`` covering both the ``uv`` and ``github-actions``
  ecosystems.
* ``documentation/PR31_AUDIT.md`` records a measured regression audit of this
  branch against ``master``: a differential probe over 307 public extraction
  callables and a 32-text multilingual corpus, plus a full public-symbol diff
  across all 247 modules.  No feature was lost and no behaviour regressed; the
  only difference from ``master`` is the Portuguese ratio repair.  It also
  corrects an earlier artifact claim of "30 pickle, 0 skops": the real figure
  is 10 skops -- every bundled scikit-learn model -- and 20 pickles that hold
  pure lookup data with no class or reduction opcodes in them.
* ``documentation/LANGUAGE_PARITY_EN_ES_PT.md`` compares English, Spanish and
  Brazilian Portuguese capability by capability, with detection rates measured
  against ``faker``'s locale identifier shapes, and sets out a tiered route to
  parity.  Portuguese and English both reach 15 of 15 comparable capabilities;
  Spanish reached 6 when it was written, before most of its extractors were added.

Known limitations
~~~~~~~~~~~~~~~~~

* The paragraph feature window clamps its forward edge by subtracting the
  window size rather than the line position.  The arithmetic is wrong, but the
  bundled paragraph segmenter was trained on vectors produced by it, so
  correcting it without retraining makes the model stop splitting on blank
  lines.  The behaviour is pinned by characterisation tests until the model can
  be retrained and re-exported in the same change.
* The clause and list patterns in the new hierarchy recognise ``1.``, ``1.2``,
  ``A.1``, ``(a)``, ``(i)``, ``1)`` and bullets, but not bare ``a.`` / ``i.``
  or ``Article I``, so outlines using those markers are not detected.
* German and Portuguese definitions miss many terms.
* Lists of German, Spanish and Portuguese courts, journals and law titles were not all
  checked against an official source.  Neither were some identifier formats.
* Not read: dates without a year, the lower figure of "de 3 a 5 años", and masked CPF numbers.
* The English rules find few UK statutes and courts.

2.3.0 - November 30, 2022
-------------------------
 * Updated Python version and upgraded all dependencies.
 * Started using pipenv

2.2.1.0 - August 10, 2022
-------------------------
 * Improved LexNLP handling for companies for the "EN" locale.
 * Unified API pattern for sentence and paragraph segmentation.

2.2.0 - July 7, 2022
--------------------
 * Improved LexNLP handling for dates, durations and persons for the all locales.
 * Added parameterizable contract classifiers.
 * Improved LexNLP handling for ML models.
 * Updated python requirements and tests, retrained ML models to use gensim-4.

2.1.0 - September 16, 2021
--------------------------
 * Improved LexNLP handling for companies for the "EN" locale.
 * Improved LexNLP handling for dates for all locales and dates parser accuracy for the "DE" locale.

2.0.0 - May 10, 2021
--------------------
 * Tune extracting facts from text for different locales.
 * Updated regex patterns and tests for "DE" amount parser.
 * Added support for delimiter inference in "EN" and "DE" amount parsers.

1.8.0 - December 2, 2020
------------------------
 * Improved LexNLP handling for definitions for the "EN" locale.
 * Implemented rating OCR quality in texts.
 * Migrated numeric data in parsers results to decimal format to avoid losing fraction digits.

1.7.0 - August 27, 2020
-----------------------
 * Improved LexNLP handling for dates for the "EN" locale.
 * Implemented lists of exceptions for entity extractors.
 * Implemented strongly typed response for entity extractors.
 * Updated third-party python requirements.

1.6.0 - May 27, 2020
--------------------
 * Update psutil package version from 5.4.0 to 5.6.6.

1.4.0 - December 20, 2019
-------------------------
 * Improved accuracy of locating and converting date phrases into typed format.
 * Introduced new text vectorizing and classifying models.
 * Implemented ML-based definitions locator.

1.3.0 - November 1, 2019
------------------------
 * Made massive improvements to EN definitions and companies parsers.
 * Updated EN dates parser to catch more date formats.
 * Made company parsing strongly typed

0.2.7 - August 1, 2019
----------------------
 * Standardized LexNLP methods response to return a generator of Annotation objects or a generator of dictionaries (tuples)
 * Improved LexNLP handling for definitions for the "EN" locale.
 * Improved LexNLP handling for companies for the "EN" locale.
 * Improved sentence splitting logic.
 * Improved LexNLP unit test coverage.
 * Updated python requirements in python-requirements*.txt.
 * Dropped support for python 3.4 and 3.5.

0.2.6 - Jun 12, 2019
--------------------
 * Improved LexNLP handling for dates for all locales.
 * Improved LexNLP handling for currencies for "EN" locale.
 * Updated documentation for ReadTheDocs.
 * Improved LexNLP unit test coverage.

0.2.5 - Mar 1, 2019
-------------------
 * Improved LexNLP handling for courts for "DE" and "ES" locales.
 * Improved LexNLP handling for dates for "ES" locale.
 * Improved LexNLP handling for amounts, acts, regulations and definitions for "EN" locale.
 * Added CUSIP parser for "EN" locale.
 * Improved LexNLP unit test coverage.

0.2.4 - Feb 1, 2019
-------------------
 * Added universal courts parser, configured LexNLP handling for courts for "DE" locale.
 * Added universal dates parser, configured LexNLP handling for dates for "DE" and "ES" locales.
 * Added definitions, citations and dates parsers for "DE" locale.
 * Added amounts, percents and durations parsers for "DE" locale.
 * Added geo entities parser for "DE" locale.
 * Added courts and definitions parsers for "ES" locale.
 * Added acts parser for "EN" locale.
 * Improved LexNLP unit test coverage.

0.2.3 - Jan 10, 2019
--------------------
 * Updated python requirements.
 * Improved LexNLP handling for definitions and paragraphs.
 * Improved LexNLP unit test coverage.

0.2.2 - Sep 30, 2018
--------------------
 * Improved LexNLP handling for different date formats.
 * Improved LexNLP handling for titles.
 * Improved LexNLP unit test coverage.

0.2.1 - Aug 24, 2018
--------------------
 * Updated python requirements.
 * Improved LexNLP handling for amounts.
 * Optimized processing of sentences and titles.
 * Improved LexNLP unit test coverage.

0.2.0 - Aug 1, 2018
-------------------
 * Improved LexNLP handling for addresses and sentences.
 * Improved LexNLP unit test coverage.

0.1.9 - Jul 1, 2018
-------------------
 * Improved handling of TOC during sentence processing.
 * Added contracts locator to LexNLP.
 * Improved LexNLP handling for citations, titles and definitions.
 * Improved LexNLP unit test coverage.

0.1.8 - May 1, 2018
-------------------
 * Improved LexNLP handling for addresses and currencies.
 * Improved LexNLP unit test coverage.

0.1.7 - Apr 1, 2018
-------------------
 * Improved LexNLP handling for companies, organizations and dates.
 * Implemented generating train/test dataset for addresses.
 * Exclude common false positives for persons parser.

0.1.6 - Mar 1, 2018
-------------------
 * Improved LexNLP unit test coverage.

0.1.5 - Feb 1, 2018
-------------------
 * Improved LexNLP unit test coverage.

0.1.4 - Jan 1, 2018
-------------------
 * Improved LexNLP unit test coverage.
 * Implemented method to get sentence ranges in addition to sentence texts.

0.1.3 - Dec 1, 2017
-------------------
 * Improved LexNLP unit test coverage.

0.1.2 - Nov 1, 2017
-------------------
 * Implemented LexNLP title locator.
 * Implemented additional LexNLP transforms for skipgrams and n-grams.
 * Improved LexNLP handling for parties with abbreviations and other cases.
 * Improved LexNLP handling for amounts with mixed alpha and numeric characters.
 * Improved LexNLP unit test coverage.

0.1.1 - Oct 1, 2017
-------------------
 * Improve unit test framework handling for language and locales.
 * Implemented method and input-level CPU and memory benchmarking for unit tests.
 * Migrated all unit tests to 60 separate CSV files.
 * Added over 1,000 new unit tests for most LexNLP methods.
 * Reduced memory usage for paragraph and section segmenters.
 * Improved handling of brackets and parentheses within noun phrases.
 * Added URL locator to LexNLP.
 * Added trademark locator to LexNLP.
 * Added copyright locator to LexNLP.
 * Improved default Punkt sentence boundary detection.
 * Added custom sentence boundary training methods.
 * Improved handling of multilingual text, especially around geopolitical entities.
 * Improved default handling of party names with non-standard characters.
 * Enhanced metadata related to party type in LexNLP.
 * Improved continuous integration for public repositories.

0.1.0 - Sep 1, 2017
-------------------
 * Refactored and integrate core extraction into separate LexNLP package.
 * Released nearly 200 unit tests with over 500 real-world test cases in LexNLP.
 * Improved definition, date, and financial amount locators for corner cases.
 * Integrated PII locator for phone numbers, SSNs, and names from LexNLP.
 * Integrated ratio locator from LexNLP.
 * Integrated percent locator from LexNLP.
 * Integrated regulatory locator from LexNLP.
 * Integrated distance locator from LexNLP.
 * Integrated case citation locator from LexNLP.
 * Improved geopolitical locator to allow non-master-data entity location.
 * Improved party locator to allow configuration and better handle corner cases

