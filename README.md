[![CI](https://github.com/5pence5/lexpredict-lexnlp_fixed/actions/workflows/ci.yml/badge.svg)](https://github.com/5pence5/lexpredict-lexnlp_fixed/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/python-3.13%20%7C%203.14-blue)](https://github.com/5pence5/lexpredict-lexnlp_fixed) [![Docs](https://readthedocs.org/projects/lexpredict-lexnlp/badge/?version=latest)](https://lexpredict-lexnlp.readthedocs.io/en/latest/)

# LexNLP by LexPredict
## Information retrieval and extraction for real, unstructured legal text
LexNLP is a library for working with real, unstructured legal text, including contracts, plans, policies, procedures,
and other material.
## LexNLP provides functionality such as:
* Segmentation and tokenization, such as
    * A sentence parser that is aware of common legal abbreviations like LLC. or F.3d.
    * Pre-trained segmentation models for legal concepts such as pages or sections.
 * Pre-trained classifiers that tell whether a document is a contract, and which type
* Broad range of fact extraction, such as:
    * Monetary amounts, non-monetary amounts, percentages, ratios
    * Conditional statements and constraints, like "less than" or "later than"
    * Dates and durations
    * Companies, persons, and places
    * Courts, regulations, and citations
* Extractors for English, German, Spanish, and Portuguese. English has the most.
* Lossless document segmentation: a hierarchy whose leaves concatenate back to
  the source character for character, with deterministic chunking and embedding payloads
* Classifiers that tell whether a document is a contract, and of which type
* Tools for building new clustering and classification methods

![Logo](https://s3.amazonaws.com/lexpredict.com-marketing/graphics/lexpredict_lexnlp_logo_horizontal_1.png)

# Information
* ContraxSuite: https://contraxsuite.com/
* LexPredict: https://lexpredict.com/
* Documentation: https://lexpredict-lexnlp.readthedocs.io/en/latest/
* Contact: support@contraxsuite.com

## Structure
* ContraxSuite web application: https://github.com/LexPredict/lexpredict-contraxsuite
* LexNLP library for extraction: https://github.com/LexPredict/lexpredict-lexnlp
* ContraxSuite pre-trained models and "knowledge sets": https://github.com/LexPredict/lexpredict-legal-dictionary
* ContraxSuite agreement samples: https://github.com/LexPredict/lexpredict-contraxsuite-samples
* ContraxSuite deployment automation: https://github.com/LexPredict/lexpredict-contraxsuite-deploy

Please note that ContraxSuite installations generally require trained models or knowledge sets for usage.

## Licensing
LexNLP is available under a dual-licensing model.  By default, this library can be used under AGPLv3 terms as detailed
in the repository LICENSE file; however, organizations can request a release from the AGPL terms or a non-GPL
evaluation license by contacting ContraxSuite Licensing at <license@contraxsuite.com>.

## Installing
LexNLP needs Python 3.13 or 3.14.

```bash
pip install lexnlp
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng maxent_ne_chunker_tab words wordnet
```

The second line downloads the NLTK data that many extractors use. It is needed once.

```python
from lexnlp.extract.en.money import get_money_list

print(get_money_list("The price is $1,500,000.00"))  # [(Decimal('1500000.00'), 'USD')]
```

`README.rst` has more examples.

## Setup for development
This needs [`uv`](https://docs.astral.sh/uv/).

```bash
cd /path/to/LexNLP
uv python install 3.13
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev,test]"
./.venv/bin/python scripts/bootstrap_assets.py --nltk
```

## Optional dependency extras

| Extra | Installs | Used for |
| --- | --- | --- |
| `[arrow]` | `pyarrow>=17` | `read_csv_arrow` and data frames with PyArrow types |
| `[gliner]` | `gliner2[local]>=2.2,<3` | `lexnlp.extract.ner.gliner_backend` (see below). Also installs PyTorch |
| `[hub]` | `huggingface_hub>=0.25` | `lexnlp.ml.catalog.hub`, downloads from the Hugging Face Hub |
| `[ner]` | `spacy>=3.7` | The spaCy backend of `lexnlp.extract.ner` (see below) |
| `[tika]` | `tika>=2.6.0` | The Apache Tika client. LexNLP itself does not call it |
| `[stanford]` | nothing | Kept for compatibility. Stanford NLP has to be downloaded separately, for example with `scripts/bootstrap_assets.py --stanford` |
| `[audit]` | `pip-audit>=2.7` | The dependency audit in CI |
| `[dev]`, `[test]` | `pytest`, `ruff` and others | Work on LexNLP |
| `[docs]` | `sphinx`, `sphinx-rtd-theme` | Building the documentation |

Install one or more with, for example, `pip install "lexnlp[ner,arrow]"`. The extractors need none of them.

## Build system
The project uses Astral's [`uv_build`](https://docs.astral.sh/uv/concepts/build-backend/) backend.

```bash
uv build           # sdist + wheel
uv build --wheel   # wheel only
```

## Lossless segmentation: `lexnlp.nlp.en.segments`

A document hierarchy that accounts for every character of the source. The leaves
concatenate back to the input character for character, and the tree carries exact spans, so
a chunk can always be traced to the text it came from.

```python
from lexnlp.nlp.en.segments import (
    ContainerPolicy,
    StructureProfile,
    chunk_document,
    segment_document,
)

# Parse a document into a hierarchy with exact source spans:
hierarchy = segment_document(text, structure_profile=StructureProfile.CONSERVATIVE)
assert hierarchy.reconstruct() == text          # lossless

for segment in hierarchy.segments():
    print(segment.level, segment.kind.value, segment.label, segment.start, segment.end)

# Chunk it under a strict character budget. This policy keeps sections and clauses apart:
chunks = list(
    chunk_document(
        text,
        max_chars=1000,
        overlap_chars=100,
        container_policy=ContainerPolicy.PRESERVE,
    )
)
for chunk in chunks:
    print(chunk.start, chunk.end, chunk.provenance.section_labels)
```

Chunking also accepts an explicit token counter, so the budget can be enforced
against the caller's own tokeniser rather than a character proxy:

```python
from lexnlp.nlp.en.segments import TokenCounterPolicy, chunk_document

chunks = list(
    chunk_document(
        text,
        max_tokens=512,
        token_counter=my_tokeniser.count,
        token_counter_id="my-tokeniser@1.0",
        token_counter_policy=TokenCounterPolicy.ARBITRARY,
    )
)
```

Sentence boundaries are pluggable. The Segment Any Text adapter is opt-in,
caller-owned, and imports nothing on its own — you construct and pin the model:

```python
from lexnlp.nlp.en.segments import SaTSentenceSegmenter, segment_document

segmenter = SaTSentenceSegmenter(model=my_sat_model, backend_id="sat-3l-sm@1.0")
hierarchy = segment_document(text, sentence_segmenter=segmenter)
```

`hierarchy.py`, `chunks.py`, `payloads.py` and `backends.py` import nothing
outside the standard library, so the quality gate and benchmark run on a bare
interpreter:

```bash
python scripts/segmentation_quality_gate.py --json-output artifacts/quality.json
python scripts/segmentation_benchmark.py --mode characters --characters 200000 \
    --min-throughput 10000 --max-peak-mib 64
```

Both are wired into CI. See `documentation/docs/source/guides/lossless_segmentation_api.rst`
for the full API and `development/segmentation_v2_design.rst` for the design notes.

## Many documents at once: `lexnlp.extract.batch`
Extract from many documents at once, on every CPU core, with one result per document:

```python
from lexnlp.extract.batch import extract_batch, annotations_to_dataframe, find_fuzzy_dates
from lexnlp.extract.en.amounts import get_amount_annotations

# One document's failure is recorded in its own result and does not stop the others.
if __name__ == "__main__":  # needed because this starts new processes
    results = extract_batch(get_amount_annotations, docs, executor="process")

    # Turn the annotations into a pandas DataFrame, with PyArrow types if the [arrow] extra is installed:
    df = annotations_to_dataframe(ann for r in results for ann in r.annotations)

# Find ISO dates with a wrong character, as in scanned text:
matches = list(find_fuzzy_dates("Shipped 2O24-01-15", max_edits=1))
```

Starting the processes takes a few seconds, so use `executor="process"` for work that
takes longer than that. The default runs in one background thread. Raising `max_workers`
for threads makes LexNLP's own extractors slower, because they compete for one core; it
only helps an extractor that waits, for example on a network service.

## Names without a legal form: `lexnlp.extract.ner`

The company extractor starts from a legal form ("Inc.", "GmbH"). This module looks for
people, organisations and places with a statistical model:

```python
from lexnlp.extract.ner import augment_rule_matches, extract_entities

# The default backend is NLTK:
matches = extract_entities("The contract was signed by John Smith in Boston")
print(matches[0])  # HybridNERMatch(start=27, end=37, text='John Smith', label='PERSON', backend='nltk', score=None)

# spaCy, if the [ner] extra and the model en_core_web_sm are installed. Otherwise this uses NLTK too:
matches = extract_entities(text, prefer_spacy=True)

# Leave out what overlaps by half or more with spans you already have, given as (start, end, label):
merged = augment_rule_matches(rule_spans, matches)
```

Set `LEXNLP_SPACY_MODEL` to use another spaCy model.

### People, addresses and places

These need no model and no download. The name and place lists (0.6 MB, from
Wikidata and GeoNames) come with the package.

```python
from lexnlp.extract.en.addresses.addresses import get_address_annotations
from lexnlp.extract.en.entities.nltk_maxent import get_person_annotations, get_place_annotations

for person in get_person_annotations(text):
    print(person.coords, person.title, person.name)
for address in get_address_annotations(text):  # US, Canada, UK, Ireland, Australia and Europe
    print(address.coords, address.street, address.city, address.region, address.postcode, address.country_code)
for place in get_place_annotations(text):
    print(place.coords, place.name, place.kind, place.country, place.role)
```

`role` tells what the contract uses a place for: `governing_law`,
`incorporation`, `address`, `court` or `other`. `get_persons`, `get_addresses`
and `get_geopolitical` return the same finds as plain text.

### Names of any party with GLiNER

With the `[gliner]` extra, a model with the Apache-2.0 licence adds universities, public bodies
and people to the companies. Each has its position. Those from the model also have a score:

```python
from lexnlp.extract.ner.gliner_backend import extract_names

for name in extract_names(text):
    print(name.start, name.end, name.text, name.label, name.backend, name.score)
```

The extra installs PyTorch, and the first call downloads about 300 MB of
weights. Set `LEXNLP_GLINER_MODEL` to use another model or a local folder.

## Bundled models

The scikit-learn models in the package are `.skops` files. Loading one does not run code from the file.
`lexnlp.ml.model_io.load_bundled_model(path)` takes the path of the former `.pickle` file and loads the
`.skops` file next to it. Word lists, such as the stopwords, are still pickles.

To convert the models of a fork that still has `.pickle` files:

```bash
.venv/bin/python scripts/reexport_bundled_sklearn_models.py --format skops
.venv/bin/python scripts/reexport_bundled_sklearn_models.py \
    --format skops --remove-legacy           # delete .pickle siblings
```

## Migration Runbook
See `MIGRATION_RUNBOOK.md` for complete migration/triage/quality-gate procedures.

## Test Integrity and Full Validation
- Do not add/remove/modify `skip`, `skipif`, or `xfail` markers to bypass failing tests.
- Target is **100% pass**.
- If Stanford assets are enabled, 100% pass includes both base and Stanford-only suites.

```bash
# Base suite
./.venv/bin/pytest lexnlp

# Stanford-only suite (run when Stanford assets are installed)
PATH=/opt/homebrew/opt/openjdk/bin:$PATH \
LEXNLP_USE_STANFORD=true \
./.venv/bin/pytest \
  lexnlp/nlp/en/tests/test_stanford.py \
  lexnlp/extract/en/entities/tests/test_stanford_ner.py
```

## Releases
* 2.3.0: November 30, 2022 - Twenty sixth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/2.3.0)
* 2.2.1.0: August 10, 2022 - Twenty fifth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/2.2.1.0)
* 2.2.0: July 7, 2022 - Twenty fourth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/2.2.0)
* 2.1.0: September 16, 2021 - Twenty third scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/2.1.0)
* 2.0.0: May 10, 2021 - Twenty second scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/2.0.0)
* 1.8.0: December 2, 2020 - Twenty first scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/1.8.0)
* 1.7.0: August 27, 2020 - Twentieth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/1.7.0)
* 1.6.0: May 27, 2020 - Nineteenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/1.6.0)
* 1.4.0: December 20, 2019 - Eighteenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/1.4.0)
* 1.3.0: November 1, 2019 - Seventeenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/1.3.0)
* 0.2.7: August 1, 2019 - Sixteenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.7)
* 0.2.6: June 12, 2019 - Fifteenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.6)
* 0.2.5: March 1, 2019 - Fourteenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.5)
* 0.2.4: February 1, 2019 - Thirteenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.4)
* 0.2.3: January 10, 2019 - Twelfth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.3)
* 0.2.2: September 30, 2018 - Eleventh scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.2)
* 0.2.1: August 24, 2018 - Tenth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.1)
* 0.2.0: August 1, 2018 - Ninth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.2.0)
* 0.1.9: July 1, 2018 - Ninth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.9)
* 0.1.8: May 1, 2018 - Eighth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.8)
* 0.1.7: April 1, 2018 - Seventh scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.7)
* 0.1.6: March 1, 2018 - Sixth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.6)
* 0.1.5: February 1, 2018 - Fifth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.5)
* 0.1.4: January 1, 2018 - Fourth scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.4)
* 0.1.3: December 1, 2017 - Third scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.3)
* 0.1.2: November 1, 2017 - Second scheduled public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.2)
* 0.1.1: October 2, 2017 - Bug fix release for 0.1.0; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.1)
* 0.1.0: September 30, 2017 - First public release; [code](https://github.com/LexPredict/lexpredict-lexnlp/tree/0.1.0)
