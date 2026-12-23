# AGENTS.md

This document is a quick-start guide for coding agents working in this repository.

## Project Summary

- Project: `lexpredict-lexnlp` (LexNLP)
- Purpose: legal-text NLP and information extraction library
- Primary package: `lexnlp/`
- Packaging: `pyproject.toml` (uv_build backend; version in repo: `2.3.0`)
- Python requirement in `pyproject.toml`: `>=3.13,<3.15` (default to Python `3.13`)

## Directory Structure

```text
.
|-- lexnlp/                     # Main package
|   |-- config/                 # Locale-specific configuration (en, de, es)
|   |-- extract/                # Extraction modules by locale and domain
|   |   |-- common/
|   |   |-- en/
|   |   |-- de/
|   |   |-- es/
|   |   `-- ml/
|   |-- ml/                     # ML utilities/catalog helpers
|   |-- nlp/                    # NLP components and training helpers
|   |-- tests/                  # Shared test helpers + tests
|   `-- utils/                  # Utility modules and utility tests
|-- test_data/                  # Fixtures, sample inputs, expected outputs
|-- scripts/                    # Helper scripts (Tika, release, data helpers)
|-- libs/                       # Download/runtime helper scripts and assets
|-- notebooks/                  # Exploratory notebooks by topic
|-- documentation/              # Sphinx docs source
|-- pyproject.toml              # Canonical packaging/dependency metadata
|-- python-requirements.txt     # Deprecated legacy dependency snapshot
|-- python-requirements-dev.txt # Deprecated legacy dev/test snapshot
|-- .pylintrc                   # Lint configuration
|-- .travis.yml                 # Historical CI reference
`-- AGENTS.md
```

Optional sub-packages (light up via the matching extras in `pyproject.toml`):

- `lexnlp/extract/en/entities/person_names.py`, `lexnlp/extract/en/places.py` and
  `lexnlp/extract/en/addresses/postal_addresses.py` — rule-based finders behind
  `get_persons`, `get_geopolitical` and `get_addresses`; their lists are in
  `lexnlp/extract/common/gazetteer/` (rebuild with `scripts/build_gazetteer.py`)
- `lexnlp/extract/ner/` — hybrid NER fallback (NLTK by default; spaCy
  via `[ner]`); `gliner_backend.py` adds GLiNER2.5 via `[gliner]`
- `lexnlp/ml/catalog/hub.py` — HF Hub mirror via `[hub]`
- `lexnlp/utils/pandas_config.py` — PyArrow-backed `read_csv_arrow`
  via `[arrow]`

## Environment Setup (Recommended: uv)

Use Python 3.13 (the declared minimum) in a local `.venv`.

```bash
cd /path/to/LexNLP
uv python install 3.13
uv venv --python 3.13 .venv
uv sync --frozen --python .venv/bin/python --extra dev --extra test
```

Notes:
- `uv sync` installs the project editable by default (good for local development).
- If you want a non-editable install (closer to a wheel install), add `--no-editable`.

```bash
# Only needed if you used --no-install-project above:
uv pip install --python .venv/bin/python -e ".[dev,test]"
```

### Deprecated setup variants

`python-requirements.txt` and `python-requirements-dev.txt` are deprecated. The `Pipfile` / `Pipfile.lock` pair has been removed — `ci/check_dist_contents.py` still bans both from built artifacts. Use `uv` with `pyproject.toml` for all new local setup and CI updates.

## Required Runtime/Test Assets

Use the bootstrap script for deterministic setup:

```bash
./.venv/bin/python scripts/bootstrap_assets.py --nltk
```

The contract models ship inside the package. `--contract-model` and
`--contract-type-model` fetch or build the older ones, which are only needed to
compare against them.

Advanced: redirect model downloads to a different GitHub repository:

```bash
# full GitHub API base URL (must point at `/releases/tags/`)
export LEXNLP_MODELS_REPO="https://api.github.com/repos/<owner>/<repo>/releases/tags/"

# or: slug form (LexNLP constructs the API URL)
export LEXNLP_MODELS_REPO_SLUG="<owner>/<repo>"
```

Optional assets:

```bash
# Stanford
./.venv/bin/python scripts/bootstrap_assets.py --stanford

# Tika
./.venv/bin/python scripts/bootstrap_assets.py --tika

# spaCy NER opt-in (default backend is NLTK; install [ner] only if you
# explicitly pass prefer_spacy=True or use SpacyTokenSequenceClassifierModel):
uv pip install --python .venv/bin/python -e ".[ner]"
./.venv/bin/python -m spacy download en_core_web_sm   # optional model package
```

## Stanford-Dependent Tests

Stanford tests are gated by `LEXNLP_USE_STANFORD=true`.

1. Install Java:
```bash
brew install openjdk@11
```

2. Ensure Java is on path for test commands:
```bash
export PATH="/opt/homebrew/opt/openjdk@11/bin:$PATH"
```

3. Download Stanford assets to `libs/stanford_nlp`:
- `stanford-postagger-full-2017-06-09`
- `stanford-ner-2017-06-09`

Expected files:
- `libs/stanford_nlp/stanford-postagger-full-2017-06-09/stanford-postagger.jar`
- `libs/stanford_nlp/stanford-postagger-full-2017-06-09/models/english-bidirectional-distsim.tagger`
- `libs/stanford_nlp/stanford-ner-2017-06-09/stanford-ner.jar`
- `libs/stanford_nlp/stanford-ner-2017-06-09/classifiers/english.all.3class.distsim.crf.ser.gz`

## Tika Notes

`scripts/download_tika.sh` can fail on macOS because it assumes GNU `mkdir --parents` and `wget`.
If needed, manually download `tika-app-1.16.jar` and `tika-server-1.16.jar` into `bin/` using `curl`.

Migration and troubleshooting details are in `MIGRATION_RUNBOOK.md`.

## Test Integrity Policy

- Do not add, remove, or modify `skip`, `skipif`, or `xfail` markers to bypass failures.
- Fix failing behavior or document a real external blocker; never mask regressions by changing skip behavior.
- Any `skip`/`skipif`/`xfail` that is genuinely required (e.g., external dependency outage) must include an inline annotation:
  - `skip-audit: issue=<link-or-id> expires=YYYY-MM-DD`
  - CI enforces this via `ci/skip_audit.py`.
  - Prefer inline annotations; `ci/skip_audit_allowlist.txt` is reserved for rare cases where annotation is not feasible:
    - Use stable allowlist keys (not line-number based)
    - Generate keys with: `python ci/skip_audit.py --print-markers`
- Validation target is **100% pass** for required suites.

## Full Validation Commands (100% pass target)

Run in two phases:

1. Base suite:
```bash
./.venv/bin/pytest lexnlp
```

2. Stanford-only suite:
```bash
PATH=/opt/homebrew/opt/openjdk@11/bin:$PATH \
LEXNLP_USE_STANFORD=true \
./.venv/bin/pytest \
  lexnlp/nlp/en/tests/test_stanford.py \
  lexnlp/extract/en/entities/tests/test_stanford_ner.py
```

3. Fuzzing, after changing an extractor, a segmenter or a pattern (about eight minutes on four cores):
```bash
./.venv/bin/python scripts/fuzz_extractors.py                      # everything, as in CI
./.venv/bin/python scripts/fuzz_extractors.py --match en.amounts   # one module
```

New public functions that take a text are fuzzed without being registered anywhere.

When Stanford assets are installed and enabled, both phases must pass (0 failures) for a **100% pass** result.

Note: a single monolithic `LEXNLP_USE_STANFORD=true` run can occasionally hang in non-Stanford modules on this machine, so prefer the two-phase approach.

## Common Commands

```bash
# quick dependency sanity
./.venv/bin/pip check

# packaging content sanity
python3 ci/check_dist_contents.py

# score the contract models on held-out documents (tune on dev, confirm on test)
./.venv/bin/python scripts/contract_benchmark.py --split dev

# retrain the contract models that ship in the package
./.venv/bin/python scripts/train_bundled_contract_models.py

# build a runtime-compatible contract-type model artifact
./.venv/bin/python scripts/train_contract_type_model.py \
  --target-tag pipeline/contract-type/0.2-runtime

# create a re-exported candidate model tag and validate it
./.venv/bin/python scripts/reexport_contract_model.py \
  --source-tag pipeline/is-contract/0.1 \
  --target-tag pipeline/is-contract/0.2 \
  --baseline-metrics-json test_data/model_quality/is_contract_baseline_metrics.json

# refresh bundled sklearn artifacts under the current runtime
# (default ``--format skops`` writes ``.skops`` siblings; ``--remove-legacy``
# deletes the ``.pickle`` after a successful skops export)
./.venv/bin/python scripts/reexport_bundled_sklearn_models.py
./.venv/bin/python scripts/reexport_bundled_sklearn_models.py --format pickle  # legacy mode

# bootstrap NLTK corpora needed by the default ``lexnlp.extract.ner`` backend
./.venv/bin/python -c "import nltk; [nltk.download(p) for p in ('punkt_tab', 'averaged_perceptron_tagger_eng', 'maxent_ne_chunker_tab', 'words')]"

# run one file
./.venv/bin/pytest lexnlp/extract/en/tests/test_dates.py

# historical CI-style command
./.venv/bin/pytest --cov lexnlp --pylint --pylint-rcfile=.pylintrc lexnlp
```

## Implementation Guidelines

- Keep changes scoped to the relevant locale/module (`extract/en`, `extract/de`, etc.).
- Add or update tests alongside behavior changes.
- Prefer existing utilities under `lexnlp/utils/` over introducing duplicates.
- When adding extraction patterns/models, include representative fixtures in `test_data/`.
- Avoid committing downloaded/generated third-party assets unless explicitly required.

## Pull Request Checklist

- Editable install works: `uv pip install --python .venv/bin/python -e ".[dev,test]"`
- Targeted tests for changed modules pass.
- Full base run (`pytest lexnlp`) passes.
- If Stanford assets are enabled, Stanford-only suite with `LEXNLP_USE_STANFORD=true` passes.
- Contract model changes pass `scripts/contract_benchmark.py --split test --floors test_data/model_quality/held_out/floors.json`.
- No `skip`/`skipif`/`xfail` policy bypasses were introduced.
- Document any required asset downloads (NLTK, pipeline models, Stanford, Tika) in PR notes.
