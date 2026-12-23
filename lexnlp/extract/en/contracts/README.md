# Contract classification

Two models ship inside the package. They need no download and no `gensim`, load
in a fraction of a second, and give the same answer every time.

## Is it a contract?

```python
from lexnlp.extract.en.contracts.predictors import ProbabilityPredictorIsContract

predictor = ProbabilityPredictorIsContract()
predictor.is_contract(text)                           # True or False
predictor.is_contract(text, return_probability=True)  # (True, 0.98)
```

The model reads the first 4,000 characters. To look for a contract further in,
such as an exhibit behind a cover letter, pass `scan_whole_document=True`. That
finds buried contracts but also raises more false alarms on long filings that
quote or describe contracts.

## What type of contract is it?

```python
from lexnlp.extract.en.contracts.predictors import ProbabilityPredictorContractType

predictor = ProbabilityPredictorContractType()
predictor.detect_contract_type(text)       # "LEASE AGREEMENT", "OTHER CONTRACT", or "" when unsure
predictor.make_predictions(text, top_n=3)  # the three likeliest types, with probabilities
```

The model reads the title area and the first 4,000 characters.
`detect_contract_type` answers when the best type has a probability of at least
0.4 (`min_probability`) and the runner-up is not close (`max_closest_probability`).

There are three kinds of answer:

- a type, such as `"LEASE AGREEMENT"`;
- `"OTHER CONTRACT"` (`predictors.OTHER_CONTRACT`) when the text fits none of the
  types the model knows;
- `""`, or your `unknown_classification`, when the model cannot decide.

When whole types were hidden from training, about 20% of their contracts were
still given a wrong type.

The model assumes the text is a contract, so ask `is_contract` first.

`data/training_report.json` lists the types with the number of examples of each.
Most training contracts are US filings. The UK ones are model agreements and
published contracts from GOV.UK. On those the model is usually right when it names a
type but answers less often, and `is_contract` misses about 3 in 10 of them.

## Accuracy

`scripts/contract_benchmark.py` scores both models on documents they were not
trained on. CI runs it on every change and fails below the limits in
`test_data/model_quality/held_out/floors.json`.

```bash
python scripts/contract_benchmark.py --split dev
```

The repository holds labels, links and checksums only. The script downloads the
documents from their publishers and needs `pdftotext` (Debian and Ubuntu:
`poppler-utils`) for the UK ones. Tune on `dev` and use `test` only to confirm a
finished change.

## Training

```bash
python scripts/train_bundled_contract_models.py
```

This rewrites the files in `data/`. It downloads about 5 GB the first time.
Contract types are read from each document's own title with the table in
`scripts/contract_titles.py`; add a row there to teach the model a new type.
`data/CREDITS.md` lists the sources and their licences.

## Using another model

Set a catalog tag to use a downloaded or home-made model instead:

```bash
export LEXNLP_IS_CONTRACT_MODEL_TAG="pipeline/is-contract/0.1"
export LEXNLP_CONTRACT_TYPE_MODEL_TAG="pipeline/contract-type/0.2-runtime"
```

`pipeline/contract-type/0.2-runtime` is not published. Build it with
`python scripts/bootstrap_assets.py --contract-type-model`, which takes several
minutes.
