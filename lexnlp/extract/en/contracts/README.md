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
predictor.detect_contract_type(text)       # "LEASE AGREEMENT", or "" when unsure
predictor.make_predictions(text, top_n=3)  # the three likeliest types, with probabilities
```

The model reads the title area and the first 4,000 characters.
`detect_contract_type` answers when the best type has a probability of at least
0.4 (`min_probability`) and the runner-up is not close (`max_closest_probability`).

The model always picks from the types it was trained on. For a type it has never
seen, such as a construction contract, it often names the nearest type it knows.
It also assumes the text is a contract, so ask `is_contract` first.

## Accuracy

`scripts/contract_benchmark.py` scores both models on documents they were not
trained on. CI runs it on every change and fails below the limits in
`test_data/model_quality/held_out/floors.json`.

```bash
python scripts/contract_benchmark.py --split dev
```

The repository holds labels, links and checksums only. The script downloads the
documents from their publishers. Tune on `dev` and use `test` only to confirm a
finished change.

## Training

```bash
python scripts/train_bundled_contract_models.py
```

This rewrites the files in `data/`.

## Using another model

Set a catalog tag to use a downloaded or home-made model instead:

```bash
export LEXNLP_IS_CONTRACT_MODEL_TAG="pipeline/is-contract/0.1"
export LEXNLP_CONTRACT_TYPE_MODEL_TAG="pipeline/contract-type/0.2-runtime"
```

`pipeline/contract-type/0.2-runtime` is not published. Build it with
`python scripts/bootstrap_assets.py --contract-type-model`, which takes several
minutes.
