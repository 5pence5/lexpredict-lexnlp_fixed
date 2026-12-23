# Imperfect contract extractions from CUAD

These scripts run three ordinary extractors over the 510 CUAD contracts and mark each
extraction as right or wrong. The output is test data for confidence calibration and error
control. The extractors are meant to make realistic mistakes; accuracy was not a goal.

## Run

```sh
python3 -m venv VENV
VENV/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
./run.sh VENV/bin/python CUAD_v1 cuad_split.csv OUT dev
./run.sh VENV/bin/python CUAD_v1 cuad_split.csv OUT test
```

`CUAD_v1` is the unzipped release (`CUAD_v1.json` and `full_contract_pdf/`). `cuad_split.csv` has
the columns `title,group,split`, where `group` is the company. Python 3.13 was used. On 4 CPU
cores, dev takes about 14 minutes and test about 25; most of that is GLiNER and the
leave-one-type-out fits. Each step can also be run alone (`--help`).

Two version limits: scikit-learn 1.10 deprecates the `liblinear` solver used here, and
transformers 5.22.2 does not import with torch 2.16 (`torch.jit.script` is gone).

| Script | Writes |
| --- | --- |
| `prepare.py` | `docs.jsonl`, `gold.jsonl` |
| `rules.py` | `raw/rules_<split>.jsonl` |
| `clause_model.py` | `raw/clauses_<split>.jsonl`, `raw/clauses_test_loto.jsonl`, `models/clause_tfidf_dev.pkl` |
| `gliner_extract.py` | `raw/gliner_<split>.jsonl` |
| `label.py` | `candidates_<split>.jsonl`, `candidates_test_loto.jsonl` |
| `summarize.py` | counts, precision and recall on standard output |

`label.py` works without the GLiNER file, but the agreement signals then leave GLiNER out.

## Extractors

1. **Rules** (`rule:<field>/<pattern>`, `score` null): 32 regular expressions for 10 fields.
2. **Clause model** (`model:clause_tfidf`): TF-IDF on words and word pairs, with one logistic
   regression per clause kind, over sentence-like segments of at most 1,200 characters. `score` is
   the raw probability. The four short-value kinds (parties, agreement date, effective date,
   document name) are left out. Kept: score >= 0.02, at most 10 segments per contract and kind.
   - Dev scores are out of fold: 5 folds, no company in two folds.
   - Test scores come from a model trained on all of dev.
   - `candidates_test_loto.jsonl`: test contracts of type *g* are scored by a model trained on
     the dev contracts of every other type.
   - A kind with fewer than 5 positive training segments gets no classifier, so it has no
     candidates. In dev this is always `price_restrictions`, and in some folds another rare kind.
3. **GLiNER** (`model:gliner`): `urchade/gliner_medium-v2.1`, revision
   `40ec419335d09393f298636f471328b722c6da9e`, zero-shot, threshold 0.1. It reads the first three
   chunks of 320 tokens for all three fields, and later chunks that contain "governed" or
   "laws of" for governing law only.

For short values, one source gives each distinct text at most once per contract (`mentions` counts
the repeats; GLiNER keeps the best-scored mention).

## Signals

All signals can be computed without gold labels.

| Signal | Meaning |
| --- | --- |
| `rel_pos` | start offset divided by contract length |
| `match_chars`, `doc_chars` | length of the span and of the contract |
| `n_same_source` | candidates from this source for this kind in the contract, this one included |
| `n_same_kind` | the same count over all sources |
| `n_patterns_agree` | other rule patterns that point at the same thing |
| `n_extractors_agree` | other extractors (rules, clause model, GLiNER) that do so, 0 to 2 |
| `mentions` | repeats of the value (rules and GLiNER) |
| `rank` | rank by score within contract and kind (clause model) |

In the leave-one-type-out file, agreement is with the test rules and GLiNER candidates.

## What counts as correct

A candidate is correct if it matches at least one gold span of its kind in the same contract.
`gold_ids` lists every match, so several candidates can share one gold span and one candidate can
match several. White space is ignored when lengths are compared.

- **Clauses** (all clause-model candidates and all sentence-level rules): the overlap covers at
  least half of the shorter span.
- **Short values** (parties, dates, document name, governing-law place): any of
  - character intersection over union of at least 0.5;
  - for dates and governing law, the value lies inside the gold span;
  - for parties, document name, agreement date and effective date, equal text anywhere in the
    contract after normalisation (case, punctuation, a leading "the", "this" or "form of", and for
    parties a legal suffix such as "Inc."), or two dates that parse to the same day.
- A governing-law candidate that names no place, such as "Governing Law", is always wrong.

**Party aliases.** CUAD labels role names ("Company") and short names ("Dova") as parties, so
extracting them counts as correct. Party rows in `gold.jsonl` have an extra field `role_alias`,
true if the gold text is only generic role words. To drop aliases, remove candidates whose
`gold_ids` all point at such rows.

## Known label noise

About 100 dev candidates were read by one reader, an AI model, not a lawyer. About 4% of labels
looked plainly wrong, and about 10% if arguable cases are included. All of them were
candidates marked wrong that look right. The share is much higher among confident errors: of 15 clause
candidates marked wrong with a score above 0.75, about a third looked right. Causes:

- CUAD labels one sentence of a provision but not an equivalent or following one.
- The right governing-law place is taken from the wrong sentence (a courts clause or a company's
  state of incorporation). This covers 218 of the 1,353 governing-law values marked wrong in dev.
- Segmentation leaves a long heading apart from its clause.
- Gold spans with odd boundaries, such as a party name with a trade name attached.
- In the other direction, a start date inside a gold expiration clause counts as correct.

## Split hygiene

Rules, matching and thresholds were set on dev only. Test was run once, with frozen scripts.

## Licences

- Scripts: MIT.
- CUAD v1: CC BY 4.0, The Atticus Project (<https://www.atticusprojectai.org/cuad>). The output
  files quote contract text from it, so keep the attribution if you share them.
- GLiNER checkpoint: Apache-2.0, as stated on its Hugging Face page. It loads the configuration
  and tokenizer of `microsoft/deberta-v3-base` (MIT).
