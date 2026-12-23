# Checking the confidences

`cuad/` makes labelled extractions from 510 CUAD contracts with three ordinary extractors. `evaluate.py` measures and certifies on the dev half and applies the result to the test half. No company is in both.

```sh
tools/calibration/cuad/run.sh ...        # see cuad/README.md; about 40 minutes
uv run python tools/calibration/evaluate.py OUT --split check   # inside dev, for development
uv run python tools/calibration/evaluate.py OUT --split test    # 3 minutes on 4 cores
```

The test half was run once, on 2026-12-23, after the code was finished. If you change the method because of these numbers, they stop being a fair test. Use `check` while developing.

Two things to know when reading the results. About one label in ten is arguable, almost always a right claim marked wrong, so the real error rates are probably a little lower. And these extractors are stand-ins: their confidences say nothing about the package's own, which need labelled data of their own.

## The package's own extractors

`contracts.py` compares the real extractors with labelled contracts in the format of `next/dataset/GUIDE.md`, and fits a table for each extractor, version and kind. Its opening lines show the four commands.

First tables, 2026-12-23: fitted on 23 contracts of batch 2 (dev), then tried on 10 others (test). **An AI made these labels and no person has checked them, so the numbers are agreement with an AI, not accuracy.**

| On the 10 other contracts | finds | stated | agreed |
|---|---|---|---|
| all 14 kinds, with the tables | 1,691 | 86.7% | 84.8% |
| finds with a raw score: that raw score | 954 | 92.9% | 81.0% |
| the same finds, with the tables | 954 | 82.5% | 81.0% |
| finds stated at 90% or more | 1,107 | - | 93.0% |

- Too confident: `prohibition` (79% stated, 56% agreed, 39 finds) and `reference.clause` (93%, 79%, 107 finds). Too modest: `obligation` (69%, 77%, 247 finds).
- Results differ a lot between contracts. In one guarantee, 40% of the party mentions agreed where 95% was stated.
- 23 contracts are too few to prove an error limit, so there is none for these extractors yet.
- The first test run stopped partway on a range ("30 to 60 days") that the comparison could not read. Totals for the first contracts had been seen by then. Only that fault was fixed; the tables stayed the same.
- Dates in the names of laws, and "you" and "we", are not counted, because the label guide leaves them out.
- A table belongs to one exact version of an extractor. Raise the version when its behaviour changes, or the old table will be used for the new behaviour.
