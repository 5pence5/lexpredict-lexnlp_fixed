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

**All labels so far were made by an AI and no person has checked them, so the numbers below are agreement with an AI, not accuracy.** For that reason the tables are not in the package, and confidence stays empty unless you register a table yourself.

### Results, 2026-12-23

Fitted on 92 contracts (dev), then tried once on 44 others (test) from many publishers. The extractors have changed since, so these numbers show how the method does, not how today's versions do.

| On the 44 other contracts | finds | stated | agreed |
|---|---|---|---|
| all 14 kinds, with the tables | 2,236 | 84.7% | 79.4% |
| duties, rights, bans and exemptions: raw score | 520 | 85.0% | 69.8% |
| the same finds, with the tables | 520 | 72.4% | 69.8% |

| Proven limit, all kinds together | finds accepted | really wrong | right finds accepted |
|---|---|---|---|
| 10% | 692 of 2,153 | 9.7% | 37% |
| 15% | 1,301 | 11.8% | 67% |
| 20% | 1,936 | 16.8% | 94% |

- The 10% limit held only just, and it accepts hardly any duties. For duties alone no limit up to 20% could be proven.
- A limit covers all contracts together, not each one. In a few contracts more than half of the accepted finds were wrong.
- The tables were about 5 points too confident on these new publishers. On an earlier set of 10 contracts they were about 6 points too modest.
- This was the fourth round. Each round used a test set of its own, once. In the first, the run stopped partway on a range ("30 to 60 days") that the comparison could not read; only that fault was fixed.

### What "agreed" means here

- A find must have the same place and value as a label. A duty also needs the same kind and, where one is named, the right party. Conditions, and whether a reference points to the right clause, are not compared.
- A find with no label counts as wrong, even if the labellers missed it.
- Dates in the names of laws, and "you" and "we", are not counted, because the label guide leaves them out.
- In a second check, AI readers judged 1,647 finds against their clause. Overall they agreed as often as this comparison does (84%), but not by kind: duties did better with them (82% against 74%) and clause references worse (78% against 94%). So take the numbers for single kinds with care.

A table belongs to one exact version of an extractor. Raise the version when its behaviour changes, or the old table will be used for the new behaviour.
