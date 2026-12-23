# Clause types

Says what each clause of a contract is about, how sure it is, and when it does not know.

```python
import lexnext

for item in lexnext.extract(text, extractors=["clauses.linear"], locale="en", min_confidence=0.7):
    print(item.value.number, item.value.title, item.confidence)
```

`extractors=` matters with `min_confidence`: `kinds=["clause"]` also asks other plug-ins, and one without a measured confidence raises an error. `on_uncalibrated="drop"` avoids that too. A limit of 0.7 also hides nearly every `clause.unknown`.

- 120 types, such as `clause.governing_law`, `clause.indemnification`, `clause.staff_transfer` and `clause.freedom_of_information`. `taxonomy.py` lists them with their meaning.
- A clause can have several types. `evidence` points to the words behind each one.
- `clause.unknown` means that no type is likely enough. Its `alternatives` are the nearest types.
- Clauses come from the structure a reader found, or from a simple splitter for plain text. Contents pages are left out, and so are headings with nothing but sub-clauses under them.
- The model is 1.1 MB, needs no other library, and reads about 0.4 million characters a second on one core.

`provenance.rule_id` says how a type was found: `text` from the words of the clause, `text+heading` when the heading agrees, `sentence` when only one sentence is about it, `heading` when the clause has fewer than five words, `line` when a line of a form gives it, such as "Notice period: 3 months".

## How well it works

**400 clauses from CUAD's test half, labelled by two AI readers who did not see the model's answers.** These clauses were scored once, with this version. The readers agree on a main type for 95% of them. The table is against the first reader. Against the second, 2 to 5 points more labels are right. The version before this one read the same clauses.

| Labels with confidence of | Labels | Right | Main types found | Version 1.1: right | Version 1.1: found |
|---|---|---|---|---|---|
| anything | 497 | 76.1% | 75.1% | 81.5% | 65.8% |
| 0.7 or more | 319 | 91.2% | 65.0% | 91.4% | 59.3% |
| 0.9 or more | 199 | 99.0% | 52.0% | 97.1% | 54.2% |

So this version finds more, and with a limit of 0.7 it is as often right. Without a limit it also gives more weak answers. Confidence is off by about 4 points on average (expected calibration error 0.036 and 0.041), or 2 points with a limit of 0.7. Earlier versions were scored on other clauses of the same contracts. None of these contracts was used for training or tuning. Only 13 of the 400 clauses have one of the 13 types added in 1.2, so this says little about those types.

**UK contracts.** 224 clauses from 47 public contracts that were never used for training or tuning. AI readers labelled them from the text alone, and the clauses were scored once.

| Labels with confidence of | Labels | Right | Main types found |
|---|---|---|---|
| anything | 198 | 67.7% | 61.1% |
| 0.7 or more | 126 | 82.5% | 47.5% |
| 0.9 or more | 83 | 91.6% | 34.8% |

Many of the other labels are arguable: with a limit of 0.7, 96.8% are right or arguable. Confidence is about 10 points too high on UK contracts. The types missed most often are definitions, recitals, duties and acceptance testing.

**Passages marked by lawyers in all 283 contracts of the test half.** 79% lie in a clause with the matching label. This says nothing about wrong labels.

| Type | Found | Type | Found |
|---|---|---|---|
| Renewal term | 98% | Intellectual property ownership | 81% |
| Governing law | 96% | Warranty duration | 71% |
| Termination for convenience | 94% | Third-party beneficiaries | 71% |
| Insurance | 93% | Non-compete | 70% |
| License grant | 91% | Exclusivity | 63% |
| Audit rights | 89% | Services after termination | 57% |
| Assignment | 86% | First refusal | 48% |
| Cap on liability | 85% | Non-disparagement | 47% |
| Non-solicitation | 85% | Change of control | 44% |

CUAD's "covenant not to sue" is mostly about not contesting intellectual property. It matches our `release` in only 7% of cases.

**Text that is no contract.** Of 2,000 paragraphs from ten public domain books, 4.3% got a type and 1.0% got one with a confidence of 0.7 or more.

## Limits

- Most training text is from US filings. UK private contracts, such as company deals and private leases, were not tested, because few are openly licensed.
- English only.
- About 3 in 10 clauses get `clause.unknown`. Many of those have a type that was missed, most often the general duties of a party, delivery and fees.
- The confidence of `clause.unknown` is based on 524 clauses, so it is rough. The 0.7 given to a line of a form was set by hand, because such lines are too rare in our samples to measure.

## Training it again

The scripts are in `tools/clauses/`. Run `collect.py`, `cuad.py` and `train.py` in that order. They made the bundled model, together with 8,994 clauses that AI readers labelled (`--readers`). Those clauses are not in the repository, because they hold contract text. Training takes about 20 minutes on four cores and needs 8 GB of memory. `evaluate.py` makes the first table above from `labels.jsonl`, which holds positions and types but no text.
