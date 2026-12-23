# Clause types

Says what each clause of a contract is about, how sure it is, and when it does not know.

```python
import lexnext

for item in lexnext.extract(text, extractors=["clauses.linear"], locale="en", min_confidence=0.7):
    print(item.value.number, item.value.title, item.confidence)
```

`extractors=` matters with `min_confidence`: `kinds=["clause"]` also asks other plug-ins, and one without a measured confidence raises an error. `on_uncalibrated="drop"` avoids that too. A limit of 0.7 also hides nearly every `clause.unknown`.

- 107 types, such as `clause.governing_law` and `clause.indemnification`. `taxonomy.py` lists them with their meaning.
- A clause can have several types. `evidence` points to the words behind each one.
- `clause.unknown` means that no type is likely enough. Its `alternatives` are the nearest types.
- Clauses come from the structure a reader found, or from a simple splitter for plain text. Contents pages are left out, and so are headings with nothing but sub-clauses under them.
- The model is 1.1 MB, needs no other library, and reads about 0.4 million characters a second on one core.

`provenance.rule_id` says how a type was found: `text` from the words of the clause, `text+heading` when the heading agrees, `sentence` when only one sentence is about it, `heading` when the clause has fewer than five words.

## How well it works

**400 clauses from 276 contracts, labelled by two AI readers who did not see the model's answers.** They come from CUAD's test half. These clauses were scored once, with this version. The readers agree on the main type for 96% of them. The table is against the first reader. Against the second, up to 2 points fewer labels are right.

| Labels with confidence of | Labels | Right | Main types found |
|---|---|---|---|
| anything | 399 | 83.7% | 71.2% |
| 0.7 or more | 280 | 92.9% | 62.2% |
| 0.9 or more | 199 | 97.0% | 54.7% |

Confidence is off by about 2 points on average (expected calibration error 0.018 and 0.025).

An earlier version was scored on the same contracts, with other clauses, so the contracts are not new to us. They were never used for training or tuning.

**Passages marked by lawyers in all 283 contracts of the test half.** 77% lie in a clause with the matching label. This says nothing about wrong labels.

| Type | Found | Type | Found |
|---|---|---|---|
| Renewal term | 98% | Intellectual property ownership | 80% |
| Governing law | 97% | Warranty duration | 75% |
| Termination for convenience | 95% | Non-compete | 68% |
| Insurance | 94% | Third-party beneficiaries | 67% |
| Audit rights | 90% | Exclusivity | 59% |
| License grant | 88% | First refusal | 53% |
| Non-solicitation | 87% | Non-disparagement | 44% |
| Assignment | 85% | Change of control | 43% |
| Cap on liability | 84% | Services after termination | 36% |

CUAD's "covenant not to sue" is mostly about not contesting intellectual property. It matches our `release` in only 5% of cases.

**Text that is no contract.** Of 2,000 paragraphs from ten public domain books, 2.7% got a type and 1.1% got one with a confidence of 0.7 or more.

## Limits

- Nearly all training text is from US filings. On UK contracts the version before this one found the main type in only about 45% of clauses, in two separate checks. 74% and 79% of its labels were right.
- English only.
- About 4 in 10 clauses get `clause.unknown`. Many of those have a type that was missed, most often the general duties of a party, delivery and fees.
- The confidence of `clause.unknown` is based on 212 clauses, so it is rough.
- Grant funding, service levels, order of precedence, minimum purchases, product returns and steering committees have no type yet.

## Training it again

The scripts are in `tools/clauses/`. Run `collect.py`, `cuad.py` and `train.py` in that order. They made the bundled model. Training takes about 20 minutes on four cores and needs 8 GB of memory. `evaluate.py` makes the first table above from `labels.jsonl`, which holds positions and types but no text.
