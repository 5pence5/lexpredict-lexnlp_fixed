# Clause types

Says what each clause of a contract is about, how sure it is, and when it does not know.

```python
import lexnext

for item in lexnext.extract(text, kinds=["clause"], locale="en", min_confidence=0.7):
    print(item.value.number, item.value.title, item.confidence)
```

- 107 types, such as `clause.governing_law` and `clause.indemnification`. `taxonomy.py` lists them with their meaning.
- A clause can have several types. `evidence` points to the words behind each one.
- `clause.unknown` means that no type is likely enough. Its `alternatives` are the nearest types.
- Clauses come from the structure a reader found, or from a simple splitter for plain text.
- The model is 1.1 MB, needs no other library, and reads about 0.4 million characters a second on one core.

`rule_id` says how a type was found: `text` from the words of the clause, `text+heading` when the heading agrees, `sentence` when only one sentence is about it.

## How well it works

Measured once on contracts from CUAD's test half, which the model never saw.

**400 clauses from 283 contracts, labelled by two AI readers who did not see the model's answers.** The readers agree on the main type for 97% of clauses. Results are against the first reader. The second gives the same within 1.1 points.

| Labels with confidence of | Labels | Right | Main types found |
|---|---|---|---|
| anything | 399 | 84.2% | 69.8% |
| 0.7 or more | 292 | 92.1% | 60.7% |
| 0.9 or more | 186 | 96.8% | 51.0% |

Confidence is off by 2.5 points on average (expected calibration error).

**Passages marked by lawyers in all 283 contracts.** This is the share that lies in a clause with the matching label. It says nothing about wrong labels.

| Type | Found | Type | Found |
|---|---|---|---|
| Renewal term | 98% | Intellectual property ownership | 81% |
| Governing law | 96% | Warranty duration | 76% |
| Termination for convenience | 93% | Third-party beneficiaries | 67% |
| Insurance | 93% | Exclusivity | 61% |
| License grant | 91% | Non-compete | 61% |
| Audit rights | 89% | First refusal | 58% |
| Cap on liability | 87% | Change of control | 48% |
| Assignment | 85% | Non-disparagement | 44% |
| Non-solicitation | 85% | Services after termination | 37% |

CUAD's "covenant not to sue" is mostly about not contesting intellectual property. It matches our `release` in only 9% of cases.

## Limits

- Nearly all training text is from US filings. It has not been measured on UK contracts.
- English only.
- About 3 in 10 clauses get `clause.unknown`. Of the 124 such clauses in the test, 52 truly fit no type and 72 were missed.
- The confidence of `clause.unknown` is based on 81 clauses, so it is rough.
- Commercial terms such as minimum purchases, product returns and steering committees have no type yet.

## Training it again

The scripts are in `tools/clauses/`: `collect.py`, `cuad.py`, `train.py` and `evaluate.py`. They are a tidied form of the scripts that made the bundled model. The tidied form was tested on a small sample only, so a full run may differ slightly.
