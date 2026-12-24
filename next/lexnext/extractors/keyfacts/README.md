# Key facts of a contract

Short answers that people ask of every contract. English only.

| Kind | Value | What it says |
|---|---|---|
| `contract.title` | `TextValue` | What the contract calls itself |
| `contract.law` | `LawValue(name, code)` | The governing law, with its ISO 3166 code (`US-NY`). One result for each law. `name` is `None` when it is left blank |
| `contract.end` | `EndValue(outcome, date, length, start)` | When the first term ends |
| `contract.renewal` | `RenewalValue(how, length, repeats)` | Whether and how it goes on after that |
| `contract.renewal_notice` | `DurationValue` | How long before the end of a term a party must say that it does not want a renewal |
| `contract.assignment` | `AssignmentValue(rule, scope, change_of_control)` | Whether it can be passed to somebody else: `consent`, `free` or `barred` |
| `contract.termination` | `TerminationValue(scope, notice)` | A right to end it without giving a reason, and the notice it takes |
| `liability.exclusion` | `LiabilityExclusion(losses, scope)` | Types of loss that cannot be claimed, such as `consequential` and `lost_profits`. Limits with an amount are `payment.cap`, from the money extractor |

The first five give one answer for the contract, or one for each law. The last three give a result for every sentence that has a rule, so "neither party may assign" and "but Alder may assign to a subsidiary" can be two results. `scope` is `both` or `one`: whether the rule is for every party or names one side.

```python
from lexnext import extract

result = extract(text, locale="en", kinds={"contract.end", "contract.renewal"})
for fact in result:
    print(fact.kind, fact.value, fact.text)
```

The start of the contract is `date.agreement` and `date.effective`, from the [deadlines extractor](../deadlines/README.md).

## Reading the results

- **The span** is the whole sentence. The part `place` or `time` marks the words that hold the answer.
- **`EndValue.outcome`** keeps apart what a missing date would hide: `date`; `open` (it runs until somebody ends it); `event` (when something happens); `length` (the length is known, but not the day it starts); `blank` (a gap in a draft). No result means that nothing was found, not that the contract has no end.
- **`worked_out`** is true when the date was counted from a length. `doubt` then says what is uncertain. "Three years from 1 March 2020" gives 28 February 2023, and the doubt says that it can also be read as 1 March 2023.
- **`last_day`** on a renewal notice is the last day to give it, for an automatic renewal whose first term has a known end. Check it against the contract: notice clauses often say when a notice counts as received.
- **`RenewalValue.how`** is `automatic`, `optional` (a party may choose it), `agreed` (both must want it) or `none` (the contract rules it out).

An amendment is read as a paper of its own. Its answers do not replace those of the contract that it changes.

## How good it is

Scored against the answers that people wrote for CUAD v1. The wording was tuned on 146 contracts. The other 283 are the shared test half, scored once: the first table with version 1.0.0, the second with 1.1.0. The authors of this project had read that half before, for other work, so it is not a blind test.

| Question | Right, tuned on (146) | Right, test half (283) | Wrong or not asked for, test half |
|---|---|---|---|
| Title | 123 of 146 | 235 of 283, and 22 more nearly the same | 17 wrong |
| Governing law | 113 of 117 | 222 of 250 | 7 wrong or with one law too many |
| End date | 57 of 71 | 74 of 130 | 6 wrong, 6 given where people gave no date |
| Renewal | 47 of 49 found | 95 of 103 found, 76 with the length people wrote | 2 wrong lengths, 19 given where people marked none |
| Renewal notice | 26 of 30 | 44 of 67 | 5 wrong, 15 given where people marked none |

Found means that a result lies in a passage that people marked. Whether the value is right was not marked by anybody.

| Rule | Found, tuned on (146) | Found, test half (283) | Given where people marked none, test half |
|---|---|---|---|
| Assignment | 96 of 106 contracts | 181 of 207 contracts | 7 of 76 contracts |
| Ending without a reason | 28 of 41 contracts | 79 of 114 contracts | 21 of 169 contracts |
| Types of loss excluded | 90 of 93 passages | 197 of 211 passages | 29 of 184 results |

- Version 1.1.0 reports fewer renewals of other things. The pattern was found on 703 other public contracts, and the test half was not scored again for it.
- People marked liability caps and exclusions together. The last row counts the marked passages that name a type of loss, chosen by a word search. Some of the 29 are real exclusions that nobody marked, such as what an arbitrator may award.
- An end date counts as right within one day, because people wrote the anniversary and this library gives the day before.
- For 30 more of the 130 end dates a sentence about the end was found, but no day was worked out.
- A renewal that needs both sides to agree is outside CUAD's question. The 17 found in the test half are not counted as errors.
- The gap between the two columns is the usual one for rules: expect the test figures on new contracts, and look at the sentence.

The wording was learned from CUAD: see [SOURCES.md](SOURCES.md).
