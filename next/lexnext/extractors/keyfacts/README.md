# Key facts of a contract

Five short answers that people ask of every contract. English only.

| Kind | Value | What it says |
|---|---|---|
| `contract.title` | `TextValue` | What the contract calls itself |
| `contract.law` | `LawValue(name, code)` | The governing law, with its ISO 3166 code (`US-NY`). One result for each law. `name` is `None` when it is left blank |
| `contract.end` | `EndValue(outcome, date, length, start)` | When the first term ends |
| `contract.renewal` | `RenewalValue(how, length, repeats)` | Whether and how it goes on after that |
| `contract.renewal_notice` | `DurationValue` | How long before the end of a term a party must say that it does not want a renewal |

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

The scores against the answers that people wrote are being measured.

The wording was learned from CUAD: see [SOURCES.md](SOURCES.md).
