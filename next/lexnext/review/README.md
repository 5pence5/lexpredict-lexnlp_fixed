# What in a contract is worth a second look

```python
from lexnext.review import review

result = review(text)  # a string, a Document, or a result of extract() with the kinds in NEEDS
for point in result.points:
    print(point.title, point.why)
    for quote in point.quotes:
        print("  ", quote.clause, quote.text)
```

    python -m lexnext.review contract.txt
    python -m lexnext.review contract.txt --format json --skip duplicate_number

It points at words worth reading and gives the exact quote. **It is no legal advice, and an empty list does not mean that a contract is fine.** It reads English contracts only.

## What it looks for

| Group | Checks |
|---|---|
| Contradictions | Words and figures that differ, two governing laws, a period that does not fit its dates, two times to pay an invoice, one term with two meanings, courts and arbitration for the same disputes |
| One-sided terms | Only one side has a limit on liability, gives an indemnity, can leave without a reason, can change the price or the terms, or can pass the contract on. Who promises to deal with nobody else, gets an exclusive right, accepts limits on competing, may be inspected without notice, or gives up what it makes |
| Money at risk | Liability without a limit, an indemnity for the other side's own negligence, high interest on late payment, failures with only one remedy, insurance that one side must hold |
| Time traps | Renewal by itself and the last day to stop it, silence that counts as a yes, a short time to sue, bans on competing or hiring after the end |
| Gaps | Blanks, attachments that are not there, wrong clause numbers, usual clauses that are missing |

`lexnext.review.CHECKS` lists the name of every check. Pass names in `skip=` to leave some out.

If you extract first, `lexnext.review.NEEDS` lists the kinds a review reads. `extract(text, locale="en", kinds=NEEDS)` takes about half the time of extracting everything.

## How to read a result

- `points` is what to read first. `doubtful` is what may well be nothing. Show the two apart.
- `weight` orders the list. It was set by hand and is no probability.
- `not_checked` says what was left out and why. Usual clauses are only looked for when the title shows what sort of contract it is and the text is long enough.
- `quotes` have positions in code points. They are empty only when the point is that something is missing.

## Why it stays quiet

A false alarm costs more than a missed point, so most checks give up when in doubt:

- A one-sided point needs every sentence on the subject to name the same single party. One sentence about "either party", or about someone who was not recognised, and nothing is said.
- Exclusive deals, competing, audits, insurance and ownership of work rest on the [key facts](../extractors/keyfacts/README.md), which miss some clauses and see others where there are none. A point is only made when the sentence also says plainly who is bound, and nothing is ever said to be missing.
- A usual clause is only called missing when neither its type nor any of its usual words are in the text.

So it misses a lot. It does not judge whether a term is fair or allowed by law.

## How often it is right

Each version was frozen and run once on contracts that were not used to write its rules. The AI model that wrote the rules then read every sure point against the contract. **No person has checked this.** Doubtful points were not counted.

| Contracts, 24 December 2026 | Sure points | Right | Partly right | Wrong | Contracts with none |
| --- | --- | --- | --- | --- | --- |
| Third version: another 100 filings of the same sort | 69 | 52 | 6 | 11 | 59 of 100 |
| Second version: 100 filings with the US regulator, mostly share awards, jobs, loans and share sales | 73 | 49 | 7 | 17 | 49 of 99 |
| First version: 60 commercial contracts from the test half of CUAD, 44 public ones from this project | 95 | 84 | 6 | 5 | 47 of 104 |

So expect more false alarms outside ordinary commercial contracts. In the third run the wrong points were jobs that both sides may leave (4), clauses called missing from a share option or a job taken for a commercial contract (4), limits on something other than liability (2) and an attachment of another document (1). All blanks, renewals, clauses with only one remedy and faults in numbering were right. The faults were worked on afterwards and those wrong points no longer appear, so the version you have now has not been measured on new contracts.

How much it misses was measured only for limits on liability, on 147 CUAD contracts that the rules were tuned on: of 171 passages that lawyers marked, it recognises 102. Most of the others say that one remedy is the only one, which a check of its own now covers, or set a time to sue.

In the first run, where CUAD's own labels could settle a point, they agreed: all 6 clauses it called missing on those subjects had no label, and all 12 renewals had one.
