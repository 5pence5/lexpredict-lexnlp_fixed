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
| One-sided terms | Only one side has a limit on liability, gives an indemnity, can leave without a reason, can change the price or the terms, or can pass the contract on |
| Money at risk | Liability without a limit, an indemnity for the other side's own negligence, high interest on late payment |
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
- A usual clause is only called missing when neither its type nor any of its usual words are in the text.

So it misses a lot. It does not judge whether a term is fair or allowed by law.

## How often it is right

The rules were frozen and run once on 104 contracts that were not used to write them: 60 from the test half of CUAD and 44 public contracts from this project. They gave 95 points. The AI model that wrote the rules read each one against the contract: 84 were right, 6 partly right and 5 wrong. **No person has checked this**, and the doubtful points were not counted.

Weakest were the bans after the end of a contract, with 2 of 5 right. The faults seen there were fixed afterwards, and the fixed rules have not been measured on new contracts. In 47 of the 104 contracts it found nothing sure. How much it misses was not measured.

Where CUAD's own labels could settle a point, they agreed: all 6 clauses it called missing on those subjects had no label, and all 12 renewals had one.
