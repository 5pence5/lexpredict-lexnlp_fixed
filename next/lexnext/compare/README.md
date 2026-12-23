# Comparing contracts by meaning

```python
from lexnext.compare import compare

result = compare(old_text, new_text)  # strings, or Documents from a reader
for change in result.substantive:
    print(change.new_clause, change.kind, change.direction, change.summary)
```

    python -m lexnext.compare old.txt new.txt --format html > report.html

`--format` also takes `markdown` and `json`. The exit code is 1 when a change of substance was found, 0 when not.

## What it does

- **Matches clauses by content**, so they can be moved, renumbered, split or merged. `result.matches` holds the pairs.
- **Names each change**: amounts, percentages, time periods, dates, duties and rights, parties, scope, conditions, exceptions, standards such as "best efforts", governing law, definitions, and whole clauses or sentences. `direction` says which way it went.
- **Follows references.** "Clause 5" that became "clause 6" with the clause it points to is not a change. "Clause 5" that still says 5 but now points somewhere else is one, although no word changed.
- **Follows terms.** A party renamed throughout is one difference. When a definition changes, `result.impacts` lists the clauses that use it.
- **Compares against a template.** Filled-in blanks are not changes.

Every change has positions in both texts, in code points. `old` or `new` is `None` when that side has nothing.

## Three groups, so that nothing is hidden

| Property | Meaning |
|---|---|
| `substantive` with `explained=True` | A rule recognised a change of substance |
| `unexplained` | The words differ and no rule knows what that means. Read these |
| `neutral` | A rule recognised the same meaning in other words, or only layout |

`unexplained` is part of `substantive`. Pass `judge=` to have a person or a language model settle those.

## Plugging in

- **Readers:** clauses and labels are taken from `Document.blocks`. Plain text is split by numbering and layout.
- **Extractors:** pass `extract()` results as `old_facts` and `new_facts` to use their values for money, percentages, dates, durations and numbers.

## Measured

All labels were written by an AI and not checked by a lawyer. "Right" means that a report is a labelled change of substance.

| Test pairs | | This package | Word-by-word diff |
|---|---|---|---|
| 22 real pairs, first run, nothing tuned on them: 12 signed contracts with their restated versions, 10 published terms | Changes reported | 97.5% | 99.0% |
| | Reports that are right | 25% | 23% |
| 11 older pairs, 8 of them with edits made to imitate negotiation | Changes reported | 97.6% | 95.3% |
| | Reports that are right | 52% | 25% |

**On real contracts this version raises about as many false alarms as a word diff.** Many come from files that break their lines in different places. Changes that a rule named were right 34% of the time there. The rules were never compared with a commercial product.

300,000 characters of very repetitive text take about 3 seconds.

## Limits

- English only.
- It compares wording. It does not judge whether a change is good or bad for a party, and it is not legal advice.
- Whole sentences rewritten in new words are usually reported as unexplained.
- A clause that both moves and is rewritten beyond recognition shows as one removed and one added.
- These count as the same meaning although a lawyer may differ: "any" for "each" or "the", "clauses 3 and 8" for "clauses 3 or 8", tense, and a heading such as "Fees" that became "Estimated fees".
- Punctuation and layout are ignored, apart from sentence ends.
