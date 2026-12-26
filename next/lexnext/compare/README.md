# Comparing contracts by meaning

```python
from lexnext.compare import compare

result = compare(old_text, new_text)  # strings, or Documents from a reader
for change in result.substantive:
    print(change.new_clause, change.kind, change.direction, change.summary)
```

    python -m lexnext.compare old.docx new.docx --format html -o report.html

It reads Word, PDF and text files.

`--format` also takes `markdown` and `json`. The exit code is 1 when a change of substance was found, 0 when not.

## What it does

- **Matches clauses by content**, so they can be moved, renumbered, split or merged. `result.matches` holds the pairs.
- **Names each change**: amounts, percentages, time periods, dates, duties and rights, parties, scope, conditions, exceptions, standards such as "best efforts", governing law, definitions, and whole clauses or sentences. `direction` says which way it went.
- **Follows references.** "Clause 5" that became "clause 6" with the clause it points to is not a change. "Clause 5" that still says 5 but now points somewhere else is one, although no word changed.
- **Follows terms.** A party renamed throughout is one difference. When a definition changes, `result.impacts` lists the clauses that use it.
- **Compares against a template.** Filled-in blanks are not changes.

Every change has positions in both texts, in code points. `old` or `new` is `None` when that side has nothing.

Use `old_facts` and `new_facts` to supply results from `extract()`. The comparator checks the text of each result against its version. With individual facts it can only check that each quotation still matches at the given positions. A mismatch raises `ValueError`, since a price from the wrong version could hide a change.

### Amounts, units and dates

The comparator keeps the digits of a price even if the caller has lowered Python's decimal precision. It recognises signed amounts and percentages, including `-$100`, `$-100` and `negative 5%`. An adjacent currency helps it read groups such as `€1.234,56` and `1 000 USD`.

In tables with tabs or vertical bars between cells, a heading can supply the unit and scale. Under `Amount (CAD)`, a change from `500` to `($600)` is a decrease from CAD 500 to CAD −600. Parentheses enclosing a complete price or percentage in a table indicate a negative value. In a sentence, parentheses around a price leave its sign alone. Check the table legend when parentheses have a different meaning, and check figures in tables that lost their columns during reading.

A change from 5% to $5 is a `unit` change with direction `changed`. Neither value is treated as larger. A date labelled “Effective Date” counts as a contract date. A separate “Last updated” line is a revision stamp.

## What matters most, and to whom

```python
for change in result.ranked("Supplier"):  # what makes the Supplier worse off comes first
    print(change.importance, change.effects, change.summary)
```

`importance` runs from 0 to 1. `effects` names a party as `better` or `worse` off only where the words make it plain, such as a longer time to pay. It is empty for most changes. Both are estimates to sort by, not legal advice. On the command line, use `--party Supplier`.

## Redlined Word files

A redline already identifies the words that survived an edit. Pass them as `same` to tell the comparator which occurrence of a repeated phrase to follow. References can still lead to a different clause and a strike can change while the letters stay the same. Use the Word reader's `old`, `new` and `length` for each stretch.

```python
versions = read_versions("redline.docx")
result = compare(versions.old, versions.new, same=versions.same)
```

The stretches in `same` may come in any order. Overlaps must point to the same characters in both texts. Conflicting locations, different wording and positions outside the text raise `ValueError`.

### Words struck out or restored

Pass both `Document` objects to preserve formatting. For matching words in paired clauses, `compare` checks `emphasis.strike` down to individual characters. Striking out “not” in “shall not pay” produces a substantive `strike` change even though both texts still contain “not”. Its direction says whether the **strike** was added or removed. The values are `plain` and `struck`. The HTML report crosses out the affected text on the appropriate side.

A strike calls for review. Its legal effect depends on the document. `SecondLook` leaves it unrated because the plain text sent to the model cannot show the mark. Words added or removed altogether go through the usual wording comparison. Other emphasis such as bold and underline does not by itself count as a deletion.

## Three groups, so that nothing is hidden

| Property | Meaning |
|---|---|
| `substantive` with `explained=True` | A rule recognised a change of substance |
| `unexplained` | The words differ and no rule knows what that means. Read these |
| `neutral` | A rule recognised the same meaning in other words, or only layout |

`unexplained` is part of `substantive`. Pass `judge=` to have a person or a language model settle those.

## A second look by a language model

About half of what the rules report is only other wording. A language model can read each reported change again, say in one sentence what it does in practice, and rate from 0 to 9 how likely it alters the deal:

```python
from lexnext.ai.ollama import Ollama
from lexnext.compare import SecondLook, compare

result = compare(old_text, new_text, second_look=SecondLook(Ollama("your-model")))
for change in result.ranked():
    print(change.rating, change.in_practice, change.summary)
```

On the command line: `--second-look your-model`. Any model of `lexnext.ai` works. With Ollama on your own machine, no text leaves it.

- Changes rated 2 or lower are **set aside**, not removed. They stay in `substantive`, come last in `ranked()`, are listed by `result.set_aside`, and have their own part in the reports. Set the limit with `SecondLook(model, aside=...)`.
- What the rules call `neutral` is not looked at again.
- A change longer than the 900 characters shown to the model stays unrated. A reply outside the requested format leaves the change as the rules reported it.
- The comparator checks numbers, amounts, percentages, durations and dates against the two passages separately. It drops a sentence with an unsupported figure and never lets that reply put a change aside. This can reject a valid paraphrase. It cannot verify what the model says about the legal effect.
- The sentence is the model's reading. Check it against the words, which are always shown with it.

## Plugging in

- **Readers:** clauses and labels are taken from `Document.blocks`. Plain text is split by numbering and layout.
- **Extractors:** pass `extract()` results as `old_facts` and `new_facts` to use their values for money, percentages, dates, durations and numbers. Obligations say who is bound, and money terms and deadlines say what a value is for.

## Measured

All labels were written by an AI and not checked by a lawyer. The 22 pairs are real: 12 signed contracts with their restated versions and 10 published terms. Half were used to cut false alarms. The other half was only scored, before and after, and nobody looked at its text.

| 11 pairs not used for tuning, 123 changes | This package | Word-by-word diff |
|---|---|---|
| Changes reported | 97.6% | 98.4% |
| Reports that are changes of substance | 49% | 30% |
| False alarms | 172 | 475 |

- Changes that a rule named were right 63% of the time, and those left in `unexplained` 40%.
- `ranked()` puts real changes higher: of the first N reports, where N is the number of real changes, 65% were right.
- On the half used for tuning, 57% of reports were right.
- Layout: 33 contracts were compared with themselves after their lines were broken in four other ways. The right answer is no change. Over all 132 comparisons, 10 false changes were left, from 130 before this was worked on. These contracts were used for tuning.
- Who a change helps was read through by an AI on about 60 cases and then narrowed to plain ones. It has not been measured.

### The second look

Measured with Qwen3.5-35B-A3B, squeezed to 2 bits so that it fits in 16 GB of memory. It took 8 to 12 seconds for each change on 4 processor cores without a graphics card. The prompt and the limit of 2 were fixed on other pairs. Then the model ran once on 23 pairs whose text nobody had read.

| Unseen pairs | 12 newer pairs | 11 older pairs |
|---|---|---|
| Real changes set aside by mistake | 0 of 179 | 1 of 120 |
| False alarms before, and left after | 198, 171 | 172, 139 |
| Reports that are real changes, before and after | 57% to 61% | 49% to 55% |
| Real changes among the first N reports, before and after | 65% to 70% | 60% to 61% |

- So it is safe but modest: it takes away about one false alarm in six. The ratings of the others overlap too much with real changes to use a higher limit.
- The sentences have not been scored. Of 466 on the newer pairs, 6 held a figure from neither text and would be dropped. In a trial, one of 6 sentences misread who had to report a fault, so read them as a hint.
- Weaker on practice pairs: Qwen3.5 4B and 9B, Granite 4.2 3B, and small models made for judging whether one text follows from another.
- Showing the model one change at a time, without its neighbours, removed more false alarms but set aside 11 of 149 real changes. It is not used.
- In the reports, the same swap of a party or phrase in many places is one entry with its places. This was added after counting such repeats on the newer pairs, where 198 false entries became 123. On the older pairs it made almost no difference.

The rules were never compared with a commercial product. 300,000 characters of very repetitive text take about 4 seconds.

## Limits

- English only.
- It compares wording. It does not judge whether a change is good or bad for a party, and it is not legal advice.
- Whole sentences rewritten in new words are usually reported as unexplained.
- A clause that both moves and is rewritten beyond recognition shows as one removed and one added.
- These count as the same meaning although a lawyer may differ: "any" for "each" or "the", "clauses 3 and 8" for "clauses 3 or 8", tense, and a heading such as "Fees" that became "Estimated fees".
- Punctuation and layout are ignored, apart from sentence ends.
