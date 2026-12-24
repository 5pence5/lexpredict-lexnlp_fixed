# The wording in force after amendments

**Experimental.** It has not yet been shown to work well on contracts it was not tuned on. See [the scores](#how-well-it-works).

```python
from pathlib import Path
from lexnext.inforce import read_history, to_html

history = read_history(Path("supply.docx"), [Path("amendment-1.docx"), Path("amendment-2.docx")])
version = history.on("2024-06-30")  # or on() for every amendment

version.text  # the wording on that date
version.changes  # each change, with the amendment and the words that made it
version.unclear  # instructions that were NOT carried out, and why
version.clause("5.1")  # one clause
version.doubts("5.1")  # unclear instructions that may touch it
history.clause("5.1")  # that clause from signing until today
Path("supply.html").write_text(to_html(version, history))
```

    python -m lexnext.inforce supply.docx amendment-1.docx amendment-2.docx --on 2024-06-30 -o supply.html

The ending of the file sets the format: `.html`, `.md`, `.json`, `.txt` or `.docx`. The Word file has each amendment as tracked changes under its name, and what is unclear as comments. The exit status is 1 when a person has something to settle.

## What to rely on

- **Nothing is guessed.** An instruction that is conditional, vague, only marked in a copy, or does not fit the contract stays out of the text. It is listed in `unclear`, and the clause it may touch is marked.
- **Every word has a source.** `version.source(start, end)` gives the document and the position it was copied from. No wording is written by the program.
- **Do not use the text as final while `unclear` has entries.** Even with none, have a person check it: an instruction can be missed or misread.
- **Warnings** tell when an amendment seems to be missing from a numbered series, has no date, takes effect on conditions, or names a contract with another date.

`later` holds changes after the chosen date, `beside` terms that stand in an amendment only, and `other_documents` changes to another agreement.

An amendment whose date cannot be read is left out on any date, and a warning says so. Give the date with `dates={"amendment-1.docx": "2024-03-01"}`, or `--date amendment-1.docx=2024-03-01`.

## How well it works

Some companies file a contract, its amendments, and their own copy "as amended". That copy gives an answer nobody here wrote. The measure is how much of the new wording in it, in runs of eight words, also stands in our text.

| Contracts | Original amendment code | This version |
|---|---|---|
| 31 used to improve it | 47% | 67% |
| 28 kept closed, **first and only fair run** | **57%** | **49%** |
| The same 28 after fixing what they showed | 57% | 66% |
| 31 more, new, one run | 35% | 35% |

Read this with care:

- **No gain has been shown on unseen contracts.** The better figures are for contracts that were used to improve the rules.
- The fall to 49% came from one contract. A page saying "[See Attached]" was taken for the new contract and replaced all of it. A replacement that is far shorter than the contract, or that is for an agreement with another name, is now refused.
- The original code's 57% includes a contract that it wrongly replaced with the amendment itself, which this measure rewards. Of the wording that the parties kept, it lost 8.5% in the 28 contracts and 7.7% in the 31. This version loses 4.4% and 0.3%. Nearly all of the 4.4% is one contract that its amendment does replace as a whole.
- The 31 new ones were matched by loose rules. Many turned out to be letters or waivers beside an amended agreement, not a contract with its own amendments, so they say little either way. None was removed after the score.
- Much of what is missing is listed: in the 31 used for improvement, about four fifths stands under an instruction shown as unclear.
- All of these are US filings in English.

All three sets are now used up. A new claim needs new contracts.

Known gaps: changes shown only by underlining and striking out in a copy, sentences of a clause that has sub-clauses, clauses whose numbers were lost when the file was made, recitals, and renumbering.
