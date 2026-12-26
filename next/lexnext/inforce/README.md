# The wording in force after amendments

**Experimental.** Amendments that mark their changes in a copy of the contract did well on contracts kept aside. For amendments that describe their changes in words, about half of the new wording is put in place. See [the scores](#how-well-it-works).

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
history.clause("5.1")  # that clause from signing through all dated changes
history.clause("5.1", through="2024-06-30")  # stop at the end of that day
Path("supply.html").write_text(to_html(version, history))
```

    python -m lexnext.inforce supply.docx amendment-1.docx amendment-2.docx --on 2024-06-30 -o supply.html

The ending of the file sets the format: `.html`, `.md`, `.json`, `.txt` or `.docx`. The Word file has each amendment as tracked changes under its name, and what is unclear as comments. The exit status is 1 when a person has something to settle.

The HTML and Word redlines compare the signed text with the wording on the chosen day. For example, if a fee went from $50 to $54 and then to $57, the redline replaces $50 with $57. The history keeps both instructions. In the contract body of the Word file, accepting all changes gives the chosen wording and rejecting them gives the starting wording. Word uses paragraphs for line endings and replaces characters that XML cannot store. Original layout is not retained.

## What to rely on

- **Nothing is guessed.** An instruction that is conditional, vague, or does not fit the contract stays out of the text. It is listed in `unclear`, and the clause it may touch is marked.
- **Another agreement is left alone.** An amendment whose title names a different agreement changes nothing.
- **Every word has a source.** `version.source(start, end)` gives the document and the position it was copied from. No wording is written by the program.
- **Do not use the text as final while `unclear` has entries.** Even with none, have a person check it: an instruction can be missed or misread.
- **Warnings** tell when an amendment seems to be missing from a numbered series, has no date, takes effect on conditions, or names a contract with another date.

For a change to a definition, check the term and the clause together. A party alias in the opening paragraph is not a standalone definition. If the name has already changed, the definition belongs to a different numbered clause, or its extent is unclear, the instruction needs a person. A definition in an unnumbered list can still be found by its name. Check the source wording for incomplete lists and unusual numbering.

## Changes marked in a copy

Many amendments say "delete the stricken text and add the double-underlined text" and attach the whole contract, marked. From a Word or HTML file those marks are read, and each change is made and traced one by one:

- A change is placed by the words around it. When they are not in the contract, or are there more often than in the copy, it is listed in `unclear`.
- When fewer than four fifths of the changes find a place, the copy itself becomes the text, as one change with a note. A copy that hardly resembles the contract is refused.
- Where the copy differs from the contract without a mark, the contract stays as it is, and a note on the change counts those places. Usually an earlier amendment is missing.
- Text and PDF files do not keep the marks. Such an amendment is listed in `unclear`.

`later` holds changes after the chosen date, `beside` terms that stand in an amendment only, and `other_documents` changes to another agreement.

An amendment whose date cannot be read is left out on any date, and a warning says so. Give the date with `dates={"amendment-1.docx": "2024-03-01"}`, or `--date amendment-1.docx=2024-03-01`.

An instruction that names a later day waits until that day. It acts on the wording then in force, including changes made by intervening amendments. Instructions due on the same day follow the order of the files and then the order in each file. A change cannot take effect before its amendment here. Check any intended retroactive effect separately.

Use `--clause '5.1' --on 2024-06-30` for the history of that clause through 30 June. The history includes the instruction that deleted a clause and lists same-day changes together, even if one replaced the words of another. Undated amendments are left out of a clause history. Check `history.warnings` or the warnings on standard error.

## How well it works

### Changes marked in a copy

104 filed amendments from 56 companies, with the contract each one changes, were kept aside and scored once with the finished code:

| What happened | Amendments | Marked new wording that is in our text |
|---|---|---|
| Changes made one by one | 58 | 92% (90% as the mean of the amendments) |
| Copy taken as a whole | 28 | All, by definition |
| Copy refused | 4 | None |
| Marked copy not found | 14 | None |

- Where changes were made one by one, 8% of the struck wording was still there, and 0.03% of the wording that stays was lost.
- On the 113 amendments used to build it, the first figure was 87%.
- The answer comes from the same marks that the program reads, so this shows that changes land in the right place, not that the marks were read correctly. For that, four contracts had a later marked copy, whose old wording is the parties' own record of the earlier changes. Of the marked changes it confirms, 93% were in our text. Three of those four contracts were used to build the program.
- After the run, "lined out" was added as a way to say struck out, which finds 4 of the 14 copies that were missed, and a change whose surroundings occur twice is no longer placed. The table was not changed.

### Changes described in words

Some companies file a contract, its amendments, and their own copy "as amended". That copy gives an answer nobody here wrote. The measure is how much of the new wording in it, in runs of eight words, also stands in our text.

63 contracts with 312 amendments were kept closed and scored once with the finished rules. The version before is scored on the same contracts:

| 63 contracts, closed until the end | Version before | This version |
|---|---|---|
| New wording that is in our text | 49% | **56%** |
| The same, as the mean of the contracts | 47% | 52% |
| Wording the parties kept that got lost | 5.1% | **0.8%** |
| Wording we added that the later copy has too | 58% | 61% |

Read this with care:

- **The gain is real but moderate.** Drawing the 63 contracts again at random puts it between 4 and 11 points for all wording together, and between 1 and 9 for the mean. 21 contracts came out better and 4 worse.
- **Nearly half of the new wording is still not put in place.** Part of it is listed under `unclear`. Part cannot be had: the later copy often holds changes from amendments that are not in the set, so 100% is out of reach. For the same reason some of the 39% that the copy does not have is right, and was changed again later.
- Less wording is lost mainly because an amendment is no longer applied to another agreement. Deals come with many papers between the same parties, and an amendment to the guarantee must not change the loan. When both titles say what they are and share no telling word, nothing is changed and the reason is listed.
- The documents were matched by title, date and parties before the score, and none was removed after it. A few are still not a real family.
- All are US filings in English.

These contracts are now used up. A new claim needs new ones. An earlier version, on sets matched less strictly, showed no gain on unseen contracts.

Known gaps: marks in PDF files, clauses whose numbers were lost when the file was made, recitals, renumbering, and changes that only describe an effect.
