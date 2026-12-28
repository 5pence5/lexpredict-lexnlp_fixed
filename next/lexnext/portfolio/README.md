# A folder of contracts in one spreadsheet

    python -m lexnext.portfolio contracts/ -o contracts.xlsx -l en-GB

This reads every Word, PDF, HTML and text file below `contracts/` and writes:

- `contracts.xlsx`, with one row for each contract
- `contracts.ics`, a calendar file with the days still to come, which Outlook, Google Calendar and Apple Calendar can open
- `contracts.progress.jsonl`, which remembers finished contracts

Nothing leaves the computer. PDF files need `pip install 'lexnext[pdf]'`, and scans need `lexnext[ocr]`. Only English contracts are read.

Give the country with `-l` when you know it. It decides whether 03/04/2026 is 3 April and which dollar "$" is.

## The workbook

| Page | What it holds |
| --- | --- |
| Contracts | One row for each file. Click a value to see the words it comes from |
| Worth a look | Risks and gaps, such as a limit on liability that only one side has. From the [contract review](../review/README.md) |
| Dates | Every day on which something falls due, the next one first |
| Sources | The sentence behind each value, with clause and page |
| Problems | Files that were not read, or only in part, and why |
| About | What the colours and columns mean |

A yellow cell holds a value to check, and the page Sources says why. A blue one is left blank in the contract. "Not found" means that the program did not find it. The contract may still say it.

`-o contracts.csv` writes a CSV file instead, with the state and the quote beside each value.

The review of risks and gaps misses a lot. **A contract with no points there is not proven to be fine.** Points marked "may be nothing" often are. `--no-review` leaves the review out, which makes a run somewhat shorter.

### Renewals

The column Ends gives the end of the first term. When a contract renews itself, the Dates sheet and the calendar show the next end still to come and the last day to stop the renewal. The first end may be certain. Check projected renewals and notice dates against the contract and any notices already sent. The program cannot tell whether the parties have ended the contract or when a notice counts as given.

If counting the first day would move the end by one day, the earlier estimate is used and flagged for review. When the order of a numeric date such as `03/04/2028` is unresolved, the report shows the possible readings. The calendar omits the unsettled end and reminders that depend on it.

Notice is counted back from the end of each renewed term in the units the contract uses. For example, one month and 30 days before 30 March 2027 both give 28 February. Before 30 April, they give 30 March and 31 March respectively. A calendar generated on the last day to give notice includes that day.

If a contract allows two automatic one-year renewals, the last notice is due before the second renewal starts. The final renewed term has an end date and no further notice. Options and renewals by mutual agreement require a decision before a later term can be assumed.

## Long runs

Changes to the reader or its settings can cause a fresh reading of all the contracts. Before upgrading, save a copy of the progress file alongside the old report if you need to keep a record of that reading.

- **Stopping.** Press Ctrl-C, or lose power, and run the same command again. Finished contracts are not read twice. The same goes for contracts added later.
- **Broken files.** A file that is damaged, crashes the reader or takes longer than `--timeout` (900 seconds) gets a row that says so. The others go on.
- **Speed.** Every processor core is used. `-w 2` uses two.
- **Copies.** Files with exactly the same content are read once, and their dates and risks are listed once.
- **Your changes.** Reruns refresh unchanged workbooks and calendars. If you edit one, the next report gets a numbered name such as `contracts (2).xlsx` or `contracts (2).ics`. Earlier exports without a check for edits are kept too. CSV files are never replaced.

The workbook and the progress file hold passages of the contracts. Keep them where the contracts may be kept.

Text from a contract can never run as a formula. In the workbook it is stored as text. In a CSV file, text that could start a formula gets an apostrophe in front, also after a semicolon or tab inside a cell, because some spreadsheets split there.

## From Python

<!-- no-run: needs a folder of contracts -->
```python
from datetime import date
from pathlib import Path

from lexnext.portfolio import calendar_file, events, read_contracts, to_workbook

if __name__ == "__main__":  # the processes need this guard
    today = date.today()
    found = read_contracts(["contracts/"], locale="en-GB", journal="contracts.progress.jsonl")
    for row in found.rows:
        print(row.file, row.cell("parties").shown, row.cell("law").state)
        for finding in row.findings or ():
            print("  ", finding.what, finding.why)
    Path("contracts.xlsx").write_bytes(to_workbook(found, today))
    Path("contracts.ics").write_bytes(calendar_file(events(found.rows, today), today))
```

When supplying `KeyDate` records, set `max_repeats` to the number of times a date
can move forward. For a notice, supply `ends` and set `notice_months` to the number
of calendar months to count back from the renewed end. Use zero for a fixed number
of days or weeks. For example, 29 days and one month before 29 March 2024 both give
29 February. Before 29 April they give 31 March and 29 March respectively.

## How good it is

The column "Ending it without a reason" was tested once on 110 CUAD contracts that its rules were not tuned on, against the answers of the people who marked them. It found the right in 36 of the 38 contracts that have one. It also named one in 13 of the 72 where nobody marked any. The other columns come from the extractors, whose guides give their scores.

## What it does not do

- It reads each file by itself. An amendment gets its own row and does not change the row of its contract.
- "Time to pay" and "Main amounts" choose among many candidates. Look at the quote before you rely on them.
- "Exclusivity", "Ban on competing", "New owner", "Who owns the work", "Warranty period" and "Promise not to sue" are always marked to be checked. In the [test against people's answers](../extractors/keyfacts/README.md), between about a quarter and two fifths of each stood in contracts where people had marked none.
- "First refusal" and "Warranty period" are often missed. In the same test, half or fewer of those that people marked were found.
- "One side" does not say which. The quote does.
- Dates that depend on something else, such as "30 days after delivery", are not in the calendar.
