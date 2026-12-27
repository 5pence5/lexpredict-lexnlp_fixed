# Quick start

From nothing to facts from your own contract, in about five minutes. It runs on Windows, macOS and Linux, and nothing you read with it leaves your computer.

## 1. Install

You need [Python 3.13 or later](https://www.python.org/downloads/). `python --version` tells you what you have. The package is not on PyPI yet, so this installs it from GitHub, which needs [Git](https://git-scm.com/downloads) too.

macOS and Linux:

    python3 -m venv contracts
    source contracts/bin/activate
    pip install "lexnext[pdf] @ git+https://github.com/5pence5/lexpredict-lexnlp_fixed#subdirectory=next"

Windows (PowerShell):

    py -m venv contracts
    contracts\Scripts\Activate.ps1
    pip install "lexnext[pdf] @ git+https://github.com/5pence5/lexpredict-lexnlp_fixed#subdirectory=next"

`[pdf]` adds the one package that PDF files need. For scanned pages write `[pdf,ocr]` instead. If PowerShell will not run the activation script, leave that line out and write `contracts\Scripts\python -m pip install ...` and `contracts\Scripts\lexnext ...`.

## 2. Read a contract

Give it a Word (.docx), PDF, web page (.html) or text file:

    lexnext your-contract.docx --format summary

No contract at hand? Save [this made-up one](../examples/supply-agreement.txt) as `supply-agreement.txt`. This is what it gives:

<!-- output of the command -->
```console
$ lexnext supply-agreement.txt --locale en-GB --format summary
At a glance
       Title: SUPPLY AGREEMENT
  6.1  Governing law: England and Wales
  5.1  Ends: 31 March 2030
         “This Agreement starts on 1 April 2027 and ends on 31 March 2030.”
  5.2  Ending it without a reason: any side may, with 90 days of notice
  5.3  Passing it on: only with consent, for the Supplier

Parties
  (1)  Harbour Mills Limited (Supplier), number 01234567
  (2)  Northgate Bakeries plc (Buyer)

Dates
       1 March 2027: date of the contract
  5.1  1 April 2027: takes effect
  5.1  31 March 2030

Money
  3.1  £12,500 per month: price
  3.3  4% per year: interest
  4.1  the greater of £150,000 and 120% of the Fees: liability, at most

Time limits
  2.1  10 Business Days after each order: The Supplier shall deliver the Goods within 10 Business D…
  3.2  30 days after receipt of the invoice: The Buyer shall pay each invoice within 30 days after…
  5.2  90 days' written notice: Either party may terminate this Agreement by giving 90 days' writte…

Must
  2.1  The Supplier shall deliver the Goods within 10 Business Days after each order
  3.1  The Buyer shall pay the Supplier £12,500 per month
  3.2  The Buyer shall pay each invoice within 30 days after receipt of the invoice

Must not
  5.3  The Supplier must not assign this Agreement without the Buyer's consent

May
  2.2  The Buyer may reject any Goods that do not comply with clause 1.3
  5.2  Either party may terminate this Agreement by giving 90 days' written notice

Not obliged, or liability limited
  4.1  The Supplier's total liability under this Agreement shall not exceed the greater of £150,000…

Laws and cases named
  4.2  Unfair Contract Terms Act 1977

Worth a closer look
  4.1  Only Supplier’s liability is limited. No limit was found for the other side, so its liability
       may have no ceiling.
  5.3  Only Supplier may not pass the contract on without consent. No such limit was found for the
       other side, so Supplier could find itself dealing with someone it did not choose.
  1.3  Not in this text: Schedule 1. The contract relies on it. Ask for it if it was not sent. It
       may hold terms.
  Rules found these, and some will be wrong. It is no legal advice, and a short list does not mean
  that the contract is fine.

Drafting that may be wrong
  6.2  Clause 7.4 does not exist in this document.
```

The number in front of a line is its clause. Where a sentence binds two people or holds a list, a line names who, then what they do, then the conditions in brackets. A long contract shows the first ten lines of each part. `--format table` (the default) lists everything with its line and column.

"At a glance" gives the answers that people ask of every contract, and leaves out a line when it found nothing. Below the end, the renewal and the notice for it stand the contract's own words, so that you can check them at once: these are the lines that cost most when they are wrong. "Worth a closer look" points at risks and gaps. Rules find them, and [some are wrong](../lexnext/review/README.md#how-often-it-is-right). `python -m lexnext.review your-contract.docx` shows the exact words behind each.

**Read this as a guide to the contract, not in place of it.** Things are missed and misread, and a part that is not there does not mean that the contract is silent. [How often](#how-reliable-is-it) is below.

**Say the country if you know it.** Without `--locale` the language is worked out from the text, and English is then read the American way: 1/2/2027 is 2 January, and "$" is US dollars unless the text says otherwise. `en-GB` makes it 1 February, and `en-AU` makes "$" Australian. The overview shows both readings of such a date.

More in [Command line](command-line.md), such as whole folders and files for Excel.

## 3. Use it from Python

<!-- file: supply-agreement.txt -->
```python
from lexnext import extract, open_document

contract = open_document("supply-agreement.txt")
result = extract(contract, locale="en-GB")

for party in result.of_kind("party"):
    print(party.value.name)
for found in result.of_kind("money"):
    print(found.text, found.value)
```

<!-- output -->
```text
Harbour Mills Limited
Northgate Bakeries plc
£12,500 MoneyValue(amount=Decimal('12500'), currency='GBP')
£150,000 MoneyValue(amount=Decimal('150000'), currency='GBP')
```

- `print(summarize(result))` shows the overview from step 2. `summarize` comes from `lexnext` too.
- `extract` takes a document or plain text, **not** the name of a file. `open_document` reads the file.
- `kinds=["money", "date"]` looks only for those, which is faster. `lexnext --list` or `supported()` shows every kind.
- If the text is too short to tell its language, or nothing can read that language, you get an error that says so.

## What each result holds

| Field | Meaning |
|---|---|
| `kind` | What it is, such as `money` |
| `text`, `start`, `end` | The exact words and where they are: `contract.text[start:end] == text` |
| `value` | The meaning as a typed value, or `None` if it could not be settled |
| `alternatives` | Other valid readings, when the text is ambiguous |
| `parts` | Named pieces, such as who must do something |
| `confidence` | The measured chance of being right, or `None` if nobody has measured it |
| `provenance` | Which extractor, version and rule found it |

`result.relations` holds the links between results, and `result.issues` anything you should know about.

## How reliable is it?

A final test ran once, on 31 contracts that had been kept back. **AI wrote the labels and no person has checked them, so these figures are agreement with AI, not accuracy.** 100 means the same finds at exactly the same positions. The range is where 95% of the results fall when contracts are drawn again.

| | Score (F1) | Range |
|---|--:|---|
| Dates | 95 | 86 to 100 |
| Percentages | 94 | 83 to 98 |
| Lengths of time | 92 | 84 to 98 |
| Defined terms | 83 | 72 to 89 |
| Amounts of money | 69 | 40 to 91 |
| Duties, rights and bans, of the right kind | 59 | 54 to 64 |
| Time limits | 58 | 50 to 63 |
| Parties | 45 | 30 to 57 |

So check parties, time limits and duties in the text. [Optional models](models.md) find more of these three.

"At a glance" was tried once on 90 other contracts from US filings, which nobody had worked on. Half were picked because they speak of renewal. **Here too AI wrote the answers and no person has checked them.**

| | Contracts that say it | Right | Partly | Wrong | Missed | Shown, but the contract says nothing |
|---|--:|--:|--:|--:|--:|--:|
| Title | 90 | 57 | 22 | 4 | 7 | 0 |
| Governing law | 71 | 64 | 3 | 0 | 4 | 3 |
| When it ends | 56 | 35 | 6 | 5 | 10 | 4 |
| When it ends, with an [optional model](models.md) that is not published yet | 56 | 42 | 7 | 4 | 3 | 7 |
| Whether it renews | 30 | 18 | 6 | 1 | 5 | 6 |
| How long before the end to give notice | 19 | 15 | 0 | 0 | 4 | 1 |
| Last day to give that notice | 16 | 9 | 0 | 0 | 7 | 1 |

"Partly" is a title cut short, or a detail that is missing or wrong, such as the length of a renewal. The end is the line to look up yourself. On two earlier sets of the same kind, slightly older versions got it right in only 28 and 29 of 56 contracts, so expect somewhere between half and two thirds. **Never rely on the last day for notice without reading the clause.**

## If something goes wrong

| Message | What to do |
|---|---|
| `requires a different Python` | Install Python 3.13 or later, and make the `contracts` folder again with it |
| `reading PDF files needs one more package` | Run the `pip install` line that it shows |
| `is not UTF-8 text` | Add the encoding it suggests: `--encoding cp1252`, or `open_document(path, encoding="cp1252")` |
| `cannot read .doc files` | Open the file in Word or LibreOffice and save it as .docx |
| `the text does not settle its language` | Add `--locale en`, or `locale="en"` |
| `this looks like the name of a file` | Use `extract(open_document(path))`. With `locale=` this is in `result.issues`, and the result is empty |
| `there is no text in it` | The file is empty or a scan. For scans install `[pdf,ocr]` |

## Where next

- **Many contracts?** `python -m lexnext.portfolio contracts/ -o contracts.xlsx` puts a folder in [one spreadsheet](../lexnext/portfolio/README.md), with a calendar of what is due.
- **Questions about duties?** Try `python -m lexnext.graph --demo` for an experimental [local search with quotes](command-line.md#ask-about-duties-locally).
- **Questions in plain words?** [Let Claude read them](assistants.md) on your computer.
- [Everything you can do](README.md), on one page.
- [Worked examples](examples.md) for Python: who must do what, due dates, liability caps, two versions compared.
- [Coming from LexNLP 2.x](migrating-from-2.md)
