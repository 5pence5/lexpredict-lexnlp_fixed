# Command line

    lexnext contract.docx --format summary     a short overview, best to start with
    lexnext contract.docx                      everything found, as a table
    lexnext contract.txt --kinds money,date    only some kinds
    lexnext contracts/ --format csv -o out.csv every readable file in a folder
    cat contract.txt | lexnext -               read from standard input
    lexnext --list                             what can be found, and in which languages

Without installing, use `python -m lexnext`.

- **Positions** in the table are line and column. CSV and JSON also have the exact start and end.
- **`--format`** is `table`, `summary`, `json`, `jsonl` (one document per line) or `csv`.
- **`-o out.csv`** writes to a file. The ending `.csv`, `.json` or `.jsonl` sets the format if you do not. A CSV file is one that Excel opens with "£" and "é" intact. To read it in Python, use `encoding="utf-8-sig"`.
- **`--encoding cp1252`** reads text files that older Windows programs saved.
- **`--models folder`** also uses the [small models](models.md#the-small-models-made-for-this-package) in a folder.
- **`--min-confidence 0.9`** keeps only results with a measured confidence of at least that.
- **`--timeout 30`** gives up on a document after 30 seconds and carries on with the next.
- **Problems** go to standard error, so they never mix with the results.
- **Exit status** is 0 when all went well, 1 when some file could not be read or fully processed, and 2 for wrong arguments.

In a folder, a file that cannot be read, or is in a language that nothing here reads, is named on standard error. The others still go through.

Give `-o` a name separate from all the inputs, including files found in a folder. The extraction, comparison and amendment commands write a temporary file beside the report and replace the report when writing succeeds. If no input opens, or you interrupt the run, the previous report stays in place. A partial batch still writes the results it could read.

CSV cells that a spreadsheet could take for a formula start with an apostrophe.

## A spreadsheet of many contracts

    python -m lexnext.portfolio contracts/ -o contracts.xlsx

This gives one row for each contract, the words behind each value, and a calendar file of coming dates. See [its guide](../lexnext/portfolio/README.md).

## Compare two versions

    python -m lexnext.compare old.docx new.docx --format html -o report.html

`--party Buyer` puts what is worse for the Buyer first. [More](../lexnext/compare/README.md)

## Ask a question

    python -m lexnext.ai contract.docx "Who pays for delivery?" --ollama gemma4:e4b-it-qat

This needs [a model on your computer](models.md#ask-questions-in-your-own-words).

## The wording in force after amendments (experimental)

    python -m lexnext.inforce contract.docx amendment-1.docx amendment-2.docx --on 2026-01-31 -o now.html

List the amendments oldest first. Without `--on`, all of them are applied. `--clause 5.1` shows one clause over time. The ending of the output file sets the format: `.html`, `.md`, `.json`, `.txt`, or `.docx` with tracked changes.

Exit status 1 means that a person has to settle something: an instruction was unclear, so it was listed and not carried out. [More about it](../lexnext/inforce/README.md).
