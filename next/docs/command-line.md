# Command line

    lexnext contract.docx                      everything found, as a table
    lexnext contract.txt --kinds money,date    only some kinds
    lexnext contracts/ --format csv -o out.csv every readable file in a folder
    cat contract.txt | lexnext -               read from standard input
    lexnext --list                             what can be found, and in which languages

Without installing, use `python -m lexnext`.

- **Positions** in the table are line and column. CSV and JSON also have the exact start and end.
- **`--format`** is `table`, `json`, `jsonl` (one document per line) or `csv`.
- **`--min-confidence 0.9`** keeps only results with a measured confidence of at least that.
- **`--timeout 30`** gives up on a document after 30 seconds and carries on with the next.
- **Problems** go to standard error, so they never mix with the results.
- **Exit status** is 0 when all went well, 1 when some file could not be read or fully processed, and 2 for wrong arguments.

CSV cells that a spreadsheet could take for a formula start with an apostrophe.

## A spreadsheet of many contracts

    python -m lexnext.portfolio contracts/ -o contracts.xlsx

This gives one row for each contract, the words behind each value, and a calendar file of coming dates. See [its guide](../lexnext/portfolio/README.md).
