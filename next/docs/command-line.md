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

## The wording in force after amendments

    python -m lexnext.inforce contract.docx amendment-1.docx amendment-2.docx --on 2026-01-31 -o now.html

List the amendments oldest first. Without `--on`, all of them are applied. `--clause 5.1` shows one clause over time. The ending of the output file sets the format: `.html`, `.md`, `.json`, `.txt`, or `.docx` with tracked changes.

Exit status 1 means that a person has to settle something: an instruction was unclear, so it was listed and not carried out. [More about it](../lexnext/inforce/README.md).
