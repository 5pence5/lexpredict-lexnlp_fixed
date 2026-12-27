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

## Ask about duties locally

This experimental reader uses English rules. It runs on your computer with the standard installation. Start with an invented agreement.

    python -m lexnext.graph --demo

The Buyer owes $500 within 14 days. The Seller owes a $25 refund within 7 days. The third question asks what the Buyer must pay within 10 days, so neither amount matches.

    python -m lexnext.graph contract.docx -q "What must the Seller deliver?" -q "When must the Buyer pay?"
    python -m lexnext.graph contract.docx --parties
    python -m lexnext.graph contract.docx --as-party PARTY_ID -q "What must we pay?"
    python -m lexnext.graph contract.docx --show-remedies -q "What must the Seller deliver?"
    python -m lexnext.graph contract.docx --json < questions.txt > answers.jsonl

Replace `PARTY_ID` with an ID from `--parties` for the same text. You can also run `python -m lexnext.graph contract.docx` and type a question per line. A blank line ends an interactive session. With redirected input, empty lines are skipped. The contract is read once per session.

`--show-remedies` looks for the consequences of breaching each obligation or prohibition in the answer. It keeps the same matches and works with `--json`. Ask about a specific failure directly to search by that failure.

**Check every answer against the contract.** A missing answer can mean the reader missed a duty. A match may omit a condition, and a suggested remedy may concern another duty. [How the reader works](../lexnext/graph/README.md).

Add `--json` for one record per question. Each includes the question, the answer, any reading issues and the SHA-256 of the reader's UTF-8 text. A quote uses character positions in that text, starting at zero and excluding the end. Keep the exact line endings. In an answer, `unnamed` holds duties whose actor could not be established. A consequence with `stated: false` is a passage to check. Even a stated link needs review. Output can contain sensitive contract text.

To use a saved search with the Python API, read its complete query with `Query.from_dict(row["answer"]["query"])`. Check `text_sha256` against the original reader text and use the same graph. A saved query can contain part or all of the question.

An answered or unanswered search exits with status 0. Status 1 indicates a processing error and 2 indicates invalid arguments or input. For PDFs install the `pdf` extra. Scans need readable text first.

## Ask a question

    python -m lexnext.ai contract.docx "Who pays for delivery?" --ollama gemma4:e4b-it-qat

This needs [a model on your computer](models.md#ask-questions-in-your-own-words).

## The wording in force after amendments (experimental)

    python -m lexnext.inforce contract.docx amendment-1.docx amendment-2.docx --on 2026-01-31 -o now.html

List the amendments oldest first. Without `--on`, all of them are applied. `--clause 5.1` shows one clause over time. The ending of the output file sets the format: `.html`, `.md`, `.json`, `.txt`, or `.docx` with tracked changes.

Exit status 1 means that a person has to settle something: an instruction was unclear, so it was listed and not carried out. [More about it](../lexnext/inforce/README.md).
