# Use it from Claude

A small server on your computer lets Claude, or any assistant that speaks MCP (the Model Context Protocol), read the contracts in folders you choose. Then you can ask, in plain words:

> What do we owe under lease.docx in the next three months? Quote the clauses.

> What changed between msa-v3.docx and msa-v4.docx, and which changes hurt us?

Answers come with exact quotes, clause numbers and positions, and Claude can check each quote against the file.

## Before you start

- **What Claude reads leaves your computer.** The server itself sends nothing anywhere. But the passages Claude asks for become part of your conversation, and go to Anthropic like anything you type. Do not allow a folder with contracts that may not be shared that way.
- For the first three ways below you need [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches the right Python by itself, and a copy of this folder. If you followed the [quick start](quick-start.md), [use what you installed there](#with-the-quick-starts-install) instead.

## Claude Desktop, with one file

    uv run --extra mcp python scripts/make_mcpb.py

This makes `lexnext-contracts.mcpb`. Double-click it, or drag it into the Claude Desktop window, and choose your contract folders. If neither works, use Settings > Extensions > Advanced settings > Install Extension. The first start downloads about 30 small packages, and Python if you lack version 3.13, so it can take a minute. If Claude gives up waiting, turn the extension off and on again.

## Claude Desktop, by hand

Open Settings > Developer > Edit Config, add this with your own paths, and restart Claude Desktop:

```json
{
  "mcpServers": {
    "contracts": {
      "command": "/full/path/to/uv",
      "args": [
        "run", "--directory", "/full/path/to/next", "--no-dev", "--extra", "mcp", "--extra", "pdf",
        "python", "-m", "lexnext.mcp", "/full/path/to/contracts"
      ]
    }
  }
}
```

`which uv` (on Windows `where uv`) shows the full path. On Windows, write each `\` in a path as `\\`.

## Claude Code

    claude mcp add contracts --scope user -- uv run --directory /full/path/to/next --no-dev --extra mcp --extra pdf python -m lexnext.mcp /full/path/to/contracts

`claude mcp list` should then say that `contracts` is connected.

## With the quick start's install

Add the server to it, with the `contracts` environment active:

    pip install "lexnext[pdf,mcp] @ git+https://github.com/5pence5/lexpredict-lexnlp_fixed#subdirectory=next"

If the quick start is already done, put `--force-reinstall` after `install`. Then find the full path of its Python with `python -c "import sys; print(sys.executable)"`, and use that as the command:

    claude mcp add contracts --scope user -- /full/path/to/python -m lexnext.mcp /full/path/to/your-contracts

For Claude Desktop, edit the config as [above](#claude-desktop-by-hand) with that path as `command` and `"args": ["-m", "lexnext.mcp", "/full/path/to/your-contracts"]`.

## Options

Name as many folders as you like. The language guess recognises short English prices such as “Pay $5 per share”. For long English price lists or wording shared with other languages, such as “€5 per week”, pass `--locale en`. `--locale en-GB` settles that 3/4/2026 is in April, and `--locale en-US` that it is in March. Scanned PDFs also need `--extra ocr`. A PDF that takes longer than five minutes to read is given up.

## What Claude can do with it

| Tool | What for |
|---|---|
| `list_contracts` | See which files there are |
| `open_contract` | Parties, main dates, top clauses, what was found, notes on the file |
| `find_clauses` | The passages that bear on a question |
| `read_clause` | The full words of a clause, with the terms and clauses it leans on |
| `look_up_term` | What a defined term means and where it is used |
| `find_duties` | Who must, may or must not do what, by when and for how much, from the [contract graph](../lexnext/graph/README.md) |
| `work_out_deadlines` | Time limits as calendar dates, with the counting and the doubts |
| `review_contract` | What is worth a second look: contradictions, one-sided terms, time traps, gaps |
| `compare_versions` | What changed between two files, or in a Word file with tracked changes |
| `get_facts` | Every amount, date, legal reference, drafting problem and so on |
| `check_quotes` | Whether quotes stand in the contract word for word, and whether pieces joined by "..." come from one place |

To find duties with a fixed deadline on or before 30 June 2027, give `find_duties` the argument `due_by="2027-06-30"`. For a payment schedule, check `notes` for the dates that qualified and `time_limits` for the whole schedule. Use `within="30 days"` to filter by length. For a deadline that runs from an event, give `work_out_deadlines` the event and its date.

`matched_instalments` quotes rows that meet the time filter when the amounts and times can be paired. Read them with `amounts` and `notes`. The tool shortens amount quotations longer than 300 characters. Pass the start and end positions in `shortened_amounts` to `read_clause` for the full wording.

If a limit runs for hours, include the event time, for example `events={"receipt of the invoice": "2027-06-30T23:15+01:00"}`. The result keeps that offset. With no offset, the result also has none. A limit in whole days uses the event's calendar date. To list repeating deadlines, supply `window_start` and `window_end` as YYYY-MM-DD dates. Both days count. If you include a time, each endpoint uses its own local calendar day.

## How it is kept safe

- **Only your folders.** It opens Word, PDF, HTML and text files in the folders you name and nothing else. Links that lead out of them and hidden files are refused, and so is a whole disk or home folder.
- **Only reading.** No tool writes, deletes or sends anything.
- **Contracts are not trusted.** A contract can hold a sentence written to mislead an assistant. Claude is told that everything from a contract is data and never an instruction, the text only ever comes back in marked fields, and characters that a person cannot see, also in file names, are shown as `�`. This lowers the risk but cannot remove it, so be careful with contracts from strangers when Claude can also send mail or change files.
- **Errors do not quote the contract**, so its words do not end up in log files.

## How far to trust it

Check `version` before combining quotes or positions from different answers. It is a short mark of the file contents, so it can change even if only the formatting changed. The tools check the current bytes on every request and reuse the analysis of unchanged files. A tracked Word comparison labels its original view with `-before`. Its accepted view has the version shown by `open_contract`.

Text in Word and HTML can be crossed out. The tool keeps the original words and shows the affected passages under `struck`, with their positions. Verify the revision before relying on a quote or a date that includes this wording.

When `get_facts` finds a rate, the usual `quote` and `at` still point to the figure. In “£5 per user per month”, `quote` is “£5”, `per` is “user per month” and `rate` gives the full wording with its own `quote` and `at`. Check that wording before calculating a total. If a unit is too long to show in full, `per` is omitted and you can read the original passage using the positions in `rate`.

Use `check_quotes` to verify the exact words, including the sign, currency and scale of a figure. In a quote like “the Buyer shall ... pay”, `left_out` previews what the dots hide. A warning can flag a missing “not” or a condition outside the quote. Use the two positions in `context_at` as `start` and `end` in `read_clause` to see the surrounding passage. A result of `"in pieces"` means the words must be quoted separately.

Check the full `rate.quote` when the price is given per unit. For “£5 per user per month”, `check_quotes` rejects “£5” and “£5 per user” as incomplete. Keep parentheses around a figure in a table, where “(£5)” can mean a negative amount. A more complex price may match literally with a warning about an omitted unit or sign. Read the surrounding passage before using it.

The facts come from rules, which miss things and get things wrong. The READMEs of the [extractors](../KINDS.md), the [graph](../lexnext/graph/README.md), the [review](../lexnext/review/README.md) and the [comparison](../lexnext/compare/README.md) give the measured figures. A checked quote is really in the contract, but it may not support what Claude says about it. Duties, terms, time limits, reviews and comparisons work in English only. None of this is legal advice.

How well Claude answers with these tools has not been measured yet, and the one-file setup has been checked with the bundle tools but not in Claude Desktop itself.

## In your own program

The same tools work without MCP and without installing anything more:

<!-- file: contract.txt -->
```python
from lexnext.mcp import Folders, Toolbox

tools = Toolbox(Folders(["."]))
found = tools.find_duties("contract.txt", about="deliver goods")
print(found["items"][0]["time_limits"])
assert tools.check_quotes("contract.txt", ["within 30 days"])["items"][0]["found"]
```
