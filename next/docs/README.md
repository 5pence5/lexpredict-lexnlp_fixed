# Documentation

Start with the [quick start](quick-start.md): install it and read your own contract in five minutes. After that, everything below works.

## What do you want to do?

| I want to | Type this | Guide |
|---|---|---|
| See the main points of one contract | `lexnext contract.docx --format summary` | [Quick start](quick-start.md#2-read-a-contract) |
| Find risks and gaps, with the exact words | `python -m lexnext.review contract.docx` | [Second look](../lexnext/review/README.md) |
| Put a folder of contracts in one spreadsheet, with a calendar of their dates | `python -m lexnext.portfolio contracts/ -o contracts.xlsx` | [Spreadsheet](../lexnext/portfolio/README.md) |
| Ask about duties and deadlines locally (experimental) | `python -m lexnext.graph --demo` | [Local questions](command-line.md#ask-about-duties-locally) |
| Ask Claude about my contracts in plain words | Set it up once | [Use it from Claude](assistants.md) |
| Compare two versions | `python -m lexnext.compare old.docx new.docx` | [Comparing](../lexnext/compare/README.md) |
| See what the wording is after amendments (experimental) | `python -m lexnext.inforce contract.docx amendment.docx -o now.html` | [Wording in force](../lexnext/inforce/README.md) |
| Find every date, amount or other fact | `lexnext contracts/ --format csv -o found.csv` | [Command line](command-line.md) |
| Use it in my own program | `from lexnext import extract` | [Worked examples](examples.md) |

All of these read Word, PDF and text files. Everything runs on your computer and nothing is sent anywhere, with one exception: what Claude reads for you becomes part of your conversation with it.

They find most things, not all, and some of what they find is wrong. Each guide says what was measured. None of this is legal advice.

## More for programmers

- [Recipes](recipes.md): short answers to common tasks.
- [Optional models](models.md): which ones exist, what they add and what they need.
- [Coming from LexNLP 2.x](migrating-from-2.md): what replaces what.
- [Write your own extractor](write-an-extractor.md): a full example, tested.
- [Kinds](../KINDS.md): the names of everything that can be found.

The examples in this folder run in the tests, and what they show is checked. Those that need a model, a network or several processes are only checked for correct Python.
