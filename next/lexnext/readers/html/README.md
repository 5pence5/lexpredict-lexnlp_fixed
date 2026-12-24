# Web page reader

Turns a contract saved as `.html` or `.htm`, such as an exhibit on EDGAR, into a `Document`. It needs only the standard library.

```python
from lexnext.readers.html import read_html

document = read_html("exhibit.htm")  # a path, bytes, or an open binary file
```

## What you get

| Part of the page | In the `Document` |
|---|---|
| Paragraphs and headings | Blocks `paragraph` and `heading`, with a `level` |
| Tables | Blocks `table`, `table.row`, `table.cell`. Cells are parted by a tab, and a cell over several columns has `columns` |
| Tables that only set out a clause: its number in one cell, its words in the next | Running text, `(a)` and a tab before the words |
| Numbers of a list | Written into the text, as a browser shows them |
| Bold, italic, underline | Annotations `emphasis.bold`, `emphasis.italic`, `emphasis.underline` |
| Underlined twice | `emphasis.double_underline`, as well as `emphasis.underline` |
| Struck out | `emphasis.strike` |
| Title of the page | `metadata`, under `title` |

**Words that are struck out stay in the text**, so that no word of the page is lost. An extractor reads them as if they still applied. The issue `html.struck_text` tells you that there are some. `lexnext.inforce` takes them out.

A filing that is plain text in EDGAR's wrapper, as most were before 2001, keeps its lines as they are.

Looks are read from tags and `style` attributes. Style sheets are not read, so a mark made only by a class is missed.

## Safety

Nothing in a page is run, and no address in it is opened. Words that a browser hides are left out, and the issue `html.hidden_text` says so. A page over 100 MB raises `HtmlReadError`. Beyond 400 nested elements the words are kept but the layout is not (`html.too_deep`).

## How it was checked

The words were compared with those of another HTML library, lxml, on 4,089 filings: 4,033 the same, 49 nearly the same, 7 different. The 7 were looked at: they come from list numbers, which only this reader writes, and very deep nesting. It takes about a quarter of a second for each megabyte.

Clause numbers become part of the text, but this reader makes no `clause` blocks. `lexnext.structure.outline(document)` finds the clauses.
