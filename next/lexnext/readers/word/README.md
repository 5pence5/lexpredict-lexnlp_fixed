# Word reader

Turns a `.docx` contract into a `Document`: its text, its tree of clauses, and everything Word attaches to the text. It needs only the standard library.

```python
from lexnext.readers.word import read_docx

document = read_docx("contract.docx")  # a path, bytes, or an open binary file

for block in document.blocks:
    if block.kind == "clause":
        print(block.label.full, document.text[block.start : block.end][:60])
```

## Automatic numbers

Word does not store the number of an automatically numbered clause. The reader works it out and puts it in the text, so `2.1(a)` can be found, quoted and linked. [NUMBERING.md](NUMBERING.md) has the rules and the evidence.

## What you get

| Part of the file | In the `Document` |
|---|---|
| Clause, numbered by Word or by hand | Block `clause`. It holds everything under it, and starts at its number |
| Its number | `label.text` as printed (`(a)`), `label.full` with its parents (`2.1(a)`), `label.value`, and `label.origin`: `automatic` or `typed` |
| Schedule, exhibit, annex | Block `attachment`, with `label.full` such as `Schedule 1` |
| Titles and text | Blocks `heading` and `paragraph`. A bullet is a `paragraph` with the attribute `bullet` |
| Tables | Blocks `table`, `table.row`, `table.cell`, with attributes for row, column and merged cells |
| Contents pages | Block `contents` |
| Footnotes, endnotes, headers, footers | Blocks `footnote`, `endnote`, `header`, `footer`, after the body |
| Text boxes | Block `textbox`, after the paragraph that holds it |
| Tracked changes | Annotations `revision.insert`, `revision.delete`, `revision.move_from`, `revision.move_to`, with author and date |
| Comments | Annotation `comment`, with author, date, `reply_to` and `resolved` |
| Cross-references | Annotation `ref`, with the block it points to, and `stale` when it shows an old number |
| Links, form fields, blanks to fill in | Annotations `link`, `control`, `placeholder` |
| Hidden text | Annotation `hidden`. It is not in the text |
| Bold, italic, underline | Annotations `emphasis.bold`, `emphasis.italic`, `emphasis.underline` |

## Tracked changes

`read_docx(source, revisions=...)` picks what the text shows:

- `"final"` (default): all changes accepted.
- `"original"`: the contract before the changes, with the numbers it had then.
- `"all"`: both, one after the other.

Changes that are not in the text are annotations of no length that hold their words. When a change moved a clause to another number, `label_before` on its block gives the old one.

## Back to the file

`document.origins` ties each stretch of text to its place: `docx:word/document.xml#p=12;r=3` is the thirteenth `w:p` and the fourth `w:r` of that part, and `offset` is the first character within the run. Numbers that Word computes have no characters in the file, so they carry `generated` and the paragraph alone.

## Problems

A file that cannot be read raises `WordReadError`, whose `code` says why: `word.old_format` for `.doc`, `word.encrypted`, `word.damaged`, `word.too_large` and others. Smaller problems do not stop the reading. They are listed in `document.issues`.

Files may come from strangers. The reader limits size and depth, refuses XML entities, and never follows an address in the file.

## Limits

- `.doc` files are not read. Save them as `.docx`.
- Pictures are not read. A file that is nearly all pictures gets the issue `word.pictures_only`.
- Watermarks and the small reading aids above Japanese characters are left out.
- A title that begins a paragraph is a block of its own only when its look sets it apart, as in "**Payment.** The Buyer shall pay".
- For clauses numbered by hand, the tree is worked out from the numbers, from what follows them and from the indents. On 14 contracts that were never looked at while building, 92.9% of 2,382 paragraphs were put in the right clause (96.0% of numbered clauses, 86.6% of other text). The answer key was made by Claude models that did not see this code, two for each contract. No person has checked it, and the two agree so often (99.8%) that they may share mistakes.
- A paragraph with two numbers, such as `25. (1)`, becomes two clauses, one in the other.
