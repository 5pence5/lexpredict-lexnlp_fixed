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
| Tracked changes to visibility, strike or underline in a run | Annotation `revision.format`, with author and date |
| Comments | Annotation `comment`, with author, date, `reply_to` and `resolved` |
| Cross-references | Annotation `ref`, with the block it points to, and `stale` when it shows an old number |
| Links, form fields, blanks to fill in | Annotations `link`, `control`, `placeholder` |
| Hidden text | Annotation `hidden`. It is not in the text |
| Bold, italic, underline | Annotations `emphasis.bold`, `emphasis.italic`, `emphasis.underline` |
| Underlined twice | `emphasis.double_underline`, as well as `emphasis.underline` |
| Struck out by hand | `emphasis.strike`. The words **stay in the text**, so an extractor reads them as if they still applied. The issue `word.struck_text` says that there are some |

## Tracked changes

`read_docx(source, revisions=...)` picks what the text shows:

- `"final"` (default): all changes accepted.
- `"original"`: the contract before the changes, with the numbers it had then.
- `"all"`: both, one after the other.

Changes that are not in the text are annotations of no length that hold their words. Words that one side put in and the other took out carry both changes. A change to more than words has the attribute `part`:

| `part` | What was changed |
|---|---|
| `paragraph` | The end of a paragraph, so that a clause was split or two were joined. Its text is a line end |
| `row`, `cell` | A table row or cell. A change inside it is listed as well only when its kind, author or date differs |
| `textbox`, `footnote`, `endnote` | A whole text box or note |
| `header`, `footer` | Words of a header or footer that has none left in this version |

When a change moved a clause to another number, `label_before` on its block gives the old one.

Changing how a word is printed can change the obligation. Suppose a reviewer hides “not” in “shall not pay”. With the old run properties saved in the file, `original` shows “shall not pay” and `final` shows “shall pay”. A `revision.format` annotation identifies the reviewer in both versions. In the final text it has length zero and holds the hidden word. `all` uses the final formatting and keeps the annotation. A manual strike leaves the words in the text in either view where they occur. `lexnext.inforce` removes the struck words.

### Two versions from one redline

```python
from lexnext.compare import compare
from lexnext.readers.word import read_versions

versions = read_versions("redline.docx")
result = compare(versions.old, versions.new)
for change in result.substantive:
    for made in versions.changes(change.old, change.new):
        print(change.summary, dict(made.attributes)["author"], dict(made.attributes)["date"])
```

`versions.changes(old, new)` takes any two places with a `start` and an `end`, and either can be `None`. `versions.same` lists the words that no change touched, with their place in both texts, so that a comparison does not have to guess what belongs together.

Each difference between the two texts was traced back in 1,305 files with tracked changes or comments. In 1,302 of them, all of it is under a tracked change or is a number that Word computes. The three others have a note or a header that a change elsewhere brings in.

## Back to the file

`document.origins` ties each stretch of text to its place: `docx:word/document.xml#p=12;r=3` is the thirteenth `w:p` and the fourth `w:r` of that part, and `offset` is the first character within the run, not counting white space that Word ignores or soft hyphens. Numbers that Word computes have no characters in the file, so they carry `generated` and the paragraph alone.

## Problems

A file that cannot be read raises `WordReadError`, whose `code` says why: `word.old_format` for `.doc`, `word.encrypted`, `word.damaged`, `word.too_large` and others. Smaller problems do not stop the reading. They are listed in `document.issues`.

Files may come from strangers. The reader limits size and depth, refuses XML entities, and never follows an address in the file.

Each file is read in a process of its own, which is stopped when it takes too long or needs too much memory. The error then has the code `word.too_slow` or `word.crashed`. This is a safeguard against files that use up the computer, not a sandbox.

```python
from lexnext.readers.word import Limits, read_docx

read_docx("contract.docx", limits=Limits(seconds=30, memory=1_000_000_000))
read_docx("ours.docx", limits=None)  # in this process, for files that you trust
```

The defaults are 120 seconds and 2 GB. The memory limit works on Linux only. The largest of 36 real government contracts and forms has 1.3 million characters: it took 4 seconds and fitted in 400 MB. The process costs about 0.12 seconds a file, so 34 smaller files took 5.3 seconds and not 1.3. `read_versions` takes the same `limits`, for both versions together.

The issue `word.unseen_text` means that some text in the body is white on white or tiny. It may be there to mislead a program, so look at it before you trust the results. Only what a piece of text itself says about its colour and size is checked. A colour that comes from a style, white text in a table, and text behind a picture are not.

## Limits

- A header or footer that Word never prints, such as one for a first page that is not set apart, is not in the text. It is a `hidden` annotation with the attribute `part`.
- A footnote that nothing calls is left out. So is a call to a note that is not in the file.
- `revision.format` covers visibility, strike and underline changes saved on a run. Changes to a style definition, other formatting and pictures have no separate revision annotation.
- `.doc` files are not read. Save them as `.docx`.
- Pictures are not read. A file that is nearly all pictures gets the issue `word.pictures_only`.
- Watermarks and the small reading aids above Japanese characters are left out.
- A title that begins a paragraph is a block of its own only when its look sets it apart, as in "**Payment.** The Buyer shall pay".
- For clauses numbered by hand, the tree is worked out from the numbers, from what follows them and from the indents. On 14 contracts that were never looked at while building, 92.9% of 2,382 paragraphs were put in the right clause (96.0% of numbered clauses, 86.6% of other text). The answer key was made by Claude models that did not see this code, two for each contract. No person has checked it, and the two agree so often (99.8%) that they may share mistakes.
- A paragraph with two numbers, such as `25. (1)`, becomes two clauses, one in the other.
