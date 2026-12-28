# PDF reader

Reads a contract from a PDF file, digital or scanned, into a `Document` that every extractor can use.

```python
from lexnext import extract
from lexnext.readers.pdf import read_pdf

doc = read_pdf("lease.pdf")

for block in doc.blocks:
    if block.kind == "clause":
        print(block.label.full, doc.text[block.start : block.end][:60])

result = extract(doc, locale="en-GB", kinds=["money"])
for e in result:
    for origin in doc.origins_of(e.start, e.end):
        print(e.text, dict(origin.attributes))  # page, x0, y0, x1, y1
```

- **Forms.** Filled form fields and typed notes are part of the text.
- **Running text.** Words come in reading order, also from two columns. A sentence that runs over consecutive pages stays one sentence. Headers, footers, page numbers, line numbers and filing stamps are taken out of it.
- **Selected pages.** `read_pdf(file, pages=[1, 2, 5])` reads those pages in that order. Between pages 2 and 5 the reader puts `[…]` on a line of its own, outside all blocks. Its `reading.gap` annotation records the page numbers as `before` and `after`. The same break appears where a page has no readable body or pages are read in reverse order. A break has no word coordinates.
- **Extraction across gaps.** Pass the whole `Document` to `extract` so each run of consecutive pages is read separately. For example, a deadline on page 5 cannot finish an obligation on page 2. References and definitions across the gap may go unresolved. Passing `doc.text` alone loses this boundary. A literal `[…]` in a contract has no special meaning.
- **Structure.** Headings, clauses and sub-clauses with their full number (`4.2(b)(ii)`), schedules, contents lists, footnotes and tables.
- **Positions.** Every word knows its page and its box, in points from the top left of the page as it is shown.
- **Scans.** Pages without text that can be trusted are read from their picture. Slanted and sideways pages are put straight first. Each word then also has a confidence.
- **Honesty.** What was left out or is in doubt is listed in `doc.issues`.

## Doubtful readings

```python
from lexnext.readers.pdf import reading_risk

for e in result:
    print(e.text, e.confidence, reading_risk(doc, e.start, e.end))
```

`reading_risk` gives the chance that a scan was read wrongly somewhere in that text, or `None` for digital pages. It was measured on pages made to look like poor scans and bad faxes. Words with a risk of 0.19 or more also carry the annotation `reading.doubtful`.

What reading errors cost when the engine works alone and before amounts were mended (see below), on 65 such pages and with the amounts and dates of the digital originals as the right answers:

| | Poor scan | Bad fax, about 110 dots per inch |
|---|---|---|
| Amounts of money found | 98% | 47% |
| Dates found | 100% | 47% |
| Percentages found | 95% | 64% |

A dollar or pound sign read as a digit is the worst kind: `$18,644.04` became `518,644.04` on a fax. Of the 22 wrong amounts, 17 had a word marked as doubtful, against 35 of the 156 right ones.

## A second reader for bad scans

Newer models read a whole page from its picture. They are better than the usual OCR on bad faxes, but they can write text that is not there. So here such a model only checks the usual reading, on pages that are hard to read:

```python
from lexnext.readers.pdf import LocalModel, SecondOpinion, read_pdf

doc = read_pdf("fax.pdf", engine=SecondOpinion(LocalModel("http://127.0.0.1:8080")))
```

- **Word boundaries.** The second reader can fix spacing. It cannot merge over an unmatched word or borrow a word from another line.
- **Where both agree**, a word counts as sure: 0.2% of 11,600 such words were wrong.
- **Where they differ**, check `other_reading` on the word's origin. The reader keeps the first version for changes such as losing a negation, a minus sign, a percentage mark or a decimal point. Losing or gaining a digit also keeps the first reading, except for a leading `5` that looks like a dollar sign. Both digit and currency disagreements are marked as doubtful. A real correction can be missed, so check disputed amounts and clause numbers on the page.
- **Disputed clause numbers.** Suppose the first reader sees `2.1`, the second sees `2.`, and the numbers on either side are `1.` and `3.` at the same margin. The clause can have `label.full == "2"` and `label.origin == "inferred"`. The text still says `2.1`. A following `2.2` rules out that repair.

The table below records earlier measurements, before these checks on disagreements. It shows the share of amounts, dates and percentages that came out right. Brackets give the number of wrong ones in the text **without a mark**.

| Pages | Values | Engine alone, before | Engine alone, now | With the second reader |
|---|---|---|---|---|
| Fresh pages, made up: 8 faxes | 213 | 77% | 83% | 95%, later 97% (0) |
| Fresh pages, made up: 8 tables without rules, 5 of them faxed | 320 | 80% | 88% | 98%, later 97% (0) |
| Fresh pages, made up: 8 faint typescripts | 214 | 94% | 94% | 100% (0) |
| 16 pages of real contracts, made to look like bad faxes | 132 | 41% | 59% | 75%, later 84% (0) |

The first figure in the last column was scored before any change that these pages led to, and "later" is after those changes, so expect the first on new files. Four of the 16 real pages, with 17 of the values, are so broken that a person cannot read them either. The values in the made-up pages are random, so no model could guess them. Real faxes have not been tried.

The model used is [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (Apache-2.0, 1.8 GB), in `llama-server` of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT):

```
llama-server -m PaddleOCR-VL-1.8-GGUF.gguf --mmproj PaddleOCR-VL-1.8-GGUF-mmproj.gguf \
    --chat-template-file chat_template.jinja --special --temp 0 --port 8080
```

It needs no graphics card, about 2.5 GB of memory, and about a minute for a page on 4 processor cores. Pages that are easy to read are not sent to it. If it does not answer, `SecondReaderError` is raised. Any object with a `name` and a `transcribe(picture)` method can take the place of `LocalModel`.

Two other small models were tried on some of the practice pages. LightOnOCR-3 0.8B did as well on running text and skipped every page with a table. GLM-OCR did about as well and took longer.

On its own the model is not safe: on one unreadable page it wrote a story about people entering a city, and on another it wrote nothing.

## Mended amounts

On a fax a comma looks like a full stop and `$` like `S`. Where an amount as read cannot exist, it is put right without any model: `S31.218.60` becomes `$31,218.60`. What could be right, such as `$1.125`, stays.

## What to install

| For | Packages |
|---|---|
| Digital PDFs | `pypdfium2` |
| Scans as well | `rapidocr`, `onnxruntime`, `opencv-python-headless`, `numpy` |

Without the second row, digital PDFs work and scanned pages are reported in `doc.issues`. The OCR models come with `rapidocr`, about 27 MB. Nothing is sent over the network, unless you set up a second reader.

To use another OCR engine, pass `engine=` an object with a `name` and a `read(picture)` method that returns `OcrWord`s. Each word has a confidence from 0 to 1 and four finite pixel coordinates in clockwise order from the top left. The reader handles straightening, bold type, rules, columns, tables and numbering.

PDFium cannot be used by two threads at once, so with `limits=None` threads take turns when they open pages, and only OCR runs side by side. With the usual limits each file has its own process, so threads can read many files at once.

**Files from strangers.** A PDF can be made to freeze the program that reads it, to use up all memory or to end the process, inside PDFium, where Python cannot catch it. So each file is read in a process of its own, which is stopped when it goes over a limit. A bad file gives an error instead:

```python
from lexnext.readers.pdf import Limits, PdfReadError, read_pdf

try:
    doc = read_pdf(upload)
except PdfReadError as error:
    print(error.code)  # "pdf.too_slow", "pdf.crashed", "pdf.password" or "pdf.damaged"

doc = read_pdf(upload, limits=Limits(page_seconds=20, memory=2_000_000_000))  # stricter
doc = read_pdf("my-own.pdf", limits=None)  # no limits, in this process
```

- The usual limits are 120 seconds for a page, an hour for a file and 4 GB of memory. The memory limit works on Linux only. Elsewhere, a file may use much memory until its time is up.
- It costs about 0.1 seconds a file, and up to 2 seconds for a scan, because the OCR engine is loaded for each file. On 12 digital contracts and 2 scans the documents were exactly the same as with `limits=None`.
- Recognising a scanned page takes about 3 seconds more when it has 4 processor cores to itself. Files read at the same time share the cores, so four long scans at once each take several times as long.
- With an `engine=` of your own, the file is first tried out in a process of its own without OCR, and then read in yours.
- This guards against files that freeze, crash or use up memory. It is no sandbox: a file that takes over PDFium itself could do what your program may do. For files from anybody, also run your program in a container.
- Where no process can be started, `read_pdf` raises `RuntimeError` and does not go on without limits by itself.

## What you get

| Kind | What it is |
|---|---|
| `clause`, `clause.article`, `clause.part` | A numbered provision, with everything under it. `label.text` is the number as printed and `label.full` is the whole number. The attribute `certainty`, from 0 to 1, compares the chosen numbering with the next best one. It is not a measured probability |
| `attachment` | A schedule, exhibit, annex or appendix, with everything under it |
| `heading` | A title. Inside a clause, it is the clause's own title |
| `paragraph` | A paragraph |
| `table`, `table.row`, `table.cell` | A table. Cells have their `row` and `column` |
| `contents` | An entry of the list of contents |
| `header`, `footer`, `stamp`, `footnote` | Kept at the end of the text, after the body. A `stamp` is a watermark or other text at an angle |

| Issue | Meaning |
|---|---|
| `pdf.no_text` | A page has marks on it, but no text was read |
| `pdf.picture_not_read` | A large picture stands beside the text of a page, and was not read |
| `pdf.ocr_missing`, `pdf.old_text_layer` | A page is a scan and could not be read from its picture. In the second case the text that the file itself has was used, often left there by an earlier OCR |
| `pdf.poor_scan`, `pdf.doubtful_words`, `pdf.unread_marks` | A page, some words or some marks could not be read well |
| `pdf.page_flattened` | The paper was bent, and the lines were made straight before reading |
| `pdf.page_turned` | A page was sideways or upside down |
| `pdf.page_damaged` | A page could not be opened. The others were read |
| `pdf.page_gap` | Two runs of body text came from pages that do not follow one another. Check the pages on either side before relying on the text |
| `pdf.unshown_field` | A form field has a value that the page does not show |
| `pdf.mixed_lines` | Many words of a page stand higher or lower than the next word of their line, so the lines may be mixed together. Compare that page with the PDF before you use it |
| `pdf.unseen_text` | A page has text that a person cannot see, such as white letters on white paper. It is in the result all the same, so look at it before you trust what was found on that page: it may be there to mislead a program. Text behind a picture or a box is not noticed |
| `pdf.right_to_left` | Text such as Arabic or Hebrew may be in the wrong order |
| `pdf.too_complex` | A page has so many drawings that some lines of tables may be missed |
| `pdf.stamp_removed` | A stamp was moved to the end |
| `pdf.line_number_removed`, `pdf.typed_rule_removed` | Line numbers in the margin, or rows of typed dashes, were left out |

Issues never contain text of the document. A file that cannot be opened raises `PdfReadError`, with the code `pdf.password`, `pdf.damaged`, `pdf.too_slow` or `pdf.crashed`. If `pypdfium2` is missing, it raises `PdfMissingError`.

## Accuracy

Measured on 32 real public contracts from the UK and the US, a few pages of each, 10 of them scans. They came in three rounds. Each round was scored **once, before any change was made because of it**, and those are the figures below. After that its mistakes were studied and fixed.

| | Round 1, 8 contracts | Round 2, 12 contracts | Round 3, 12 contracts |
|---|---|---|---|
| Clauses with the right full number and text | 0.775 | 0.865 | 0.851 |
| Words in the right order | 0.933 | 0.971 | 0.992 |
| Clause titles | 0.714 | 0.865 | 0.871 |
| Other headings | | 0.611 | 0.535 |
| Table cells | 0.286 | 0.860 | 0.667 |
| Headers and footers left in the text (less is better) | | 0.050 | 0.014 |

All but the last row are F1 scores or shares, averaged over contracts. In round 3, ten contracts scored 0.98 or more on clauses, and two scored about 0.1 because of one early nesting mistake each. The printed numbers were right in 99.9% of clauses. After the fixes the reader scores 0.99 or more on clauses in every round, but that says little about files it has not seen.

Other open tools on the same files, with their clauses scored in the same way. The second figure helps the other tools: our own pattern for clause numbers was run over their paragraphs.

| Tool | Round 2 | Round 3 | May an MIT package require it? |
|---|---|---|---|
| **This reader** | **0.865** | **0.851** | yes |
| Docling 2.159 | 0.655, helped 0.686 | 0.716, helped 0.773 | yes, but it needs PyTorch, about 1.5 GB |
| Marker 2.2 | 0.621, helped 0.677 | 0.469, helped 0.618 | no, the model licence limits who may use it |
| PyMuPDF 2.3 | 0.607, helped 0.630 | 0.515, helped 0.626 | no, AGPL |
| OpenDataLoader 2.7 | 0.578, helped 0.644 | 0.529, helped 0.564 | yes, but it needs Java |
| Unstructured 0.27 | 0.540, helped 0.655 | 0.481, helped 0.659 | yes, but heavy |
| Xberg 1.5 | 0.417, helped 0.670 | 0.461, helped 0.664 | parts are LGPL |
| MinerU 4.4 | 0.289, helped 0.615 | 0.220, helped 0.796 | no, added conditions |

Read these with care:

- The right answers were written by an AI model that looked at the pages. No person has checked them.
- The benchmark asks for what this reader was made for, nested clause numbers. The other tools were made for all kinds of documents. In round 3, Docling was better at headings, and MinerU was slightly better at word order and better at table cells.
- Twelve contracts are few. One contract moves an average by up to 0.08.
- The contracts are not in this repository, because some show people's details or do not say that they may be republished.

### Against Word's own numbers

Public contracts and forms from UK government sites, saved as PDF by LibreOffice 24.2 and compared with what the Word reader gives
for the original. The two sets share a few files.

| Same full number | First look | Now |
|---|---|---|
| 30 files, 7,985 clauses | 91% | 98.6% |
| 23 files, 5,710 clauses | 95.5% | 98.1% |

The first look at the second set came after the fixes for the first. Both sets have now been used for fixing, so expect less on new
files. Not all differences are faults here: in one lease, for example, the Word reading takes the 33 lines of the contents for clauses.
These PDFs are clean: they say little about scans or about PDFs from other programs.

## Weak spots

- One wrong decision about nesting near the start of a contract can give many later clauses the wrong full number. The printed number stays right.
- Lists of definitions in two columns are kept as paragraphs, not as tables, also when they have rules.
- Tables without rules in scans are found from how their columns line up. On 75 generated scans, which were
  also used to tune this, 99% of cells came out right. No real contract with labelled tables of this kind has been tried.
  Two-column lists of definitions may be read either as a table or as paragraphs.
- Lettered points inside a definition that has no number get the number of the clause around it, such as `1.1(a)`. The same number can then
  occur more than once in that clause.
- Bad faxes: broken letters are misread, and cleaning up the picture did not help. See "A second reader for bad scans".
  `pdf.unread_marks` says when ink was left unread.
- Handwriting is not read reliably, and signatures are not recognised as such.
- Titles that stand alone, such as those on a cover page, are the least certain part.
- Text turned by 90 degrees on an upright page goes to the end as a `stamp`, even if it is the head of a table column.
- Arabic and Hebrew come out in the wrong order.
- Only English and other languages in Latin script were tried, and the words for "Schedule" and "Article" are English.

## Tools

The benchmark is in `tools/`. It needs `reportlab` and `rapidfuzz`.

```
python -m lexnext.readers.pdf.tools.synth make --out OUT  # make contracts, with their right answers
python -m lexnext.readers.pdf.tools.evaluate OUT PRED    # read them
python -m lexnext.readers.pdf.tools.score OUT PRED       # compare
```

Where everything comes from, and the licences: [SOURCES.md](SOURCES.md).
