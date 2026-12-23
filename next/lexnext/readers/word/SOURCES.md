# Sources

No code, table or word list here was copied from another project. The code was written from the documents below.

| What | Where it came from | Licence | Read |
|---|---|---|---|
| Structure of `.docx` files, meaning of each element | [ECMA-376 Part 1, 5th edition](https://ecma-international.org/publications-and-standards/standards/ecma-376/) | Free to use | 2026-12-23 |
| Where Word departs from that standard | [MS-OI29500](https://learn.microsoft.com/openspecs/office_standards/ms-oi29500/), [MS-DOCX](https://learn.microsoft.com/openspecs/office_standards/ms-docx/), [MS-DOC](https://learn.microsoft.com/openspecs/office_file_formats/ms-doc/) | Microsoft Open Specifications | 2026-12-23 |
| How Word numbers special cases | PDFs that Word printed, published as test data by [docx4j](https://github.com/plutext/docx4j) and in [LibreOffice's bug tracker](https://bugs.documentfoundation.org/). Only the printed numbers were read, not the code | Apache-2.0 for docx4j | 2026-12-23 |
| Number formats (`numformat.py`): letters, numerals and number words | The descriptions of `ST_NumberFormat` in ECMA-376 §17.18.59. The alphabets are common knowledge | None needed | 2026-12-23 |
| Characters of the Symbol and Wingdings fonts (`story.py`, `numbering.py`) | Character charts of those fonts | Facts | 2026-12-23 |
| Words for schedules, parts, recitals and closings (`labels.py`, `assemble.py`) | Written for this project after reading public contracts | MIT, this project | 2026-12-23 |

The test files are built by `tests/readers/word/build.py`. No real document is in the repository.
