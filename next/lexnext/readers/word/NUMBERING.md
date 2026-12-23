# How Word numbers paragraphs

A Word file does not hold the numbers of automatic lists. It holds the rules for them, and Word works them out each time it opens the file. This page gives the rules that `numbering.py` follows and says how sure each one is.

**Checked** means that numbers printed or saved by Word itself show it. **Documented** means that Microsoft says so. **Assumed** means that nothing we found settles it.

## Counting

| Rule | How sure |
|---|---|
| Lists (`w:num`) that share a definition (`w:abstractNum`) share their counters | Checked |
| Each story counts alone: the body, all footnotes together, each text box, each header | Checked for the body, text boxes and notes |
| Table cells count as part of the body, row by row | Checked |
| Using a level restarts every deeper level, unless `w:lvlRestart` says otherwise. 0 means never | Checked |
| A skipped level shows its start value and uses it up: levels 1, 3, 2 give 1, 1.1.1, 1.2 | Checked |
| A level without `w:start` starts at 0 | Checked |
| An empty paragraph takes a number. One that only holds a section break does not | Checked |
| A hidden paragraph takes a number. A deleted one does not | Checked |
| In a list marked `singleLevel`, every paragraph is on the first level | Checked in one file, printed by Word for the Mac |

## Start overrides act once

A `w:num` can carry a `w:startOverride` for each level. The usual description says that each one acts when its level is first used through that `w:num`. Word's own output says otherwise:

1. When Word first meets the `w:num`, the override of the level in use takes effect.
2. Overrides of deeper levels wait, but only for a level that has no counter when it is first used.
3. Overrides of higher levels are lost.

| File | Usual rule | Word |
|---|---|---|
| NIH start-up licence, a PDF printed by Word | (a) again | (b) |
| A long-term asset fund deed, contents saved by Word | 1. | 16. |
| Norwegian state agreement SSA-O, contents saved by Word | 12.1 | 12.2 |

## Styles and levels

| Rule | How sure |
|---|---|
| The list and the level are inherited separately, from the paragraph, its style and the styles below | Checked |
| `w:numId` 0 takes the number away | Documented |
| A style that names a list but no level is on the first level, even when a deeper level names the style | Checked |
| A `w:lvlOverride` with a whole level changes the look of the number. Its start value and restart rule are ignored | Documented |
| A list that points to a numbering style (`w:numStyleLink`) takes its levels from there but counts alone | Checked |

One published rule failed on real files. It says that a paragraph gets no number when its style is not the one that its list level names. World Bank documents break it throughout, and Word prints their numbers.

## The printed number

| Rule | How sure |
|---|---|
| `w:isLgl` turns every part of a number into digits: II.2 becomes 2.2 | Checked |
| A level that asks for a number deeper than itself prints nothing | Documented |
| Letters after z go aa, bb, cc | Checked |
| The number is formatted like the paragraph mark, then like the level. The text has no effect | Checked |

## Tracked changes

With changes accepted, paragraphs whose dividing mark was deleted become one. The last mark is the one that is left, so the last paragraph gives its style and number to the whole, even across a deleted table. A comparison made by Word shows this: its contents page has "1. Definitions", where the words come from the first paragraph and the number from the last.

## Known gaps

- `LISTNUM` and `AUTONUM` fields follow Microsoft's description. We had few files to check them with.
- Number words such as "First" are written out in English only. Other languages get digits and the issue `word.unknown_format`.
- Footnotes that restart on each page need the page breaks, which the file does not hold. They count on, with the issue `word.page_numbered_notes`.
- `w15:restartNumberingAfterBreak` (restart in the next section) is not followed. About 1 file in 350 of our collection asks for it, and we have no output from Word to check it with.
