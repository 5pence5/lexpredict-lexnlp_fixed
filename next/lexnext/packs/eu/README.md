# European law pack

Finds EU acts and cases in five or more languages, and the law, courts, companies, numbers and dates of each country.
The Python code names no language. Everything about one is in `data/lang/<code>.toml`.

## Adding a language

1. Copy the data file nearest to yours, such as `fr.toml` for Italian, to `data/lang/<code>.toml`. It is found by itself.
2. Work through the sections below.
3. List every source in `SOURCES-<code>.md`: address, licence with its exact words, date.
4. Label passages in `tests/packs/eu/gold/<code>.dev.jsonl` and run
   `python -m lexnext.packs.eu.tools.score_gold --lang <code> --show 30`.

## How to write patterns

Patterns are Python regular expressions with three changes:

- A space means white space of any kind, line breaks included. ` ?` means perhaps some white space. In `[ ]`, write `\x20`.
- `<date>`, `<month>`, `<court>`, `<place>` and `<capital>` stand for ready-made patterns. Add your own under `[macros]`.
- In lists of plain words, `(a|b|)` lists endings: `Gesetzbuch(|s|es)`. Nothing else is special there.

Keep every repeat bounded (`{0,80}`, not `*`), so that no text can make a pattern run for ever.

## Sections of a data file

| Section | What it holds |
|---|---|
| `[language]` | `name`, `country` (lower case) and `slug`, letters to spell out in identifiers |
| `[macros]` | Named pieces of pattern |
| `[ordinals]` | Number to words: `1 = ["premier", "première"]` |
| `[numbers]` | `decimal`, `groups`, `compound` (words written together, as in German), `links` ("und", "y"), `articles` (words that also mean "a") |
| `[numbers.words]`, `[numbers.multipliers]` | Words that add, and words that multiply |
| `[money]` | `of` ("de" in "millions de euros"), `cents`, `cents_link`, `cents_of`, `infix` (`$` in `2.500$00`) |
| `[money.currencies]`, `[money.scales]` | ISO code to words, power of ten to words |
| `[percent]` | `words` |
| `[dates]` | `months`, `written` (patterns used inside other patterns, no named groups), `patterns` (groups `day`, `month`, and `year` or `year_words`) |
| `[provisions]` | `separator`, `weak_separator`, `range`, `joiner` ("i.V.m."), `following` ("ff."), `outward` ("do" in "n.º 1 do artigo 5.º"), `link` (between a provision and its law), `link_back` (between a law and a provision after it), `unknown_law`, `strip` (characters dropped from numbers), `arabic_tail` |
| `[[provisions.unit]]` | Outermost first. `name` (English), `words`, `plural`, `shapes` (`arabic`, `roman`, `letter`, `capital`, `ordinal`), `patterns` (other number forms), `opens` (enough on its own to start a reference), `ordinal_before` ("second alinéa"), `rank` |
| `[[provisions.tight]]` | What may follow a number with no space: `after`, `unit`, `pattern` with one group. "24.1" is article 24, paragraph 1 |
| `[pointing]` | `own` ("this Regulation") and `same` ("the same Regulation", with a group `what`) |
| `[eu]`, `[eu.words]`, `[eu_cases]` | Words for EU acts by CELEX letter, and for EU cases |
| `[[court]]` | `id`, `name`, `names`, `abbr`, and `place = true` with `link` for "tribunal de commerce de Paris" |
| `[[case]]` | `name`, `pattern` with groups `court`, `date`, `docket`, `point`, `point_part`; `id`; `more` for the next item of a list; `court` when it is fixed |
| `[[act]]` | Laws known by number: `name`, `pattern` with groups `rank`, `number`, `year`, `date`; `id`; `url`; `more`; `fields` |
| `[ranks]` | Short name of a rank to its words: `rd = ["Real Decreto"]` |
| `[[law]]` | Laws known by name: `id`, `title`, `names`, `ambiguous` (names that need a provision beside them), `same_as` (other ids of the same law), `url` with an optional part in `[]` that needs the article |
| `[[other]]` | Gazettes and reports: `name`, `pattern`, `id` |
| `[companies]` | `inside_name`, `not_in_name`, `before_name` (forms that stand in front, as in "SARL Dupont") |
| `[[companies.form]]` | `short`, `names`, `elf` (ISO 20275 code) |
| `[[identifier]]` | `scheme`, `what`, `pattern`, `label`, `bare` (may stand without its label), `check` (a function in `checks.py`), `prefix`, `squeeze` |

Names written with two or more capitals in the first word, and names of one word, must match in case. Longer names need not.

`data/identifiers.toml` holds numbers that can be told by their shape alone, in a text of any language.

## Ids

Two mentions of the same law have the same `work_id`, whichever way it is written. A law with an official number uses it
(`esleg:rdleg/1/2010`), also when the text uses its name. A code without a number has a short name (`deleg:bgb`).
Years have four digits. Official identifiers that the citation does not settle by itself, such as ELI, are in `fields`.
