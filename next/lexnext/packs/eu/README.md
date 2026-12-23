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

A group name can stand only once in a pattern. Where a page, number or year may stand in two places, name the second group
`page_in` or `page_after`; a later item of a list takes its `series` from the first.

Keep every repeat bounded (`{0,80}`, not `*`), so that no text can make a pattern run for ever.

## Sections of a data file

| Section | What it holds |
|---|---|
| `[language]` | `name`, `country` (lower case) and `slug`, letters to spell out in identifiers |
| `[macros]` | Named pieces of pattern. A list of words is one too |
| `[ordinals]` | Number to words: `1 = ["premier", "première"]` |
| `[numbers]` | `decimal`, `groups`, `compound` (words written together, as in German), `links` ("und", "y"), `articles` (words that also mean "a"), `link_next` (the only words that may follow a link: "vingt et un"), `twenties` ("quatre-vingt" is 80) |
| `[numbers.words]`, `[numbers.multipliers]` | Words that add, and words that multiply |
| `[money]` | `of` ("de" in "millions de euros"), `cents`, `cents_link`, `cents_of`, `infix` (`$` in `2.500$00`), `not_before` and `not_after` (patterns beside a number that show it is no sum: "Arrêt n° 459 FS-B") |
| `[ordinals]` below zero | Counted from the end: `-1 = ["dernier"]` |
| `[money.currencies]`, `[money.scales]` | ISO code to words, power of ten to words |
| `[money.larger]` | per ISO code, words for many units at once: `PTE = { "conto(|s)" = 1000 }` |
| `[percent]` | `words` |
| `[dates]` | `months`, `written` (patterns used inside other patterns, no named groups), `patterns` (groups `day`, `month`, and `year` or `year_words`) |
| `[provisions]` | `separator`, `weak_separator`, `range`, `joiner` ("i.V.m."), `following` ("ff."), `outward` ("do" in "n.º 1 do artigo 5.º"), `link` (between a provision and its law), `link_back` (between a law and a provision after it), `unknown_law`, `strip` (characters dropped from numbers), `trim` (a pattern dropped from numbers), `not_law_after` and `not_law_before` (what follows or precedes numbers that are no law: "artigo 5.º da contestação"), `arabic_tail`, `owner` ("son" in "son article 38", which means the law named last), `carry` (articles that, with no law beside them, take the law that the text names with the same article, or with another one of the same letter and book) |
| `[[provisions.unit]]` | Outermost first. `name` (English), `words`, `plural`, `shapes` (`arabic`, `roman`, `letter`, `capital`, `ordinal`), `patterns` (other number forms), `opens` (enough on its own to start a reference), `ordinal_before` ("second alinéa"), `rank`, `again` (its name inside another unit of the same name), `alone` (a number that needs no word: "I", "1°", "a)"), `lettered` ("artikel 10e" is article 10e, not the tenth). A unit may stand in the list twice: "Satz 1 Nr. 2" and "Nr. 2 Satz 1" |
| `suffixes` in `[provisions]`, `value` in a unit | Words that may follow any number (`bis`, `ter`). A `value` such as `"disposición final {}"` puts the number, as a word, in a longer name |
| `[[provisions.tight]]` | What may follow a number with no space: `after`, `unit`, `pattern` with one group. "24.1" is article 24, paragraph 1 |
| `alias_form` in `[pointing]` | What an abbreviation of a law looks like, so that "Royal Decree 1/2020 … (ACME)" does not make ACME a law. `alias_reach`: how many characters after the law the brackets with its abbreviation may start (260) |
| `[pointing]` | `own` ("this Regulation") and `same` ("the same Regulation", with a group `what`) |
| `[eu]`, `[eu.words]`, `[eu_cases]` | Words for EU acts by CELEX letter, and for EU cases |
| `[[court]]` | An empty `id` is for names that look like a court and are none ("BFH/NV"). `id`, `name`, `names`, `abbr`, and `place = true` with `link` for "tribunal de commerce de Paris". `link` may hold a group `number`, `name` the gaps `{number}` and `{place}`, and `places` a pattern to use for the place |
| `[places]` | A place to its other spellings, so that a court has one key: `"Frankfurt" = ["Frankfurt am Main"]` |
| `[chambers]` | `before` and `after`: patterns with a group `chamber` that widen a court to its chamber |
| `[countries]` | For a language that several countries share: jurisdiction to a pattern of words that only its texts have. A name that is a law in each of them ("Grondwet") means that of the country with the most such words, or of the `country` of the language |
| `[[act]] home = true` | With `[countries]`: the pattern counts only where the text belongs to the `jurisdiction` of the act ("wet van 3 juli 1978" in a Belgian text) |
| `[provisions] suffix_join` | One spelling for "5 bis" and "5-bis": the text put between number and suffix |
| `[provisions] outward_next` | Stricter `outward` for a list after a complete article: in "articolo 3, lettera m), dell'articolo 10" the comma closes article 3 |
| `[regions]` | Region code, as in `esleg:ct/ley/18/2003`, to its names. Tells laws with the same number apart |
| `[[case]]` | `name`, `pattern` with groups `court`, `date`, `docket`, `point`, `point_part`; `id`; `more` for the next item of a list; `court` when it is fixed; `docket_court`: patterns in the docket number that show its court, when the text names none |
| `[[act]]` | Laws known by number: `name`, `pattern` with groups `rank`, `number`, `year`, `date`; `id`; `url`; `more`; `fields`. `url_if`: a group that must be there for the `url`. `cited`: the key to look up in the table's `cited` column when it differs from `id`. Without `id`, a law that is not in the table stays unresolved |
| `[ranks]` | Short name of a rank to its words: `rd = ["Real Decreto"]` |
| `[[law]]` | Laws known by name: `id`, `title`, `names`, `ambiguous` (names that need a provision beside them), `same_as` (other ids of the same law), an empty `id` for names that look like a law and are none, `older` (ids of laws that had the name before; taken when the text cites one of them in full), `url` with an optional part in `[]` that needs the article. An EU act needs only `id = "celex:32016R0679"` and `names` |
| `slugged` in `[[act]]` | Groups to spell as in an identifier: `BauO` gives `bauo` |
| `[[other]]` | Gazettes, reports and rulings of offices: `name`, `pattern`, `id`, `kind`. `more`, with groups `item` and `date`, reads a list of dates; a date without its year takes the year of a later one |
| `doubtful`, `doubtful_before` in `[companies]` | Forms that also mean something else (`AG`), and a pattern for what follows them then |
| `[companies]` | `inside_name`, `not_in_name`, `before_name` (forms that stand in front, as in "SARL Dupont"), `introduces` (words before a name with no form, not part of it: "la société Dupont"; the form is then empty), `roles` (offices that end a name: "Directeur général de Dupont SA") |
| `[[companies.form]]` | `short`, `names`, `elf` (ISO 20275 code) |
| `[[identifier]]` | `scheme`, `what`, `pattern`, `label` (a pattern or a list of them), `bare` (`true`: may stand without its label; or a stricter pattern for that case), `check` (a function in `checks.py`), `strict` (drop it when the check fails, even with a label), `strip` (pattern to take out of the value), `prefix`, `squeeze` |

More fields, all of them optional:

| Field | What it does |
|---|---|
| `[language] capital_names = true` | A name listed with capitals needs them in the text too: "data act as evidence" is not the Data Act |
| `[provisions] foreign_law` | Laws this file must not resolve ("Companies Act 2006", "UK GDPR"). A provision beside one stays unresolved |
| `[[provisions.unit]] contract = true` | A unit that contracts use for themselves (section, clause). It joins a law only through a word of `link`, and never shares a law with an article: in "Clause 9 and Article 28 GDPR" the clause stays open |
| `[pointing] alias`, `defines` | Longer names that a text gives a law, with a group `alias`: "(‘the Customs Code’)", "“GDPR” means Regulation …" |
| `[pointing] amending`, `founding` | Words right before a law that show that a name after it belongs to an earlier law ("as amended by"), or to no law ("the Authority established by") |
| `[pointing] law_word` | Last or first words of names of laws. With it, an abbreviation of the words before the bracket ("Data Processing Agreement (DPA)") is no name for a law |
| `[pointing] same` | Groups whose name starts with `what` hold the word for the sort of act. With no such group ("thereof") the last law counts |
| `[pointing] same_inside = true` | "die wet" is the last law whose title holds the word anywhere ("Algemene wet bestuursrecht"), not only at its start |
| `[eu] bare` | CELEX letters that need no "(EU)" beside a year of four digits: `"RD"` reads "Regulation 2016/679" |
| `[eu_cases] lead`, `lead_next` | What may stand before a case number and belongs to it: "judgment of 13 May 2014, Google Spain,". `lead_next` is for the next one: "and of 8 April 2014, …" |
| `[eu_cases] tail` | What may follow and belongs to it: "[1963] ECR 1" |
| `[eu_cases] joined`, `range` | Word that shows joined cases. They then give one reference with the first number, the others in `fields["joined"]` |
| `[eu_cases] opinion` | Word for an Opinion of the Court |
| `[[court]] pattern` | Instead of names, a pattern with a group `name`: "the Riigikohus (Supreme Court, Estonia)". Later mentions of the name are found too |
| `[[case]]`, `[[act]]`, `[[other]]` | `jurisdiction`, `score`, `ignore_case`, and for acts `kind` and `title` |

Names written with two or more capitals in the first word, and names of one word, must match in case. Longer names need not.

`data/laws/<code>.tsv` is a long list of laws made by a script, with the columns id, title, names, ambiguous and url, and perhaps date, eli and
cited. `cited` holds the ids that a citation of the law may give. When several laws share one, the date or region beside the number
decides, then another full citation in the text. If nothing does, the reference is ambiguous, or has the others in the field `also`.
Names are separated by `|`. A `[[law]]` with the same id wins.

`data/identifiers.toml` holds numbers that need no language: VAT, IBAN, LEI, EUID and the registers of the countries that have
no language file, with labels in every language. Its patterns are plain Python, where a space is one space.
A number without a label counts only when its shape is distinctive and its check digit, if there is one, fits. With a label it is kept and
`valid` says whether the check fits. Numbers never overlap: the longest wins.

## Ids

Two mentions of the same law have the same `work_id`, whichever way it is written. A law with an official number uses it
(`esleg:rdleg/1/2010`), also when the text uses its name. A code without a number has a short name (`deleg:bgb`).
Years have four digits. Official identifiers that the citation does not settle by itself, such as ELI, are in `fields`.

## How good it is

First and only run on passages that the rule writers did not see, 2026-12-23. An AI model labelled the passages, in most
languages without seeing the rules (for Italian and Dutch the same agent wrote both), and no lawyer has checked them.
Read the figures as agreement with those labels. "Right" means the right law and the right article, paragraph and letter.

| References | Labels | Found | Right | Of those reported, real |
|---|---|---|---|---|
| German | 94 | 90% | 78% | 98% |
| French | 66 | 89% | 82% | 97% |
| Spanish | 81 | 90% | 72% | 95% |
| Portuguese | 121 | 68% | 55% | 99% |
| EU law in English | 116 | 83% | 79% | 99% |
| Italian | 69 | 97% | 93% | 94% |
| Dutch | 55 | 98% | 76% | 100% |

Over the six languages with these readers, dates were right in 196 of 198 cases and money in 91 of 93.
French company names are weak: 7 of 17 found, 2 with the right name.
The passages of that run have since moved to the development files, so a later figure needs new passages.
