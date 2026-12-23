# Sources of the German data

Retrieved 2026-12-23. `data/laws/de.tsv` and the list of places with a court in `data/lang/de.toml` are written by
`tools/build_de.py` (`python -m lexnext.packs.eu.tools.build_de CACHE --fetch`). The rest of `de.toml` is written by hand.

Statutes themselves are free. § 5 (1) UrhG: "Gesetze, Verordnungen, amtliche Erlasse und Bekanntmachungen sowie
Entscheidungen und amtlich verfaßte Leitsätze zu Entscheidungen genießen keinen urheberrechtlichen Schutz."
(https://www.gesetze-im-internet.de/urhg/__5.html, read in the repository named below)

| What | Source | Terms |
|---|---|---|
| Titles and abbreviations of federal law, dates and gazette pages used to match short names | https://github.com/bundestag/gesetze (state of 2022-03-26) | `LICENSE` there: "This is free and unencumbered software released into the public domain." |
| Laws made since, abbreviations, addresses, which laws are in force | https://www.gesetze-im-internet.de/gii-toc.xml and `Teilliste_*.html` | Official works, § 5 UrhG. On links the site says that deep links are "ausdrücklich erlaubt" (https://www.gesetze-im-internet.de/hinweise.html) |
| Everyday names ("Baugesetzbuch", "BauGB"), laws no longer in force, places of courts | Wikidata, https://query.wikidata.org/sparql | "All structured data (i.e. the main, Property, Lexeme, and EntitySchema namespaces) is released into the public domain under Creative Commons Zero ." (https://www.wikidata.org/wiki/Wikidata:Licensing) |
| ELF codes of the legal forms of Germany and Austria | GLEIF, https://api.gleif.org/api/v1/entity-legal-forms | "The data on GLEIF’s website is provided under a Creative Commons (CC0) license." (https://www.gleif.org/en/about/open-data) |
| Titles and abbreviations of the main Austrian codes | RIS, https://data.bka.gv.at | Austrian UrhG § 7 (1): "Gesetze, Verordnungen, amtliche Erlässe, Bekanntmachungen und Entscheidungen […] genießen keinen urheberrechtlichen Schutz." (https://www.ris.bka.gv.at, Gesetzesnummer 10001848) |
| 2,037 Austrian federal laws in `data/laws/de.tsv` (short title, abbreviation, address) | RIS OGD, https://data.bka.gv.at/ris/api/v2.6/ | "Die Nutzung der RIS-Daten via OGD erfolgt gemäß der Namensnennung 4.0 International - Creative Commons ; beachten Sie daher die erforderliche Namensnennung." (https://www.ris.bka.gv.at/UI/Ogd.aspx). Attribution: Rechtsinformationssystem des Bundes (RIS), CC BY 4.0, titles selected and names derived from them |
| Titles and abbreviations of the main Swiss codes | Fedlex, https://fedlex.data.admin.ch | Swiss URG Art. 5: "Durch das Urheberrecht nicht geschützt sind: a. Gesetze, Verordnungen, völkerrechtliche Verträge und andere amtliche Erlasse" (https://www.fedlex.admin.ch/eli/cc/1993/1798_1798_1798/de) |
| Patterns, words, courts' names, marks of the states, journals | Written for this pack | MIT |

## Not used

- de.openlegaldata.io: its database is under the ODbL. Decisions from it were read while testing; nothing is stored here.
- The list of courts of XJustiz: no licence was found.

## Limits

- Ids are our own: `deleg:` with the usual abbreviation, umlauts spelled out. `atleg:`, `chleg:` and `int:` follow the
  same idea. Decisions are `decase:<court>/<docket>`.
- State laws have an id only when the citation names the state ("BauO NRW") or its mark ("BayBO"). The id is built from
  the citation. It is not checked against a list.
- Names of `VOB`, `VOL`, `VV RVG`, the interstate treaties and the treaties under `int:` were written by hand and have
  no address.
- Germany, Austria and Switzerland share names ("UWG", "StGB", "ZPO"). The signs in `[countries]` decide, so a very
  short text without a sign is read as German.
- `deleg:mrk` (another id of the European Convention) was not checked against the portal.
- Swiss laws beyond the main codes, and Austrian state laws, are not in the table.
- The portal list for the letter Z could not be fetched; laws under Z newer than March 2022 may lack their short name.
- No source was found for the letters after the numbers in the commercial register. They are from general knowledge.

## Texts read while testing

About 380 court decisions of all branches, 60 federal statutes, the notes of a few public web pages with company names.
The sentences in the tests are our own.

Later: decisions of the Austrian courts (OGH, VwGH, VfGH, BVwG) from RIS, notices of TED from Germany and Austria,
terms of purchase and two Austrian collective agreements. They were only read.
