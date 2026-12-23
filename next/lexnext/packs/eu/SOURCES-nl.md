# Sources of the Dutch data (the Netherlands and Belgium)

Retrieved 2026-12-23. This covers `data/lang/nl.toml`, `data/laws/nl.tsv` and the passages in
`tests/packs/eu/gold/nl.*.jsonl`. The files hold facts: numbers, titles, short titles, addresses and names.

## 1. Laws of the Netherlands: `data/laws/nl.tsv`

- Basiswettenbestand (BWB), read by `tools/build_nl.py` through the public search service of overheid.nl.
- Licence, https://data.overheid.nl/dataset/basis-wetten-bestand: every distribution carries "CC-0 (1.0)".
- 5,636 regulations, 3,678 of them in force.
- Auteurswet, artikel 11 (repository.officiele-overheidspublicaties.nl, BWBR0001886, version 2026-01-01): "Er bestaat
  geen auteursrecht op wetten, besluiten en verordeningen, door de openbare macht uitgevaardigd, noch op rechterlijke
  uitspraken en administratieve beslissingen."
- Abbreviations (Awb, Rv, Vw 2000 …) were kept only when the BWB record lists them, when the search service of
  https://repository.overheid.nl finds "title (abbreviation)" at least three times, or when a downloaded official text
  uses them. 13 were left out for want of such proof. A few that also mean something else (gba, mer, wmo) were removed.
- "Ow" stands for both the Onteigeningswet and the Omgevingswet, so alone it gets no id.

## 2. Laws of Belgium

- 27 codes and acts by name, as judgments of the Constitutional Court cite them. The dates of the act on the police
  office (5 August 1992) and of the road traffic act (16 March 1968) come from judgments 33/2022 and 60/2023.
- Other acts get an id from rank and date (`beleg:wet/2018-07-30`). Two acts of one day share it.
- https://www.ejustice.just.fgov.be answered our script with a check for browsers. No table of Belgian acts was built,
  and artikel XI.172 of the Wetboek van economisch recht (official acts) could not be quoted. **Open point:** a person
  should check it, because some gold passages come from Belgian judgments.

## 3. EU acts and treaties

- CELEX numbers and Dutch titles: Cellar, https://publications.europa.eu/webapi/rdf/sparql. Licence: see SOURCES-eu.md.

## 4. Company forms

- ELF codes: GLEIF, https://api.gleif.org/api/v1/entity-legal-forms. "The data on GLEIF’s website is provided under a
  Creative Commons (CC0) license." (https://www.gleif.org/en/about/open-data)

## 5. Decisions: gold passages and reading

- Open data of the Rechtspraak, https://data.rechtspraak.nl. Licence, https://data.overheid.nl/dataset/uitspraken-rechtspraak-nl:
  "Publiek domein" (Public Domain Mark 1.0). Names of parties are already removed by the courts.
- Belgian Constitutional Court, https://www.const-court.be: judgments in Dutch, see the open point above.
- EU acts and judgments: publications.europa.eu, as above.
- https://wetten.overheid.nl answered with a check for browsers; statutes were read from the BWB repository instead.
- Courts: names as these decisions use them. No official list of courts was loaded.
