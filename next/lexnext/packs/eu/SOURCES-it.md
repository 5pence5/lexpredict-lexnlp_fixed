# Sources of the Italian data

Retrieved 2026-12-23. This covers `data/lang/it.toml` and the passages in `tests/packs/eu/gold/it.*.jsonl`.
There is no table of laws: Italian lawyers cite by rank, number and year, and the id is built from these.

## 1. Laws

- Normattiva, https://www.normattiva.it. The list of codes is https://www.normattiva.it/staticPage/codici. The number,
  date and title of the consolidated acts and special laws were read there, act by act, at addresses of the form
  `https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:legge:1990-08-07;241`.
- Ground for reuse: legge 22 aprile 1941, n. 633, articolo 5
  (https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:legge:1941-04-22;633~art5): "Le disposizioni di questa legge non
  si applicano ai testi degli atti ufficiali dello stato e delle Amministrazioni pubbliche, sia italiane che straniere."
- The file holds facts only (rank, number, date, usual name), no text of a provision.
- The everyday short forms (c.c., c.p.c., TUB, CCII …) are common usage. No single official list of them exists.
- The military penal codes have an id by name and no number.

## 2. EU acts and treaties

- CELEX numbers and Italian titles: Cellar, https://publications.europa.eu/webapi/rdf/sparql. Licence: see
  SOURCES-eu.md (Commission Decision 2011/833/EU). Every CELEX number in the file was returned by that query.
- The names "CEDU" and its protocols, the UN covenants and the convention on the rights of the child have ids by name.

## 3. Company forms

- ELF codes: GLEIF, https://api.gleif.org/api/v1/entity-legal-forms. "The data on GLEIF’s website is provided under a
  Creative Commons (CC0) license." (https://www.gleif.org/en/about/open-data)

## 4. Courts

- Kinds of courts as the decisions and the acts name them. The regions and seats of the administrative courts are written
  out; tribunals and courts of appeal take any place name. No official list of seats was loaded.

## 5. Texts for the gold passages and for reading

- EU acts and judgments in Italian: publications.europa.eu, same licence as above.
- Gazzetta Ufficiale, https://www.gazzettaufficiale.it: decrees, notices, and the orders and judgments of the
  Constitutional Court and other courts printed there. Official acts, legge 633/1941, articolo 5, quoted above.
- Not used: the open data of dati.cortecostituzionale.it (CC BY-SA). The sites of the Cassazione and of the Consiglio di
  Stato could not be read from here, so decisions of these courts were seen only as others cite them.
