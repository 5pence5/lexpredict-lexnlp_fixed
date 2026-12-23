# Sources of the Portuguese data

Retrieved 2026-12-23. This covers `data/laws/pt.tsv` and the facts in `data/lang/pt.toml`.

The files hold facts: rank, number, date, address, titles and usual names of acts, names of courts and of legal
forms. They hold no text of any provision.

## Attribution to keep with the data

> Source: EU Publications Office, Cellar, https://publications.europa.eu. © European Union, reused under Decision
> 2011/833/EU. Retrieved 2026-12-23. Changed: selected, shortened and re-encoded. Not an official version.

## 1. National measures reported to the EU: `data/laws/pt.tsv`

- Data: the laws that Portugal reported as carrying out EU directives, from the SPARQL endpoint
  https://publications.europa.eu/webapi/rdf/sparql. `tools/build_pt.py` writes the table: 2,119 acts with number, date,
  short title and, for 172 of them, the ELI.
- Licence: Decision 2011/833/EU, quoted in `SOURCES-eu.md`.
- An earlier version of this table came from the website of the Diário da República. It was withdrawn on 2026-12-23,
  because that site states no licence for its database. No row was carried over.
- Acts outside the table are recognised by number and date. Their address is made from the pattern of the ELI.

## 2. Names of codes and well-known laws in `pt.toml`

Written by hand for this project: 202 laws with their usual names and abbreviations and the number of the act that
approved each. The numbers are single facts, checked one by one against https://diariodarepublica.pt. No act was found
there for the Código Comercial, the Código do IMT, the uniform laws on bills and on cheques, the Constitution of 1933,
the Código Civil of 1867 and the Código Penal of 1886; they have an id but no act.

The abbreviations with a year (`CCIV66`, `CPC95`, `CONST82`, `LPTA85`) are the index style of the decisions on dgsi.pt.

## 3. Courts

- Kinds and names of the judicial courts, the five Relações and the courts with special jurisdiction: Lei n.º 62/2013,
  https://diariodarepublica.pt/dr/detalhe/lei/62-2013-499514, and Decreto-Lei n.º 49/2014,
  https://diariodarepublica.pt/dr/detalhe/decreto-lei/49-2014-571615.
- Administrative courts: the two central courts are named in Lei n.º 62/2013, the kinds in Lei n.º 13/2002, https://diariodarepublica.pt/dr/detalhe/lei/13-2002-278029.
- Tribunal Arbitral do Desporto: Lei n.º 74/2013. Julgados de paz: Lei n.º 78/2001. Both in the same journal.
- Names of courts that no longer exist (Tribunal de Círculo, Varas, Supremo Tribunal Militar), the CAAD and the
  short forms (TRL, Rel. Porto, T.R.C. …) are common usage seen in decisions. No single official list was used.

## 4. Company forms

- GLEIF, Entity Legal Forms (ISO 20275), https://api.gleif.org/api/v1/entity-legal-forms, country PT.
- Terms, https://www.gleif.org/en/meta/lei-data-terms-of-use: "The data available through the Access Service are
  provided under the CC0 licence, see CC0 1.0 Universal (CC0 1.0)."

## 5. Used for tests only, nothing copied

- Decisions from dgsi.pt as republished in the dataset `hugosousa/dgsi` on Hugging Face, statutes and summaries from
  the Diário da República. The rules were run over them and samples were read. No passage is in this repository.
- Portuguese texts of EU acts and judgments from https://publications.europa.eu and the tender terms of two
  municipalities, read in the same way.
- `dgsi.pt`, `parlamento.pt` and Wikidata's query service could not be reached.

## What Brazilian text would need

A file of its own, `br.toml`. The languages share words but not law:

- Laws: `Lei nº 8.078/1990` (a dot in the number), `Lei Complementar`, `Medida Provisória`, `Decreto-Lei nº 2.848/40`,
  `Emenda Constitucional`, planalto.gov.br addresses, and codes with the same abbreviations (CC, CPC, CP, CF, CLT, CDC, CTN).
- Provisions: `art. 5º, inciso XXXV, § 2º, alínea "a"`, `caput`, `parágrafo único`, `c/c`. The `§` is a level above the
  letter and the `inciso` is a Roman number.
- Courts: STF, STJ (Superior Tribunal de Justiça, not the Portuguese Supremo), TST, TSE, TRF1 to TRF6, TJSP and the other
  state courts, TRT, `REsp 1.234.567/SP`, `HC`, `ADI`, `Súmula 7`, CNJ numbers such as `0001234-56.2020.8.26.0100`.
- Companies `Ltda.`, `S/A`, `EIRELI`, `ME`, `EPP`; numbers CNPJ, CPF, OAB, NIRE; money `R$` and `reais`.
- Words: dezesseis, dezessete, dezenove, bilhão (10⁹, not 10¹²).
