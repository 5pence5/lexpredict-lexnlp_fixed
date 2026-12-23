# Sources of the Spanish data

Retrieved 2026-12-23. This covers `data/laws/es.tsv` and the facts in `data/lang/es.toml`.

The files hold facts: rank, number, date, BOE and ELI identifiers, titles and usual names of laws, names of courts
and of legal forms. They hold no text of any provision. The code is MIT; the table stays under the terms below.

## Attribution to keep with the data

> Basado en datos de la Agencia Estatal Boletín Oficial del Estado. https://www.boe.es
> Retrieved 2026-12-23. Changed: selected, shortened and re-encoded. Consolidated texts are for information only and
> have no legal force. The Agency does not take part in, sponsor or support this work.

## 1. Agencia Estatal Boletín Oficial del Estado: `data/laws/es.tsv` and the law names in `es.toml`

- Data: https://www.boe.es/datosabiertos/api/legislacion-consolidada, described at
  https://www.boe.es/datosabiertos/api/api.php. `tools/build_es.py` reads the whole list and writes the table.
- Terms: https://www.boe.es/informacion/aviso_legal/index.php (in force from 28 June 2024):
  - "Las presentes condiciones permiten la reutilización de los documentos sometidos a ellas para fines comerciales y
    no comerciales, siempre que dicho uso no constituya una actividad administrativa pública y que se realice una
    utilización diligente de los contenidos"
  - "La autorización de reutilización incluye: La copia, reproducción, distribución y difusión pública de la
    información. La modificación, adaptación, extracción, reordenación y combinación de la información"
  - The terms ask for the source to be cited, for the date of the last update to be given, and that nothing suggests
    official character or support.
- Not in the consolidated list, checked by its own record: Real Decreto Legislativo 1564/1989,
  https://www.boe.es/diario_boe/xml.php?id=BOE-A-1989-30361.
- Kinds of courts: Ley Orgánica 6/1985, del Poder Judicial,
  https://www.boe.es/buscar/act.php?id=BOE-A-1985-12666.
- Not used: the BOE's "Biblioteca Jurídica Digital", which is CC BY-NC-ND.

## 2. GLEIF, ISO 20275 entity legal forms: the codes of the Spanish legal forms

- Data: https://api.gleif.org/api/v1/entity-legal-forms
- Terms: https://www.gleif.org/en/meta/lei-data-terms-of-use: "The data available through the Access Service are
  provided under the CC0 licence, see CC0 1.0 Universal (CC0 1.0)." The page of the code list itself carries no
  licence sentence.

## 3. Written by hand

Citation patterns, abbreviations of laws (LEC, LSC, TRLGDCU, …), short names of courts, ordinals and number words are
common usage, written for this project. Each abbreviation points at a law that the build script checks against the BOE
list. Which abbreviation belongs to which law is our own statement; no source lists them.
