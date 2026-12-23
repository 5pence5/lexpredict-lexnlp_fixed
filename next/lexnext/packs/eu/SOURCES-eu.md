# Sources of the EU tables

Retrieved 2026-12-23. This covers `data/eu_acts.json.gz`, `data/eu_cases.json.gz` and `data/eu_names.toml`.

These files contain facts taken from official metadata (CELEX, ELI and ECLI numbers, dates, document types,
validity, titles, names of parties). They hold no text of any act or judgment. The code is MIT; the data stays
under the terms below, which allow commercial reuse and ask for acknowledgement.

## Attribution to keep with the data

> Contains metadata from Cellar, Publications Office of the European Union, © European Union, reused under
> Commission Decision 2011/833/EU. Case-law metadata: source Court of Justice of the European Union.
> Retrieved 2026-12-23. Changed: selected, shortened and re-encoded. Only the Official Journal of the
> European Union and the versions published by the Court are authentic.

## 1. Cellar, the SPARQL endpoint: all three files

- Data: https://publications.europa.eu/webapi/rdf/sparql
- Licence record: https://data.europa.eu/api/hub/search/datasets/sparql-cellar-of-the-publications-office
  (dataset "Sparql and RESTful API access to European Union law and publications (CELLAR)").
  The distribution for this endpoint has the licence id `COM_REUSE`, label "European Commission reuse notice",
  pointing to http://data.europa.eu/eli/dec/2011/833/oj.

## 2. Commission Decision 2011/833/EU of 12 December 2011 on the reuse of Commission documents

- https://publications.europa.eu/resource/celex/32011D0833 (http://data.europa.eu/eli/dec/2011/833/oj)
- Article 1: "This Decision determines the conditions for the reuse of documents held by the Commission or on its
  behalf by the Publications Office of the European Union (the Publications Office) [...]"
- Article 4: "All documents shall be available for reuse: (a) for commercial or non-commercial purposes under the
  conditions laid down in Article 6; (b) without charge, subject to the provisions laid down in Article 9; and
  (c) without the need to make an individual application, unless otherwise provided in Article 7."
- Article 6(2), conditions that may apply: "(a) the obligation for the reuser to acknowledge the source of the
  documents; (b) the obligation not to distort the original meaning or message of the documents; (c) the
  non-liability of the Commission for any consequence stemming from the reuse."

## 3. Court of Justice of the European Union: case names, numbers and ECLIs

- https://curia.europa.eu/site/jcms/d2_5167/en/copyright
- "Editorial content and the case-law can be reproduced provided the source is acknowledged."
- "You may reproduce the judicial decisions found in the case-law database."

## 4. EUR-Lex legal notice: not confirmed word for word

- https://eur-lex.europa.eu/content/legal-notice/legal-notice.html
- The site answered our script with an empty page (HTTP 202, a check for browsers), so there is no quotation here.
  A web search summary of the notice says that legal documents may be reused for commercial or non-commercial
  purposes under Decision 2011/833/EU, and that EUR-Lex metadata is dedicated to the public domain under CC0 1.0.
  Someone should open the page in a browser and paste the exact sentences. Nothing was downloaded from EUR-Lex.

## Open point

The copyright page of the Publications Office portal
(https://op.europa.eu/en/web/about-us/legal-notices/publications-office-of-the-european-union-copyright) says:
"If you need further information regarding copyright issues, including the conditions under which the content of
the CELLAR, and of the EU Vocabularies may be re-used, please contact us at op-copyright@publications.europa.eu".
The licence record in section 1 answers the question for this endpoint, so we rely on that.

## Names in eu_names.toml

CELEX numbers and titles come from Cellar. The short names and abbreviations are our own editorial selection of
terms in general use, compared with the short names the acts print in their own titles. No list was copied.

## Rebuild

    python3 tools/build_eu_tables.py
    python3 tools/build_eu_tables.py --check-names

Delete `/tmp/eu-cache` first to take a new snapshot, then update the date above.
