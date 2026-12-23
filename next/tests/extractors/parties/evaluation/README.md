# Measuring the party extractor

Download `CUAD_v1.json` from The Atticus Project (CC BY 4.0), then:

    python score.py --contracts CUAD_v1.json --split dev --errors
    python score_references.py --contracts CUAD_v1.json --split dev

Use `--errors` on `dev` only. `test` and `test2` are kept back: look at totals, never at their errors.
`gold.jsonl` has 277 contracts (118 `dev`, 80 `test`, 79 `test2`), `references.jsonl` has 400
expressions. The labels were made by AI models that saw the opening, the signature pages, one notices
clause and three windows of each contract. No person has checked them. Contracts are divided as in the
project's shared CUAD split. Sources and licences are in `lexnext/extractors/parties/SOURCES.md`.
