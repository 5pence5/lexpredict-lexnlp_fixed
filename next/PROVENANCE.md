# Provenance

The core contains no tables, word lists, models or datasets.
It was written from the 3.0 core specification, the Python documentation and public standards
(BCP 47 for locales, ISO 4217 for the form of currency codes, JSON Schema 2020-12),
without opening the source of LexNLP.

The clause outline in `lexnext/structure` (`numbering.py`, `mentions.py`, `labels.py`) comes from the
defined-terms extractor of this project, which was written for this package.

Extractors, packs and readers list their own sources in a `SOURCES.md` in their folder.
