# Names and places

Lists for the person, address and place finders. `scripts/build_gazetteer.py`
builds the `.gz` files.

| File | Content | Source |
| --- | --- | --- |
| `cities.tsv.gz` | Cities with 15,000 people or more: name, country, region code, population | [GeoNames](https://www.geonames.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reduced to four columns |
| `regions.tsv.gz` | States, provinces and other first-level regions | GeoNames, CC BY 4.0, reduced to three columns |
| `countries.csv` | ISO 3166-1 codes and names; other names in use were added by hand | GeoNames, CC BY 4.0, extended |
| `given_names.txt.gz` | Given names, without accents, borne by 15 people or more in Wikidata | [Wikidata](https://www.wikidata.org/), CC0 |
| `family_names.txt.gz` | Family names, without accents, borne by 25 people or more in Wikidata | Wikidata, CC0 |
| `common_words.txt.gz` | Words which contracts write in lower case | Counted for this project |

If you redistribute the GeoNames files, keep this credit.
