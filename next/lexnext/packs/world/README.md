# World pack

Finds laws that no other pack holds, and names their country. It has no list of laws, so it never gives a law an
identifier: `status` is `unresolved`, and `title`, `date`, `jurisdiction` and `fields` hold what the text says.

```python
from lexnext import extract

for item in extract("Rent follows section 12 of the Boat Sheds Act 2003.", locale="en-NZ"):
    print(item.text, item.value.jurisdiction, item.value.status)
```

## What it finds

| Extractor | What | Languages |
|---|---|---|
| `world.law` | Acts with or without a year, laws by number ("Act 17 of 1974", "Decree No. 77/2018/ND-CP"), Canadian volumes ("S.O. 2001, c. 25"), constitutions, codes of American counties, and the short names a text gives them | English |
| `world.local` | Laws by number of the Czech Republic, Slovakia, Sweden and Brazil, Latin American constitutions, and Canadian laws in French | the text's own |
| `world.treaty` | About 55 well-known treaties, ILO conventions by number, and treaties by their full title | English, French |

A well-known treaty is `resolved` and has a short id, such as `int:solas` or `int:ilo-c087`. Any other treaty is `unresolved`.

`fields` may hold `number`, `chapter`, `volume`, `revision`, `collection`, `original` (the title in the law's own language)
and `to` (the last year of "the Unfair Dismissals Acts 1977 - 2015").

## How it stays out of the way

All three extractors are fallbacks (`fallback=True` in their spec). Where another pack finds a law in the same place, that
result stays, even when it is shorter. Only a reference that the other pack could not resolve gives way.

## Which country

A country in the title or right after it decides ("the Swedish Act on Limitations", "(NSW)"), then `packs/countries.py`: the
clause on the governing law, the country of the locale, and the country that the text names most. Pass a full locale such as
`en-KE` when you know it. `jurisdiction` is empty when nothing tells.

## Limits

- The country is that of the document unless the text says otherwise. A foreign act named without its country gets the wrong one.
- An act without a year needs a title that says something: "the Act" and "the Principal Act" are left out.
- Rules and regulations without a year or number are left out, because clubs and companies make them too.
- The names of countries and treaties are common knowledge and were written by hand.
