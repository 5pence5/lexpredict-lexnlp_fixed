# Sources of the French data

Retrieved 2026-12-23. This covers `data/laws/fr.tsv` and the facts in `data/lang/fr.toml`.

The files hold facts: rank, number, date, title, identifier and usual names of codes and acts, names of courts and of
legal forms. They hold no text of any provision or decision.

## Attribution to keep with the data

> Source: DILA (Direction de l'information légale et administrative), bases LEGI, CASS, CAPP, CNIL and CONSTIT,
> https://echanges.dila.gouv.fr/OPENDATA/, files named below, of 8 November 2026. Licence Ouverte 2.0.
> Changed: selected, shortened and re-encoded. Not an official version and not endorsed.

## 1. LEGI: every row of `data/laws/fr.tsv`

- File: https://echanges.dila.gouv.fr/OPENDATA/LEGI/Freemium_legi_global_20261108-140000.tar.gz (2026-11-08)
- Licence, from https://echanges.dila.gouv.fr/OPENDATA/LEGI/ (DILA_LEGI_Presentation_20170824.pdf): "Les données sont
  réutilisables gratuitement sous licence ouverte v2.0. Les réutilisateurs s'obligent à mentionner : la paternité des
  données (DILA) ; l'URL d'accès longue de téléchargement ; le nom du fichier téléchargé ainsi que la date du fichier."
- Taken: ID, CID, NATURE, NUM, ETAT, DATE_TEXTE and TITREFULL of each text.
- All codes, acts, ordinances and decree-laws of LEGI are listed. A decree is listed when three decisions of the
  archives in section 2 cite it. LEGI does not hold every older act that was repealed.
- `url` is the address of Légifrance for the LEGITEXT or JORFTEXT number in LEGI. The website could not be reached from
  our network, so the form of the address is checked against no page.
- The ELI address that `fr.toml` builds for a numbered act with its full date follows the ID_ELI fields of
  https://echanges.dila.gouv.fr/OPENDATA/JORF/, for example
  https://www.legifrance.gouv.fr/eli/decret/2026/12/21/2026-1221/jo/texte.

## 2. CASS, CAPP, CNIL and CONSTIT: usual names, decrees worth listing, seats of courts

- Files, all of 2026-11-08:
  - https://echanges.dila.gouv.fr/OPENDATA/CASS/Freemium_cass_global_20261108-140000.tar.gz
  - https://echanges.dila.gouv.fr/OPENDATA/CAPP/Freemium_capp_global_20261108-140000.tar.gz
  - https://echanges.dila.gouv.fr/OPENDATA/CNIL/Freemium_cnil_global_20261108-140000.tar.gz
  - https://echanges.dila.gouv.fr/OPENDATA/CONSTIT/Freemium_constit_global_20261108-140000.tar.gz
- Licence, from the presentation PDF in each folder: "Les données sont réutilisables gratuitement sous licence ouverte
  v2.0." with the same three duties as in section 1.
- A usual name ("loi Hoguet") is in the table only when a decision writes it beside the number or date of the act.
  `tools/build_fr.py cited` counts this. Names we know to stand for several acts are left out.
- `name_words` in `fr.toml`: small words that follow "société" and a name in CASS and CAPP and stand there with a capital
  too. `tools/build_fr.py names` lists them. Verbs were taken out, and some words of trades added, by hand. Only words are taken, no names.
- `[usual]` in `fr.toml`: of the decisions in CASS and CAPP that give a number with that date, 15 or more, at least 90 %
  give this act. `tools/build_fr.py usual` counts them.
- The usual short forms of codes ("C. civ.", "CESEDA") are our own editorial selection.
- The seats of the 36 courts of appeal in `fr.toml` each occur in CASS.

## 3. GLEIF: codes of legal forms (`elf` in `fr.toml`)

- Data: https://api.gleif.org/api/v1/entity-legal-forms
- Terms, https://www.gleif.org/en/meta/lei-data-terms-of-use: "The data available through the Access Service are provided
  under the CC0 licence, see CC0 1.0 Universal (CC0 1.0)."

## Read for testing only, nothing copied

JADE, INCA, JORF, ACCO, KALI and BALO, and newer files of the bases above, from the same DILA site.

## Not confirmed

data.gouv.fr and etalab.gouv.fr could not be reached, so the full text of the Licence Ouverte 2.0 is not quoted here.
Someone should open https://www.etalab.gouv.fr/licence-ouverte-open-licence/ and check that attribution as above is enough
beside MIT code.
