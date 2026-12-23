# Sources of the Portuguese data

Retrieved 2026-12-23. This covers `data/laws/pt.tsv` and the facts in `data/lang/pt.toml`.

The files hold facts: rank, number, date, address, titles and usual names of acts, names of courts and of legal
forms. They hold no text of any provision.

## Attribution to keep with the data

> Fonte: Diário da República Eletrónico, Imprensa Nacional-Casa da Moeda, S. A. https://diariodarepublica.pt
> Retrieved 2026-12-23. Changed: selected, shortened and re-encoded. Not an official version and not endorsed.

## 1. Diário da República: `data/laws/pt.tsv` and the law names in `pt.toml`

- Data: the public search of https://diariodarepublica.pt. `tools/build_pt.py` reads the list of acts that have a
  consolidated version, then looks up by number the other acts that `pt.toml` names, and writes the table.
- Site notice, https://diariodarepublica.pt/dr/geral/avisos-legais: "O acesso universal e gratuito compreende a
  possibilidade de impressão, arquivo, pesquisa e livre acesso ao conteúdo dos atos publicados nas 1.ª e 2.ª séries do
  Diário da República." The notice names no licence and does not speak of reuse. The page footer reserves all rights.
- Reuse therefore rests on the law:
  - Lei n.º 26/2016, artigo 19.º, n.º 1, as worded by Lei n.º 68/2021
    (https://diariodarepublica.pt/dr/detalhe/lei/68-2021-170221042): "Os documentos administrativos cujo acesso seja
    autorizado, nos termos da presente lei, podem ser reutilizados para fins comerciais ou não comerciais, salvo o
    disposto em contrário na presente lei ou em legislação específica."
  - Decreto-Lei n.º 83/2016, preamble (https://diariodarepublica.pt/dr/detalhe/decreto-lei/83-2016-105371771), on this
    very service: "a disponibilização desses conteúdos em formatos passíveis de reutilização (dados abertos) de forma
    livre e integral, a todos os cidadãos".
  - Código do Direito de Autor (https://diariodarepublica.pt/dr/detalhe/decreto-lei/63-1985-326921), artigo 8.º, n.º 1:
    texts of laws and official decisions "não beneficiam de protecção".
  - Lei n.º 26/2016, artigo 19.º, n.º 5, in its first wording, asks to name the source and the date and not to distort
    the information. Hence the attribution above.
- **Open point.** Decreto-Lei n.º 122/2000, artigo 12.º, protects the maker of a database against reuse of a
  substantial part. The table takes seven short fields for a small share of the acts in the journal, but nobody at the
  Imprensa Nacional has confirmed that this is fine. Ask them if the table is to be sold on its own.
- ELI addresses (`https://data.dre.pt/eli/…`) follow the journal's own pattern with the date of publication. A sample
  of each kind of act was opened. The journal has none for acts before 1991 or for resolutions, so those have only
  the address of their page.
- No act was found for the Código Comercial and for the Código do IMT as such; they have an id but no act.

## 2. Courts

- Kinds and names of the judicial courts, the five Relações and the courts with special jurisdiction: Lei n.º 62/2013,
  https://diariodarepublica.pt/dr/detalhe/lei/62-2013-499514, and Decreto-Lei n.º 49/2014,
  https://diariodarepublica.pt/dr/detalhe/decreto-lei/49-2014-571615.
- Administrative courts: the two central courts are named in Lei n.º 62/2013, the kinds in Lei n.º 13/2002, https://diariodarepublica.pt/dr/detalhe/lei/13-2002-278029.
- Tribunal Arbitral do Desporto: Lei n.º 74/2013. Julgados de paz: Lei n.º 78/2001. Both in the same journal.
- Names of courts that no longer exist (Tribunal de Círculo, Varas, Supremo Tribunal Militar), the CAAD and the
  short forms (TRL, Rel. Porto, T.R.C. …) are common usage seen in decisions. No single official list was used.

## 3. Company forms

- GLEIF, Entity Legal Forms (ISO 20275), https://api.gleif.org/api/v1/entity-legal-forms, country PT.
- Terms, https://www.gleif.org/en/meta/lei-data-terms-of-use: "The data available through the Access Service are
  provided under the CC0 licence, see CC0 1.0 Universal (CC0 1.0)."

## 4. Used for tests only, nothing copied

- Decisions from dgsi.pt as republished in the dataset `hugosousa/dgsi` on Hugging Face, statutes and summaries from
  the Diário da República. The rules were run over them and samples were read. No passage is in this repository.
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
