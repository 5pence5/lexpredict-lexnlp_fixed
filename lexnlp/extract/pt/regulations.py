"""References to legislation in Portuguese, each as one annotation.

- Numbered acts, with their date: ``Lei nº 12.527, de 18 de novembro de 2011``, ``Decreto-Lei n.º 47344/66``,
  ``Portaria n.º 12-A/2019``, ``LC 101/2000``, ``Resolução CNJ nº 65/2008``, ``Regulamento (UE) 2016/679``;
- codes, constitutions and other acts known by a name or an abbreviation: ``Código Civil``, ``CLT``, ``CF/88``,
  ``Lei de Acesso à Informação``;
- provisions together with the act they belong to: ``art. 5º, inciso XXXV, da Constituição Federal``,
  ``§ 1º do art. 2º da Lei nº 8.666/1993``, ``artigo 405.º do Código Civil``;
- provisions on their own, ``art. 14, § 2º``, unless the text says that they are its own (``artigo 4.º do presente
  contrato``, ``art. 5º desta Lei``) or they are the heading of the provision.

``country`` follows from the act where it can: a Medida Provisória is Brazilian, the Código das Sociedades Comerciais
Portuguese. What several countries have ("Código Civil") goes to ``region``, Brazil by default. Acts cited in the
European manner ("Lei n.º 58/2019, de 8 de agosto") get no country without a ``region``: Portugal, Angola and Mozambique
all write them so.

The courts' súmulas are case law: see :mod:`lexnlp.extract.pt.citations`.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import bisect
import csv
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Final

import regex as re

from lexnlp.extract.common.annotations.regulation_annotation import RegulationAnnotation
from lexnlp.extract.common.base_path import lexnlp_base_path
from lexnlp.extract.pt.dates import MONTH_PTN
from lexnlp.extract.pt.regions import COUNTRY_NAMES, normalize_region

if TYPE_CHECKING:
    from pandas import DataFrame

_FLAGS = re.IGNORECASE | re.UNICODE
_EUROPEAN_UNION: Final = "European Union"

# --- numbered acts ------------------------------------------------------------------------------------------------------

_NUMBER_MARK: Final = r"(?:n(?:[úu]mero|[.\s]{0,2}[ºª°o]s?(?!\w)\.?|\.|r\.)s?\s*)"
_ACT_NUMBER: Final = r"(?:\d{1,3}(?:\.\d{3})+|\d{2}\s\d{3}(?!\d)|\d{1,5}(?!\d|\.\d))(?:-?\p{Lu}{1,2}(?=\s*[/\u2044\u2215,])|-\d{1,2}(?!\d))?"
# Text from PDF files often has a fraction slash: "Lei nº 9.494⁄96".
_SLASH: Final = r"[/\u2044\u2215]"
_ACT_YEAR: Final = rf"(?:\s?{_SLASH}\s?(?:\d{{4}}|\d{{2}})(?!\d)(?:/[AM](?!\w))?|-(?:19|20)\d{{2}}(?!\d))"
_ACT_DATE: Final = (
    rf"(?:\s*,?\s*(?:de|do\s+dia)\s+(?:\d{{1,2}}\s?(?:\.?[ºª°]\.?)?\s*de\s+{MONTH_PTN}(?:\s*,?\s*(?:de\s+)?\d{{4}}(?!\d))?"
    rf"|{MONTH_PTN}\s+de\s+\d{{4}}(?!\d)"
    r"|\d{1,2}[./-]\d{1,2}[./-](?:\d{4}|\d{2})(?!\d)|(?:19|20)\d{2}(?![\d/])))"
)
_LEVEL: Final = r"(?:\s+(?:federal|estadual|municipal|distrital))?"
# "RFB", "PRES/INSS", "CNJ", "ANVISA/RDC"; "BCB", "da Anvisa", "do CONTRAN"
_ISSUER: Final = r"(?:\s+(?:d[aeo]\s+)?(?-i:\p{Lu}[\p{Lu}\p{Ll}]*\p{Lu}[\p{L}]*)(?:[/-](?-i:\p{Lu}{2,}))*)?"
_ACT_TYPES: Final = (
    # act, and the countries which have it; none if it may come from more than one
    (rf"lei\s+complementar{_LEVEL}", "BR"),
    (r"lei\s+delegada", "BR"),
    (r"lei\s+(?:federal|estadual|municipal|distrital)", "BR"),
    (r"lei\s+constitucional", None),
    (r"lei\s+org[âa]nica(?:\s+municipal)?|lei\s+ordin[áa]ria", None),
    (rf"lei{_LEVEL}", None),
    (r"decreto\s+legislativo\s+regional|decreto\s+regulamentar\s+regional|decreto\s+regulamentar", "PT"),
    (r"decreto\s+legislativo\s+presidencial", "AO"),
    (r"decreto\s+presidencial", None),
    (r"decreto\s+do\s+presidente\s+da\s+rep[úu]blica", "PT"),
    (r"decreto\s+legislativo", None),
    (r"decreto[\s-]+lei|dec\.?-lei|d\.\s?l\.", None),
    (r"decreto\s+(?:federal|estadual|municipal|distrital)", "BR"),
    (r"decreto", None),
    (r"medida\s+provis[óo]ria", "BR"),
    (r"emenda\s+constitucional|emenda\s+regimental", "BR"),
    (r"instru[çc][ãa]o\s+normativa(?:\s+conjunta)?", "BR"),
    (r"instru[çc][ãa]o(?=\s+(?-i:\p{Lu}{2}))", "BR"),
    (r"resolu[çc][ãa]o\s+da\s+assembleia\s+da\s+rep[úu]blica", "PT"),
    (r"resolu[çc][ãa]o\s+do\s+conselho\s+de\s+ministros", None),
    (r"resolu[çc][ãa]o(?:\s+(?:conjunta|normativa|administrativa|homologat[óo]ria))?", None),
    (r"portaria(?:\s+(?:interministerial|normativa|conjunta|ministerial))?", None),
    (r"ato\s+(?:normativo|declarat[óo]rio(?:\s+(?:interpretativo|executivo))?|conjunto|cotepe(?:/icms)?)", "BR"),
    (r"carta[-\s]circular|circular", None),
    (r"provimento|delibera[çc][ãa]o|orienta[çc][ãa]o\s+normativa|nota\s+t[ée]cnica|conv[êe]nio\s+icms", "BR"),
    (r"despacho(?:\s+normativo)?|aviso|regulamento", None),
)
# Abbreviations of acts: they need a number which looks like one of an act.
_ACT_ABBREVIATIONS: Final = (
    (r"LC|EC|MP|MPV|IN", "BR"),
    (r"DL|Dec\.-?Lei|Dec\.", None),
)

_ACT_TYPE_PTN = "|".join(f"(?:{act})" for act, _ in _ACT_TYPES)
_ABBREVIATION_PTN = "|".join(act for act, _ in _ACT_ABBREVIATIONS)
_NUMBERED_PTN: Final = (
    rf"(?:(?:{_ACT_TYPE_PTN})(?!\w){_ISSUER}\s*,?\s*{_NUMBER_MARK}?{_ACT_NUMBER}{_ACT_YEAR}?{_ACT_DATE}?"
    rf"|(?-i:{_ABBREVIATION_PTN})(?:\s+(?-i:\p{{Lu}}{{2,}}))?\s*"
    rf"(?:{_NUMBER_MARK}{_ACT_NUMBER}{_ACT_YEAR}?|(?:\d{{1,3}}(?:\.\d{{3}})+{_ACT_YEAR}?|{_ACT_NUMBER}{_ACT_YEAR})){_ACT_DATE}?)"
)
_NUMBERED_ACT = rf"(?<![\w-]){_NUMBERED_PTN}"
# "Leis nºs 8.666/1993 e 10.520/2002": the later ones have a number only
_PLURAL_ACT_RE = re.compile(
    rf"(?<!\w)(?:leis(?:\s+complementares|\s+federais|\s+estaduais)?|decretos(?:-leis|\s+federais)?|medidas\s+provis[óo]rias|"
    rf"emendas\s+constitucionais|resolu[çc][õo]es|portarias|instru[çc][õo]es\s+normativas){_ISSUER}\s+{_NUMBER_MARK}?"
    rf"(?P<first>{_ACT_NUMBER}{_ACT_YEAR}?{_ACT_DATE}?)(?!\d)",
    _FLAGS,
)
_NEXT_ACT_RE = re.compile(
    rf"\s*(?:,\s*(?:e\s+)?|e\s+)(?:a\s+|o\s+)?{_NUMBER_MARK}?(?P<next>(?:{_ACT_NUMBER}{_ACT_YEAR}|\d{{1,3}}(?:\.\d{{3}})+){_ACT_DATE}?)(?!\d)",
    _FLAGS,
)

_EU_ACT: Final = (
    r"(?<!\w)(?:regulamento|diretiva|directiva|decis[ãa]o(?:-quadro)?)(?:\s+(?:de\s+execu[çc][ãa]o|delegad[oa]))?\s+"
    rf"(?:\((?:UE|CE|CEE|UE,\s*Euratom|Euratom|PESC)\)\s*{_NUMBER_MARK}?\d{{1,4}}/\d{{1,4}}(?:/(?:UE|CE|CEE|JAI|PESC))?"
    rf"|{_NUMBER_MARK}?\d{{2,4}}/\d{{1,4}}/(?:UE|CE|CEE|JAI|PESC|Euratom))(?!\w)"
    r"(?:\s*,?\s*do\s+(?:parlamento\s+europeu(?:\s+e\s+do\s+conselho)?|conselho)|\s*,?\s*da\s+comiss[ãa]o)?"
    rf"{_ACT_DATE}?"
)

# --- acts known by a name -----------------------------------------------------------------------------------------------

# Name or abbreviation, official name, country: None if several have one of that name.
_NAMED_ACTS: Final = (
    (
        r"constitui[çc][ãa]o(?:\s+da\s+rep[úu]blica(?:\s+federativa)?\s+do\s+brasil|\s+federal|\s+brasileira)",
        "Constituição Federal",
        "BR",
    ),
    (r"constitui[çc][ãa]o\s+(?:da\s+rep[úu]blica\s+)?portuguesa", "Constituição da República Portuguesa", "PT"),
    (r"constitui[çc][ãa]o\s+da\s+rep[úu]blica\s+de\s+angola", "Constituição da República de Angola", "AO"),
    (r"constitui[çc][ãa]o\s+da\s+rep[úu]blica\s+de\s+mo[çc]ambique", "Constituição da República de Moçambique", "MZ"),
    (r"constitui[çc][ãa]o\s+estadual", "Constituição Estadual", "BR"),
    (r"constitui[çc][ãa]o\s+da\s+rep[úu]blica", "Constituição da República", None),
    (r"(?-i:CRFB|CF)", "Constituição Federal", "BR"),
    (r"(?-i:CRP)", "Constituição da República Portuguesa", "PT"),
    (r"consolida[çc][ãa]o\s+das\s+leis\s+do\s+trabalho|(?-i:CLT)", "Consolidação das Leis do Trabalho", "BR"),
    (
        r"c[óo]digo\s+(?:de\s+(?:prote[çc][ãa]o\s+e\s+)?defesa|brasileiro\s+de\s+defesa)\s+do\s+consumidor|(?-i:CDC)",
        "Código de Defesa do Consumidor",
        "BR",
    ),
    (r"c[óo]digo\s+tribut[áa]rio\s+nacional|(?-i:CTN)", "Código Tributário Nacional", "BR"),
    (r"c[óo]digo\s+de\s+tr[âa]nsito(?:\s+brasileiro)?|(?-i:CTB)", "Código de Trânsito Brasileiro", "BR"),
    (r"c[óo]digo\s+florestal", "Código Florestal", "BR"),
    (r"c[óo]digo\s+eleitoral", "Código Eleitoral", "BR"),
    (r"c[óo]digo\s+comercial", "Código Comercial", None),
    (r"estatuto\s+da\s+crian[çc]a\s+e\s+do\s+adolescente|(?-i:ECA)", "Estatuto da Criança e do Adolescente", "BR"),
    (r"estatuto\s+d[ao]\s+(?:pessoa\s+idosa|idoso)", "Estatuto da Pessoa Idosa", "BR"),
    (r"estatuto\s+da\s+cidade", "Estatuto da Cidade", "BR"),
    (r"estatuto\s+da\s+advocacia(?:\s+e\s+da\s+(?-i:OAB))?", "Estatuto da Advocacia", "BR"),
    (
        r"lei\s+geral\s+de\s+prote[çc][ãa]o\s+de\s+dados(?:\s+pessoais)?|(?-i:LGPD)",
        "Lei Geral de Proteção de Dados Pessoais",
        "BR",
    ),
    (
        r"lei\s+de\s+introdu[çc][ãa]o\s+[àa]s\s+normas\s+do\s+direito\s+brasileiro|(?-i:LINDB)",
        "Lei de Introdução às Normas do Direito Brasileiro",
        "BR",
    ),
    (r"lei\s+maria\s+da\s+penha", "Lei Maria da Penha", "BR"),
    (r"marco\s+civil\s+da\s+internet", "Marco Civil da Internet", "BR"),
    (
        r"(?-i:ADCT)|ato\s+das\s+disposi[çc][õo]es\s+constitucionais\s+transit[óo]rias",
        "Ato das Disposições Constitucionais Transitórias",
        "BR",
    ),
    (r"c[óo]digo\s+das\s+sociedades\s+comerciais", "Código das Sociedades Comerciais", "PT"),
    (r"c[óo]digo\s+dos\s+contratos\s+p[úu]blicos|(?-i:CCP)", "Código dos Contratos Públicos", "PT"),
    (r"c[óo]digo\s+do\s+procedimento\s+administrativo|(?-i:CPA)", "Código do Procedimento Administrativo", None),
    (
        r"c[óo]digo\s+de\s+processo\s+nos\s+tribunais\s+administrativos|(?-i:CPTA)",
        "Código de Processo nos Tribunais Administrativos",
        "PT",
    ),
    (
        r"c[óo]digo\s+de\s+procedimento\s+e\s+de\s+processo\s+tribut[áa]rio|(?-i:CPPT)",
        "Código de Procedimento e de Processo Tributário",
        "PT",
    ),
    (
        r"c[óo]digo\s+da\s+insolv[êe]ncia\s+e\s+da\s+recupera[çc][ãa]o\s+de\s+empresas|(?-i:CIRE)",
        "Código da Insolvência e da Recuperação de Empresas",
        "PT",
    ),
    (r"c[óo]digo\s+de\s+processo\s+do\s+trabalho|(?-i:CPT)", "Código de Processo do Trabalho", None),
    (r"c[óo]digo\s+do\s+trabalho", "Código do Trabalho", "PT"),
    (r"c[óo]digo\s+do\s+(?:imposto\s+sobre\s+o\s+valor\s+acrescentado|iva)|(?-i:CIVA)", "Código do IVA", "PT"),
    (
        r"c[óo]digo\s+do\s+(?:imposto\s+sobre\s+o\s+rendimento\s+das\s+pessoas\s+singulares|irs)|(?-i:CIRS)",
        "Código do IRS",
        "PT",
    ),
    (
        r"c[óo]digo\s+do\s+(?:imposto\s+sobre\s+o\s+rendimento\s+das\s+pessoas\s+coletivas|irc)|(?-i:CIRC)",
        "Código do IRC",
        "PT",
    ),
    (r"c[óo]digo\s+dos\s+valores\s+mobili[áa]rios", "Código dos Valores Mobiliários", "PT"),
    (r"c[óo]digo\s+da\s+propriedade\s+industrial", "Código da Propriedade Industrial", None),
    (r"c[óo]digo\s+do\s+registo\s+(?:comercial|civil|predial)", "", "PT"),
    (r"novo\s+regime\s+do\s+arrendamento\s+urbano|(?-i:NRAU)", "Novo Regime do Arrendamento Urbano", "PT"),
    (
        r"estatuto\s+dos\s+tribunais\s+administrativos\s+e\s+fiscais|(?-i:ETAF)",
        "Estatuto dos Tribunais Administrativos e Fiscais",
        "PT",
    ),
    (
        r"lei\s+da\s+organiza[çc][ãa]o\s+do\s+sistema\s+judici[áa]rio|(?-i:LOSJ)",
        "Lei da Organização do Sistema Judiciário",
        "PT",
    ),
    (r"lei\s+geral\s+tribut[áa]ria|(?-i:LGT)", "Lei Geral Tributária", None),
    (r"lei\s+geral\s+do\s+trabalho", "Lei Geral do Trabalho", "AO"),
    (r"(?:novo\s+)?c[óo]digo\s+civil(?:\s+(?:brasileiro|portugu[êe]s))?|(?-i:CCB)", "Código Civil", None),
    (r"(?:novo\s+)?c[óo]digo\s+de\s+processo\s+civil|(?-i:N?CPC)", "Código de Processo Civil", None),
    (r"c[óo]digo\s+de\s+processo\s+penal\s+militar|(?-i:CPPM)", "Código de Processo Penal Militar", "BR"),
    (r"c[óo]digo\s+penal\s+militar|(?-i:CPM)", "Código Penal Militar", "BR"),
    (r"c[óo]digo\s+de\s+processo\s+penal|(?-i:CPP)", "Código de Processo Penal", None),
    (r"c[óo]digo\s+penal", "Código Penal", None),
    (
        r"regulamento\s+geral\s+(?:sobre\s+a|de)\s+prote[çc][ãa]o\s+de\s+dados|(?-i:RGPD)",
        "Regulamento Geral sobre a Proteção de Dados",
        "EU",
    ),
    (
        r"tratado\s+sobre\s+o\s+funcionamento\s+da\s+uni[ãa]o\s+europeia|(?-i:TFUE)",
        "Tratado sobre o Funcionamento da União Europeia",
        "EU",
    ),
    (r"tratado\s+da\s+uni[ãa]o\s+europeia|(?-i:TUE)", "Tratado da União Europeia", "EU"),
    (
        r"carta\s+dos\s+direitos\s+fundamentais(?:\s+da\s+uni[ãa]o\s+europeia)?|(?-i:CDFUE)",
        "Carta dos Direitos Fundamentais da União Europeia",
        "EU",
    ),
    (
        r"conven[çc][ãa]o\s+europeia\s+dos?\s+direitos\s+(?:do\s+homem|humanos)|(?-i:CEDH)",
        "Convenção Europeia dos Direitos Humanos",
        "INT",
    ),
    (
        r"conven[çc][ãa]o\s+americana\s+(?:sobre|de)\s+direitos\s+humanos",
        "Convenção Americana sobre Direitos Humanos",
        "INT",
    ),
)
_NAMED_YEAR: Final = r"(?:\s?/\s?(?:19|20)?\d{2}(?![\d/.])|\s+de\s+(?:19|20)\d{2}(?!\d))?"
_NAMED_ACT = rf"(?<!\w)(?:{'|'.join(name for name, _, _ in _NAMED_ACTS)})(?!\w){_NAMED_YEAR}"
_NAMED_ACT_RES = [
    (re.compile(rf"(?:{name}){_NAMED_YEAR}", _FLAGS), title, country) for name, title, country in _NAMED_ACTS
]
# These are too short to mean an act anywhere but behind one of its provisions: "art. 421 do CC".
_SHORT_NAMES: Final = {
    "CC": ("Código Civil", None),
    "CP": ("Código Penal", None),
    "CT": ("Código do Trabalho", "PT"),
    "CE": ("Constituição Estadual", "BR"),
    "CSC": ("Código das Sociedades Comerciais", "PT"),
    "CPI": ("Código da Propriedade Industrial", "PT"),
    "CVM": ("Código dos Valores Mobiliários", "PT"),
    "RIR": ("Regulamento do Imposto de Renda", "BR"),
    "RISTF": ("Regimento Interno do Supremo Tribunal Federal", "BR"),
    "RISTJ": ("Regimento Interno do Superior Tribunal de Justiça", "BR"),
    "LEP": ("Lei de Execução Penal", "BR"),
    "LRF": ("Lei de Responsabilidade Fiscal", "BR"),
    "LOMAN": ("Lei Orgânica da Magistratura Nacional", "BR"),
    "LODF": ("Lei Orgânica do Distrito Federal", "BR"),
    "RITST": ("Regimento Interno do Tribunal Superior do Trabalho", "BR"),
    "RITCU": ("Regimento Interno do Tribunal de Contas da União", "BR"),
    "RI/TCU": ("Regimento Interno do Tribunal de Contas da União", "BR"),
    "LTC": ("Lei do Tribunal Constitucional", "PT"),
}
_SHORT_NAME = rf"(?<!\w)(?-i:{'|'.join(sorted(_SHORT_NAMES, key=len, reverse=True))})(?!\w){_NAMED_YEAR}"

# "Lei de Acesso à Informação", "Lei do Imposto sobre a Renda": capitals tell where the name ends.
_NAME_WORD: Final = r"(?-i:\p{Lu}(?:[\p{L}\d]|\.(?=[\p{L}\d]))*(?:-\p{L}+)*)"
_SPACE: Final = r"(?:[^\S\n]+(?:\n[^\S\n]*)?|\n[^\S\n]*)"  # at most one line break
_NAME_LINK: Final = (
    rf"(?:{_SPACE}(?:de|da|do|das|dos|e|à|às|ao|aos|a|o|as|os|em|sobre|por|para|contra|no|na|nos|nas|entre)){{1,3}}"
)
_NAME_TAIL: Final = rf"{_NAME_WORD}(?:(?:{_NAME_LINK})?{_SPACE}{_NAME_WORD}){{0,8}}(?:(?:,{_SPACE}{_NAME_WORD}){{1,4}}{_SPACE}e{_SPACE}{_NAME_WORD}(?:(?:{_NAME_LINK})?{_SPACE}{_NAME_WORD}){{0,8}})?(?<!\.)"
_OTHER_NAMES: Final = (
    rf"(?<!\w)(?-i:Lei|LEI)(?:\s+(?-i:Geral|Orgânica|Federal|Nacional|Básica|Uniforme|Complementar))?(?=\s+(?:d[aeo]s?|sobre|contra|para)\s){_NAME_LINK}{_SPACE}{_NAME_TAIL}"
    rf"|(?<!\w)(?-i:Lei)\s+(?-i:Anticorrupção|Seca|Áurea|Kandir|Pelé|Rouanet|Orgânica|Anticrime)(?!\w)"
    rf"|(?<!\w)(?-i:Estatuto|Convenção|Tratado|Protocolo|Pacto){_NAME_LINK}{_SPACE}{_NAME_TAIL}"
)
# Bodies which issue rules are in the list of triggers, but aren't rules themselves.
_BODIES: Final = (
    *("ministério", "secretaria", "comissão", "conselho", "agência", "autarquia", "departamento", "diretoria", "banco"),
    *("superintendência", "procuradoria", "defensoria", "controladoria", "receita", "caixa", "tribunal", "junta"),
    *("instituto", "câmara", "senado", "assembleia"),
)

# --- provisions ---------------------------------------------------------------------------------------------------------

_ORDINAL: Final = r"(?:\s?(?:\.?[ºª°]|o(?!\w)))"
_ARTICLE_NUMBER: Final = (
    rf"\d{{1,2}}\.\d{{3}}(?!\d)(?:-\p{{Lu}}{{1,2}}(?!\w))?|\d{{1,4}}(?![\d/]){_ORDINAL}?(?:-\p{{Lu}}{{1,2}}(?!\w))?"
)
_ROMAN: Final = r"(?-i:(?=[IVXLCDM])[IVXLCDM]{1,8})(?:-\p{Lu})?(?!\w)"
_QUOTED_LETTER: Final = r"[\"'“”‘’«]?\p{L}{1,2}[\"'“”‘’»]?(?!\w)\)?"
_WORD_ORDINAL: Final = r"(?:[úu]nico|primeiro|segundo|terceiro|quarto|quinto|sexto|s[ée]timo|oitavo|nono|d[ée]cimo)"
_AND: Final = r"\s*(?:,\s*(?:e\s+)?|e\s+|a\s+|ou\s+|/\s*|-\s*)"
_PARAGRAPH: Final = rf"(?:§{{1,2}}\s*\d+{_ORDINAL}?(?:-\p{{Lu}}(?!\w))?(?:{_AND}(?:§\s*)?\d+(?:{_ORDINAL}(?!\s*(?:dias|anos|meses))|(?=\s*(?:,|\)|e\s|d[aeo]\s))))*|par[áa]grafos?\s+(?:{_WORD_ORDINAL}|\d+{_ORDINAL}?)|par\.\s*[úu]n(?:ico|\.))"
_INCISO: Final = rf"inc(?:isos?|s?\.)\s*{_ROMAN}(?:{_AND}{_ROMAN})*"
_LETTER: Final = (
    rf"(?:al[íi]neas?|al\.|letras?|let\.)\s*{_QUOTED_LETTER}(?:{_AND}{_QUOTED_LETTER}(?=\s*(?:,|\)|e\s|d[aeo]\s)))*"
)
_PLACE: Final = rf"(?:caput|[\"“”]caput[\"“”]|itens|item)(?!\w)(?:\s*\d+(?:\.\d+)*)?|n(?:\.\s?[ºo]s?|[º°]s?|[úu]meros?)\s*\d+(?!\d|[./]\d)(?:{_AND}\d+(?=\s*(?:,|e\s|d[aeo]\s)))*|1\.ª\s+parte|(?:primeira|segunda|1ª|2ª|parte)\s+(?:parte|final)|in\s+fine"
_ANNEX: Final = r"anexos?\s+(?:(?-i:[IVXLC]{1,7}|[A-Z])|\d{1,2})(?:-?\p{Lu})?(?!\w)"
_DETAIL: Final = rf"(?:{_PARAGRAPH}|{_INCISO}|{_LETTER}|{_PLACE}|{_ANNEX})"
# Behind the article the inciso and the letter need no name: "art. 5º, XXXV, a".
# A letter without quotes may be a word ("art. 5º, e da Lei"), so what follows must show that it isn't one.
_BARE_DETAIL: Final = (
    rf"(?:{_ROMAN}(?:{_AND}{_ROMAN})*|(?<=[IVXLC\d]\s*,\s*)\p{{L}}(?=\s*,\s*d[aeo]s?\s)|[\"'“‘«]\p{{L}}[\"'”’»])"
)
_AN_ARTICLE: Final = (
    rf"(?<!\w)(?P<plural>artigos|arts)?(?(plural)\.?|(?:artigo|art\.?))(?!\w)\s*(?:{_ARTICLE_NUMBER})(?!\s?%)"
)
_NOT_A_COUNT: Final = r"(?!\s*(?:dias|anos|meses|horas|por\s+cento|%))"
_ANY_ACT: Final = rf"(?:{_EU_ACT}|{_NUMBERED_ACT}|{_NAMED_ACT}|{_OTHER_NAMES})"

_PROVISION_START_RE = re.compile(rf"{_AN_ARTICLE}|(?<!\w)(?:{_DETAIL})", _FLAGS)
# What may follow in one reference: "art. 5º, § 2º, e 6º", "inciso II do § 1º do art. 5º"
_PROVISION_NEXT_RE = re.compile(
    rf"(?:(?P<of>\s*,?\s+d(?:[ao]s?|e)\s+)|(?P<and>\s*(?:,\s*)?(?:(?:e|ou|a|c/c)\s+)?))"
    rf"(?:(?P<article>{_AN_ARTICLE})|(?P<detail>{_DETAIL})|(?P<bare>{_BARE_DETAIL})|(?P<number>(?:{_ARTICLE_NUMBER}){_NOT_A_COUNT}))",
    _FLAGS,
)
_OWN_ARTICLE_AHEAD_RE = re.compile(r"\s+d[ao]s?\s+(?:art|§|n\.?\s?[º°]|par[áa]grafo)", _FLAGS)
_AND_FOLLOWING_RE = re.compile(r"\s+(?:e\s+(?:seguintes|ss\.|segs?\.)|et\s+seq\.)", _FLAGS)
_ITS_ACT_RE = re.compile(
    r"(?:\s*,?\s*(?:todos\s+|ambos\s+)?(?:d[ao]s?|de|n[ao])\s+"
    r"(?:(?:refe?rid[ao]|mencionad[ao]|citad[ao]|mesm[ao]|nov[ao]|vigente|atual)\s+)?|\s*/\s*|\s*,?\s+)"
    rf"(?P<act>{_ANY_ACT}|{_SHORT_NAME}|(?-i:Regimento\s+Interno)(?:{_NAME_LINK}{_SPACE}{_NAME_TAIL})?|(?-i:Constituição|Carta\s+(?:Magna|Pol[íi]tica)|Lei\s+Maior)(?!\w))",
    _FLAGS,
)
_ACT_RE = re.compile(_ANY_ACT, _FLAGS)
# "Código de Defesa do Consumidor (Lei nº 8.078, de 1990)", "Lei nº 13.709/2018 (LGPD)": one act, named twice
_SAME_ACT_RE = re.compile(rf"\s*\(\s*(?:{_ANY_ACT})(?:\s*\)|(?=\s*[,;]))", _FLAGS)
# "Diário da República, 1.ª série, n.º 151, de 8 de agosto de 2019", "DR n.º 151/2019, Série I". The page footers of
# the journal have no comma behind the series.
_JOURNAL_RE = re.compile(
    r"(?<!\w)(?:Diário\s+da\s+República|(?-i:D\.?R\.?))(?:\s*,\s*|\s+)"
    rf"(?:{_NUMBER_MARK}\d{{1,3}}(?:/\d{{4}})?(?:\s*,\s*(?:(?:\d\.?\s?[ªa]\s+)?série(?:\s+I{{1,3}}(?!\w))?(?:-[AB](?!\w))?|(?-i:I{{1,3}})\s+série))?"
    rf"|(?:\d\.?\s?[ªa]\s+série|(?-i:I{{1,3}})\s+série|série\s+(?-i:I{{1,3}})(?!\w))(?:-[AB](?!\w))?\s*,\s*{_NUMBER_MARK}\d{{1,3}}(?:/\d{{4}})?)"
    rf"(?:\s*,?\s*de\s+\d{{4}}-\d{{2}}-\d{{2}}(?!\d)|{_ACT_DATE})?",
    _FLAGS,
)
# "arts. 30 da Lei 12.973/2014 e 10 da LC nº 160/2017"
_NEXT_ARTICLE_RE = re.compile(rf"\s*(?:,\s*(?:e\s+)?|e\s+)(?P<article>(?:{_ARTICLE_NUMBER}){_NOT_A_COUNT})", _FLAGS)

ARTICLE_REFERENCE_RE = re.compile(rf"(?P<full>{_AN_ARTICLE}(?:\s*,?\s*{_DETAIL}|\s*,\s*{_BARE_DETAIL})*+)", _FLAGS)
# "§ 2º do art. 14", "inciso II do art. 5º", "alínea a do art. 12"
PARAGRAPH_LEADING_REFERENCE_RE = re.compile(rf"(?P<full>(?<!\w){_DETAIL}\s+do\s+{_AN_ARTICLE})", _FLAGS)
FORMAL_CITATION_RE = re.compile(rf"(?P<full>{_NUMBERED_ACT})", _FLAGS)
_EU_ACT_RE = re.compile(_EU_ACT, _FLAGS)

# "artigo 4.º do presente contrato", "art. 5º desta Lei", "art. 2º da mesma Lei" without a name
_OWN_PROVISION_RE = re.compile(
    r"\s*,?\s*(?:(?:d[ao]s?\s+)?(?:presentes?|pr[óo]pri[ao])\s|dest[ae]s?\s|(?:supra|infra)(?!\w)|d[ao]s?\s+(?:contrato|estatutos?|acordo|instrumento|edital|regulamento\s+interno|contrato\s+social)(?!\w))",
    _FLAGS,
)
_HEADING_BEFORE_RE = re.compile(r"(?:^|\n)[\s“\"'(]*$")

# "Lei n.º 58/2019, de 8 de agosto": day and month without a year, or a letter behind the number
_EUROPEAN_MANNER_RE = re.compile(
    rf"/\s?(?:\d{{4}}|\d{{2}})(?:/[AM])?\s*,\s*de\s+\d{{1,2}}\s?(?:\.?[ºª°])?\s*de\s+{MONTH_PTN}(?!\s*,?\s*(?:de\s+)?\d)|\d-?\p{{Lu}}{{1,2}}\s*/\s*\d",
    _FLAGS,
)
_NUMBER_AND_YEAR_RE = re.compile(
    r"(?P<number>\d{1,3}(?:[.\s]\d{3})+|\d+)(?:\s?[/\u2044\u2215]\s?(?P<year>\d{4}|\d{2}))?(?!\d)"
)


def _country_of_numbered_act(act: str, region: str | None) -> str:
    """Return the name of the country whose act this is, or "" if the reference leaves it open."""
    kind = next((country for name, country in _ACT_TYPES if re.match(rf"(?:{name})(?!\w)", act, _FLAGS)), None)
    if kind is None:
        kind = next((country for name, country in _ACT_ABBREVIATIONS if re.match(rf"(?:{name})(?!\w)", act)), None)
    if kind:
        return COUNTRY_NAMES[kind]
    if region:
        return COUNTRY_NAMES[normalize_region(region)]
    numbers = _NUMBER_AND_YEAR_RE.search(act)
    number = int(re.sub(r"\D", "", numbers["number"])) if numbers else 0
    year = numbers["year"] if numbers and numbers["year"] else ""
    if re.match(r"dec\S*[\s-]+lei|d\.?\s?l", act, _FLAGS):
        # Brazil numbered its decree-laws up to 9.914 (1946), then up to 2.481 (1988). Five digits: Portugal, until 1973.
        if number > 9_999:
            return COUNTRY_NAMES["PT"]
        if len(year) == 4 and int(year) > 1988:
            return ""
    if _EUROPEAN_MANNER_RE.search(act):
        return ""
    # Brazil's federal laws are numbered in one series since 1946. 58/2019 can't be one of them.
    if re.match(r"lei\s+n?\W*[ºo°.]*\s*\d", act, _FLAGS) and number < 1_000 and len(year) == 4 and int(year) > 1960:
        return ""
    return COUNTRY_NAMES["BR"]


def _read_triggers(rows: Iterable[tuple[str, str]]) -> list[str]:
    return [trigger for trigger, position in rows if position == "start"]


class RegulationsParser:
    """Finds the references to legislation. See the module's description for what counts as one."""

    DEFAULT_COUNTRY = "Brazil"

    def __init__(self, regulations_dataframe: "DataFrame | None" = None):
        """
        Parameters:
            regulations_dataframe: kinds of rules in a column "trigger", with "start" in a column "position". They are
                looked for with a name in capitals behind them: "Regimento Interno do Tribunal". Defaults to
                lexnlp/config/pt/pt_regulations.csv.
        """
        self.regulations_dataframe = regulations_dataframe
        if regulations_dataframe is None:
            path = Path(lexnlp_base_path) / "lexnlp/config/pt/pt_regulations.csv"
            with path.open(encoding="utf-8", newline="") as file:
                self.start_triggers = _read_triggers((row["trigger"], row["position"]) for row in csv.DictReader(file))
        else:
            columns = regulations_dataframe[["trigger", "position"]]
            self.start_triggers = _read_triggers(columns.itertuples(index=False, name=None))
        kinds = sorted((t for t in self.start_triggers if not t.startswith(_BODIES)), key=len, reverse=True)
        names = "|".join(re.escape(_capitalize(kind)) for kind in kinds)
        self._named_rule_re = (
            # "Código Tributário Municipal", but "Lei Complementar Federal" isn't the name of one
            re.compile(
                rf"(?<!\w)(?:{names})(?:{_NAME_LINK}|(?<=Código \p{{L}}{{1,12}}|Regimento Interno)){_SPACE}{_NAME_TAIL}",
                re.UNICODE,
            )
            if kinds
            else None
        )

    def parse(self, text: str, locale: str = "pt", *, region: str | None = None) -> Generator[RegulationAnnotation]:
        """
        Yield the references in ``text`` in reading order.

        Parameters:
            text: text to scan
            locale: put on the annotations
            region: country of the acts which more than one country has (see the module's description)
        """
        if region:
            normalize_region(region)
        found = self._find_references(text, locale, region)
        taken = sorted(ant.coords for ant in found)
        for match in _JOURNAL_RE.finditer(text):
            if _is_free(taken, match.span()):
                # Portugal and Angola both call their official journal so
                country = COUNTRY_NAMES[normalize_region(region)] if region else ""
                found.append(_annotate(text, match.span(), locale, country))
        for coords in self._find_named_rules(text):
            if _is_free(taken, coords):
                found.append(_annotate(text, coords, locale, COUNTRY_NAMES[normalize_region(region)]))
        yield from sorted(found, key=lambda ant: ant.coords)

    def _find_named_rules(self, text: str) -> list[tuple[int, int]]:
        if self._named_rule_re is None:
            return []
        return [match.span() for match in self._named_rule_re.finditer(text)]

    @staticmethod
    def _find_references(text: str, locale: str, region: str | None) -> list[RegulationAnnotation]:
        found: list[RegulationAnnotation] = []
        lists = {match.start("first"): match for match in _PLURAL_ACT_RE.finditer(text)}
        for match in lists.values():
            country = _country_of_numbered_act(match.group(), region)
            found.append(_annotate(text, match.span(), locale, country))
            end = match.end()
            while following := _NEXT_ACT_RE.match(text, end):
                found.append(_annotate(text, following.span("next"), locale, country))
                end = following.end()
        taken = sorted(ant.coords for ant in found)

        position = 0
        while start := _PROVISION_START_RE.search(text, position):
            position, has_article = _read_provision(text, start)
            act = _ITS_ACT_RE.match(text, position)
            if act is None:
                # "art. 5º, XXXV, e 93, IX, da Constituição": the act shows that 93 is an article too
                act = _ITS_ACT_RE.match(text, _read_provision(text, start, allow_more_articles=True)[0])
            if act:
                first = start.start()
                while act:
                    position = _end_of_act(text, act.end())
                    if _is_free(taken, (first, position)):
                        _, country = _name_and_country(act["act"], region)
                        found.append(_annotate(text, (first, position), locale, country))
                    following = _NEXT_ARTICLE_RE.match(text, position) if start["plural"] else None
                    act = _ITS_ACT_RE.match(text, following.end()) if following else None
                    first = following.start("article") if following else position
                continue
            is_own = _OWN_PROVISION_RE.match(text, position)
            # "Art. 5º Todos são iguais" on a new line is the article itself, "inciso II do art. 5º" refers to it
            is_heading = re.match("art", start.group(), re.IGNORECASE) and _HEADING_BEFORE_RE.search(
                text, max(0, start.start() - 20), start.start()
            )
            coords = (start.start(), position)
            if has_article and not is_own and not is_heading and _is_free(taken, coords):
                found.append(_annotate(text, coords, locale, COUNTRY_NAMES[normalize_region(region)]))
        taken = sorted(ant.coords for ant in found)
        position = 0
        for match in _ACT_RE.finditer(text):
            coords = (match.start(), _end_of_act(text, match.end()))
            if match.start() < position or not _is_free(taken, coords):
                continue
            position = coords[1]
            name, country = _name_and_country(match.group(), region)
            found.append(_annotate(text, coords, locale, country, name))
        return found


def _end_of_act(text: str, end: int) -> int:
    """Return where an act ends, with its other name in parentheses if that follows."""
    other = _SAME_ACT_RE.match(text, end)
    return other.end() if other else end


def _is_free(taken: list[tuple[int, int]], coords: tuple[int, int]) -> bool:
    """Tell whether none of the spans in ``taken``, which are sorted and don't overlap, overlaps ``coords``."""
    index = bisect.bisect_left(taken, coords[1], key=lambda span: span[0])
    return not index or taken[index - 1][1] <= coords[0]


def _read_provision(text: str, start: re.Match[str], *, allow_more_articles: bool = False) -> tuple[int, bool]:
    """
    Follow a reference to a provision from its first part: "inciso II do art. 5º", "arts. 5º, XXXV, e 93, IX".

    Returns where it ends, and whether it names an article.
    """
    end = start.end()
    has_article = bool(re.match(r"art", start.group(), re.IGNORECASE))
    is_plural = allow_more_articles or bool(start["plural"])
    while following := _PROVISION_NEXT_RE.match(text, end):
        if following["article"]:
            if has_article:
                break
            has_article = True
            is_plural = allow_more_articles or bool(following["plural"])
        elif following["of"]:
            # "art. 5º do Anexo I", but what else follows "do" behind an article is the act
            if not following["detail"] or (has_article and not re.match("anexo", following["detail"], re.IGNORECASE)):
                break
        elif following["detail"] and has_article and _OWN_ARTICLE_AHEAD_RE.match(text, following.end()):
            # "inciso II do art. 5º e alínea a do art. 12": the second one has an article of its own
            break
        elif following["number"]:
            if not is_plural or not following["and"].strip():
                break
        elif following["bare"] and (not has_article or not following["and"].strip()):
            break
        end = following.end()
    if has_article and (more := _AND_FOLLOWING_RE.match(text, end)):
        end = more.end()
    return end, has_article


def _capitalize(kind: str) -> str:
    """ "regimento interno" is written "Regimento Interno" in names."""
    small = {"de", "da", "do", "das", "dos", "à", "e"}
    return " ".join(word if word in small else word[:1].upper() + word[1:] for word in kind.split(" "))


def _name_and_country(act: str, region: str | None) -> tuple[str | None, str]:
    """Return the official name of an act which is known by one, and the country of any act."""
    local = COUNTRY_NAMES[normalize_region(region)]
    if _EU_ACT_RE.fullmatch(act):
        return None, _EUROPEAN_UNION
    for name, title, country in _NAMED_ACT_RES:
        if name.fullmatch(act):
            where = (
                {"EU": _EUROPEAN_UNION, "INT": "", None: local}.get(country)
                if country in {"EU", "INT", None}
                else COUNTRY_NAMES[country]
            )
            if country is None and re.search(r"brasileiro", act, re.IGNORECASE):
                where = COUNTRY_NAMES["BR"]
            elif country is None and re.search(r"portugu[êe]s", act, re.IGNORECASE):
                where = COUNTRY_NAMES["PT"]
            return title or None, where
    short = re.match(r"RI/TCU|\p{Lu}+", act)
    if short and short.group() in _SHORT_NAMES:
        title, country = _SHORT_NAMES[short.group()]
        return title, COUNTRY_NAMES[country] if country else local
    if re.match(r"(?:conven[çc][ãa]o|tratado|protocolo|pacto)\s", act, re.IGNORECASE):
        return None, ""
    if re.fullmatch(r"Constituição|Carta\s+(?:Magna|Pol[íi]tica)|Lei\s+Maior", act):
        return ("Constituição Federal" if local == COUNTRY_NAMES["BR"] else None), local
    if FORMAL_CITATION_RE.fullmatch(act):
        return None, _country_of_numbered_act(act, region)
    return None, local


def _annotate(
    text: str, coords: tuple[int, int], locale: str, country: str, name: str | None = None
) -> RegulationAnnotation:
    surface = text[slice(*coords)]
    return RegulationAnnotation(
        name=name or re.sub(r"\s+", " ", surface), coords=coords, text=surface, locale=locale, country=country
    )


parser = RegulationsParser()


def get_regulation_annotations(
    text: str, language: str = "pt", *, region: str | None = None
) -> Generator[RegulationAnnotation]:
    """
    Yield the references to legislation in ``text`` in reading order.

    Parameters:
        text: text to scan
        language: put on the annotations as their locale
        region: "PT", "AO", ... decides whose act it is where the reference leaves it open. None is Brazil.
    """
    yield from parser.parse(text, language, region=region)


def get_regulation_annotation_list(
    text: str, language: str = "pt", *, region: str | None = None
) -> list[RegulationAnnotation]:
    """Return the results of :func:`get_regulation_annotations` as a list."""
    return list(get_regulation_annotations(text, language, region=region))


def get_regulations(text: str, language: str = "pt", *, region: str | None = None) -> Generator[dict]:
    """Yield the results of :func:`get_regulation_annotations` as dictionaries."""
    for reg in get_regulation_annotations(text, language, region=region):
        yield reg.to_dictionary()


def get_regulation_list(text: str, language: str | None = None, *, region: str | None = None) -> list[dict]:
    """Return the results of :func:`get_regulations` as a list."""
    return list(get_regulations(text, language or "pt", region=region))


__all__ = [
    "ARTICLE_REFERENCE_RE",
    "FORMAL_CITATION_RE",
    "PARAGRAPH_LEADING_REFERENCE_RE",
    "RegulationsParser",
    "get_regulation_annotation_list",
    "get_regulation_annotations",
    "get_regulation_list",
    "get_regulations",
    "parser",
]
