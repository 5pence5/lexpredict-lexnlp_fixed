"""The words of Portuguese conditions and constraints."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.clauses.clause_extraction import ClauseGrammar, ConditionCue, LimitCue, make_value_pattern

VERB = (
    r"(?:não |se |lhe |lhes )*(?:é|são|será|serão|está|estão|estará|estarão|há|haja|houver|foi|foram|for|forem|seja|sejam|pode|podem|poderá|poderão|deve|devem|deverá|deverão"
    r"|tem|têm|terá|terão|cabe|caberá|fica|ficam|ficará|ficarão|considera|consideram|aplica|aplicam|aplica-se|aplicam-se|considera-se|consideram-se|obriga|obrigam|obriga-se"
    r"|compromete|procede|incide|incidirá|incidirão|entende-se|torna-se|\w{3,}(?:ará|erá|irá|arão|erão|irão|ar-se-á|er-se-á)(?:-se)?|\w{3,}-se)"
)

CONDITION_CUES = (
    ConditionCue(
        "condition", r"observad[oa]s?(?= (?:o|a|os|as) (?:disposto|prazo|condiç|limite|requisito|regra))", noun=True
    ),
    ConditionCue("override", r"ainda que"),
    ConditionCue("override", r"mesmo que"),
    ConditionCue("override", r"mesmo (?:se|quando)"),
    ConditionCue("override", r"embora"),
    ConditionCue("override", r"conquanto"),
    ConditionCue("override", r"independentemente de que"),
    ConditionCue("override", r"não dependendo de"),
    ConditionCue("override", r"sem prejuízo (?:de|do|da|dos|das|disso)", noun=True),
    ConditionCue("override", r"não obstante", noun=True),
    ConditionCue("override", r"independentemente (?:de|do|da|dos|das)", noun=True),
    ConditionCue("override", r"independente (?:de|do|da)", noun=True),
    ConditionCue("override", r"apesar (?:de|do|da|dos|das)", noun=True),
    ConditionCue("override", r"a despeito (?:de|do|da)", noun=True),
    ConditionCue("override", r"sem limitação (?:de|do|da)", noun=True),
    ConditionCue("exception", r"salvo se"),
    ConditionCue("exception", r"salvo quando"),
    ConditionCue("exception", r"exceto se"),
    ConditionCue("exception", r"exceto quando"),
    ConditionCue("exception", r"exceto que"),
    ConditionCue("exception", r"a menos que"),
    ConditionCue("exception", r"a não ser que"),
    ConditionCue("exception", r"salvo nos casos em que"),
    ConditionCue("exception", r"exceto nos casos em que"),
    ConditionCue(
        "exception", r"(?:salvo|exceto) n[oa]s? (?:casos?|hipóteses?) (?:de|do|da|dos|das|previst[oa]s?)", noun=True
    ),
    ConditionCue("exception", r"salvo(?! (?:se|quando)\b)", noun=True),
    ConditionCue("exception", r"exceto", noun=True),
    ConditionCue("exception", r"excepto", noun=True),
    ConditionCue("exception", r"excetuad[oa]s?", noun=True),
    ConditionCue("exception", r"excetuando(?:-se)?", noun=True),
    ConditionCue("exception", r"com (?:a )?exce[pç]?ção (?:de|do|da|dos|das)", noun=True),
    ConditionCue("exception", r"à exceção (?:de|do|da|dos|das)", noun=True),
    ConditionCue("exception", r"ressalvad[oa]s?", noun=True),
    ConditionCue("exception", r"excluindo(?:-se)?", noun=True),
    ConditionCue("exception", r"excluíd[oa]s?(?= (?:o|a|os|as)\b)", noun=True),
    ConditionCue("exception", r"divers[oa]s? (?:de|do|da|dos|das)", noun=True),
    ConditionCue("condition", r"desde que"),
    ConditionCue("condition", r"sempre que"),
    ConditionCue("condition", r"n[oa]s? (?:casos?|hipóteses?) em que"),
    ConditionCue("condition", r"n[oa]s? (?:casos?|hipóteses?) de que"),
    ConditionCue("condition", r"contanto que"),
    ConditionCue("condition", r"sob a condição de que"),
    ConditionCue("condition", r"na medida em que"),
    ConditionCue("condition", r"à medida que"),
    ConditionCue(
        "condition",
        r"(?<!\p{L}-)(?<!\b(?:que|não|qual|quais|já|tal|como|onde|quando|também|ato|para|nunca|ainda|aqui|portanto,|quem|centro|avaliação|todos)\s+)se"
        r"(?= (?!(?:refere|trata|aplica|encontra|obriga|compromete|destina|der|inici|consum|consider|verifi|fix|revel)\w*\b))",
    ),
    ConditionCue(
        "condition",
        r"caso(?! (?:em que|Base|concreto|de|do|da)\b)(?<!\b(?:no|em|do|o|cada|neste|nesse|ao|um|tal)\s+caso)",
    ),
    ConditionCue("condition", r"quando(?! d[oae]s?\b)"),
    ConditionCue("condition", r"uma vez que"),
    ConditionCue("condition", r"cada vez que"),
    ConditionCue("condition", r"quando d[oae]s?", noun=True),
    ConditionCue("condition", r"em caso (?:de|do|da)", noun=True),
    ConditionCue("condition", r"n[oa]s? casos? (?:de|do|da|dos|das)", noun=True),
    ConditionCue("condition", r"n[oa]s? hipóteses? (?:de|do|da|dos|das|previstas?)", noun=True),
    ConditionCue("condition", r"condicionad[oa]s? (?:a|ao|à|aos|às)", noun=True),
    ConditionCue("condition", r"sujeit[oa]s? (?:a|ao|à|aos|às)(?= )", noun=True),
    ConditionCue("condition", r"subordinad[oa]s? (?:a|ao|à)", noun=True),
    ConditionCue("condition", r"depend(?:e|em|erá|erão|endo|ente) (?:de|do|da|dos|das)", noun=True),
    ConditionCue(
        "condition",
        r"mediante(?= (?:prévi[oa]|autorização|aprovação|aviso|notificação|solicitação|comunicação|requerimento|pedido|anuência|consentimento|acordo|apresentação|comprovação|justificativa|ordem|a apresentação|a prévia))",
        noun=True,
    ),
    ConditionCue("condition", r"em havendo", noun=True),
    ConditionCue("condition", r"ocorrendo", noun=True),
    ConditionCue("temporal", r"até que"),
    ConditionCue("temporal", r"enquanto"),
    ConditionCue("temporal", r"assim que"),
    ConditionCue("temporal", r"logo que"),
    ConditionCue("temporal", r"tão logo"),
    ConditionCue(
        "temporal",
        r"até(?= (?:o|a|à|ao)s? (?:integral|efeti|efecti|respe|entrega|total|complet|final|conclus|pagamento|celebração|assinatura|cumprimento|término|publicação|entrada|decisão))",
    ),
    ConditionCue("temporal", r"durante(?= (?:o|a|os|as|todo|toda|esse|este|esta|sua|seu)\b)(?! o qual)", noun=True),
    ConditionCue("temporal", r"na vigência (?:de|do|da)", noun=True),
    ConditionCue("temporal", r"na pendência (?:de|do|da)", noun=True),
)

LIMIT_CUES = (
    LimitCue(
        "<=",
        r"não (?:\w+ ){0,3}?(?:superior(?:es)?|maior(?:es)?) (?:a|ao|à|que|do que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue("<=", r"não (?:\w+ ){0,3}?mais (?:de|do que|que)", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=",
        r"não (?:\w+ ){0,2}?(?:exceda|excederá|exceder|excedam|excederão|excedendo|excedente|ultrapasse|ultrapassará|ultrapassar|ultrapassem|ultrapassando|supere)(?: a| o| de| os| as)?",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue("<=", r"n?[oa]? ?máxim[oa] (?:de|em)?", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"no máximo", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"até o (?:limite|máximo)(?: máximo)? de", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"(?:limitad[oa]s?) (?:a|ao|à)", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=",
        r"(?:em|por|de|no prazo de|no prazo máximo de) até(?: o| a| \d)?(?= )",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        "<=",
        r"até(?: o dia| ao dia| o| a| ao| à| às| os| as)?",
        ("duration", "date", "other", "number", "percent", "money"),
    ),
    LimitCue(
        "<=",
        r"(?:n?o |em |dentro do )?prazo (?:máximo |improrrogável |limite )?(?:de|não superior a)",
        ("duration", "date", "other"),
    ),
    LimitCue("<=", r"dentro (?:de|do prazo de|do|da|dos|das)", ("duration", "date", "other")),
    LimitCue("<=", r"dentro do(?= (?:prazo|limite))", ("phrase",)),
    LimitCue(
        "<=",
        r"n[oa]s(?= (?:primeir[oa]s )?(?:\(?\d|dois|duas|três|cinco|dez|quinze|trinta))",
        ("duration", "date", "other"),
    ),
    LimitCue("<=", r"o mais tardar(?: até)?", ("duration", "date", "other")),
    LimitCue("<=", r"em(?= (?:\d+|cinco|dez|quinze|trinta) (?:\(\w+\) )?dias)", ("duration", "date", "other")),
    LimitCue(
        ">=",
        r"não (?:\w+ ){0,3}?(?:inferior(?:es)?|menor(?:es)?) (?:a|ao|à|que|do que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(">=", r"não (?:\w+ ){0,3}?menos (?:de|do que|que)", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"pelo menos", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"ao menos", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"no mínimo(?: de)?", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"mínim[oa]s? de", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"igual ou (?:superior|maior) (?:a|ao|à|que)", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        ">=",
        r"(?:superior|maior)(?:es)? ou igua(?:l|is) (?:a|ao|à)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue("<=", r"igual ou (?:inferior|menor) (?:a|ao|à|que)", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=",
        r"(?:inferior|menor)(?:es)? ou igua(?:l|is) (?:a|ao|à)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        ">",
        r"(?:superior(?:es)?|maior(?:es)?) (?:a|ao|à|aos|às|que|do que|de)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        ">",
        r"mais (?:de|do que|que)(?= (?:\(?\d|um|uma|dois|duas|três|quatro|cinco|dez))",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        ">",
        r"(?:exceda|excede|excedam|excederem|exceder|ultrapasse|ultrapassar|ultrapassem|supere)(?: a| o| de| os| as)?",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(">", r"acima (?:de|do|da)", ("duration", "money", "percent", "number", "other", "phrase")),
    LimitCue(
        "<",
        r"(?:inferior(?:es)?|menor(?:es)?) (?:a|ao|à|aos|às|que|do que|de)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        "<",
        r"menos (?:de|do que|que)(?= (?:\(?\d|um|uma|dois|duas|três|quatro|cinco|dez))",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue("<", r"abaixo (?:de|do|da)", ("duration", "money", "percent", "number", "other", "phrase")),
    LimitCue("<", r"antes (?:de|do|da|dos|das)(?! que)", ("event", "date", "duration", "other")),
    LimitCue("<", r"anteriormente (?:a|ao|à)", ("event", "date", "duration", "other")),
    LimitCue("<", r"anterior(?:es)? (?:a|ao|à|aos|às)", ("event", "date", "duration", "other")),
    LimitCue("<", r"previamente (?:a|ao|à)", ("event", "date", "duration", "other")),
    LimitCue("<", r"com antecedência de", ("event", "date", "duration", "other")),
    LimitCue(
        ">",
        r"(?<!mesmo )após(?! (?:o que|isso|decorrid[oa]s?)\b)(?: o| a| os| as)?",
        ("event", "date", "duration", "other"),
    ),
    LimitCue(">", r"depois (?:de|do|da|dos|das)", ("event", "date", "duration", "other")),
    LimitCue(">", r"posterior(?:es|mente)? (?:a|ao|à|aos|às)", ("event", "date", "duration", "other")),
    LimitCue(">", r"decorrid[oa]s?(?: o prazo de)?", ("event", "date", "duration", "other")),
    LimitCue(
        ">=",
        r"ou (?:mais|superior(?:es)?|maior(?:es)?)",
        ("duration", "money", "percent", "number", "other"),
        before=True,
    ),
    LimitCue(">=", r"no mínimo", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(
        "<=",
        r"ou (?:menos|inferior(?:es)?|menor(?:es)?)",
        ("duration", "money", "percent", "number", "other"),
        before=True,
    ),
    LimitCue("<=", r"no máximo", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(">", r"após(?: a| o)?", ("duration",), before=True),
)

GRAMMAR = ClauseGrammar(
    language="pt",
    condition_cues=CONDITION_CUES,
    limit_cues=LIMIT_CUES,
    verb=VERB,
    main_clause=(
        r"(?:(?:o|a|os|as|este|esta|cada) (?:[\w\-]+ ){1,4})?(?:não |se )*"
        r"(?:poderá|poderão|deverá|deverão|será|serão|terá|terão|ficará|ficarão|obriga-se|\w{3,}(?:ará|erá|irá|arão|erão|irão|ar-se-á))"
    ),
    comma_stop=(
        r"o que|caso em que|situação em que|\w+(?:ando|endo|indo)(?:-se|-lhe|-lhes)?|não \w+(?:ando|endo|indo)|sem prejuízo|nos termos|mediante|conforme|inclusive"
        r"|nomeadamente|designadamente|bem como|nem|mas|e (?:o|a|se)"
    ),
    subject=r"o|a|os|as|toda|todo|todas|todos|cada|este|esta|tal",
    range_start=r"\b(?:desde|entre|d[eo])\s\d[^,;]{0,40}",
    value=make_value_pattern(
        number_words=(
            r"um|uma|dois|duas|três|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|catorze|quatorze|quinze|dezesseis|dezasseis|dezoito|vinte"
            r"|trinta|quarenta|cinquenta|cinqüenta|sessenta|setenta|oitenta|noventa|cem|cento|duzentos|trezentos|\w*centos|quinhentos|mil"
        ),
        units=r"segundos?|minutos?|horas?|dias?|semanas?|quinzenas?|m[eê]s(?:es)?|bimestres?|trimestres?|semestres?|anos?|exercícios?",
        months=r"janeiro|fevereiro|março|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro",
        currencies=r"R\$|€|euros?|EUR|US\$|\$|USD|reais|real",
        percent=r"%|por cento|por mil",
        scales=r"mil|milhão|milhões|bilhões|mil milhões",
        unit_adjectives=r"úteis|útil|corridos|consecutivos|seguidos|naturais|primeir[oa]s|seguintes|contratuais|completos",
        date_joiner=r"de",
        measures=r"km|metros?|m²|m2|kg|toneladas?|MW|kWh|GWh|bar|litros?",
    ),
    lead=r"decorrid[oa]s?|um|uma|o|a|os|as|de|do|da|dos|das|ao|à|às|total|em|no|na|valor|importância|prazo|máximo|mínimo|período|limite|montante|quantia|próximos|primeiros|equivalente|outros|dia|últimos|idade|se|por|até",
    event_stop=r"e|ou|bem como|para|por|salvo|mediante|sem|que|observad[oa]s?|" + VERB,
    abbreviation=r"(?:\b(?:\p{L}|art|arts|Art|Arts|inc|Inc|al|als|n|no|nº|Sr|Sra|Srs|Dr|Dra|Exmo|pág|págs|p|ss|etc|cf|Ltda|Lda|S\.A|Av|R|ed|fl|fls|proc|Proc|par|Min|Rel|ex|máx|mín|aprox|Cia|Eng)|p\. ?ex)\.$",
)
