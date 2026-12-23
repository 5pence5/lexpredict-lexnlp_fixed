"""The words of Spanish conditions and constraints."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.clauses.clause_extraction import ClauseGrammar, ConditionCue, LimitCue, make_value_pattern

VERB = (
    r"(?:no |se |le |les |lo |la |los )*(?:es|son|será|serán|está|están|estará|estarán|ha|han|haya|hayan|hubiera|hubiere|habrá|habrán|puede|pueden|podrá|podrán|debe|deben"
    r"|deberá|deberán|tiene|tienen|tendrá|tendrán|corresponde|quedará|quedarán|queda|quedan|procede|procederá|entenderá|entenderán|considera"
    r"|considerará|considerarán|aplica|aplicará|aplicarán|obliga|obligan|obliga a|compromete|comprometen|hace|hará|harán|fuera|fuere|fueran|sea|sean|resulte|resulta"
    r"|\w{3,}(?:ará|erá|irá|arán|erán|irán|aría|ería|iría))"
)

CONDITION_CUES = (
    ConditionCue("condition", r"con sujeción (?:a|al)", noun=True),
    ConditionCue("temporal", r"tan pronto(?: como)?"),
    ConditionCue(
        "temporal",
        r"hasta(?= (?:la|el|su|ese|dicho|dicha|esa) (?!\d|máximo|límite|día|importe|plazo|total|monto|\w+ (?:de )?\d))",
        noun=True,
    ),
    ConditionCue("override", r"sin perjuicio de que"),
    ConditionCue("override", r"aun(?: en caso)? cuando"),
    ConditionCue("override", r"aún cuando"),
    ConditionCue("override", r"aunque"),
    ConditionCue("override", r"incluso (?:si|cuando)"),
    ConditionCue("override", r"aún? para el caso (?:de )?que"),
    ConditionCue("override", r"ello no obstante"),
    ConditionCue("override", r"independientemente de que"),
    ConditionCue("override", r"con independencia de que"),
    ConditionCue("override", r"a pesar de que"),
    ConditionCue("override", r"sin perjuicio(?: de| del)", noun=True),
    ConditionCue("override", r"no obstante(?= (?:lo|el|la|los|las|cualquier))", noun=True),
    ConditionCue("override", r"no obstante lo", noun=True),
    ConditionCue("override", r"con independencia (?:de|del)", noun=True),
    ConditionCue("override", r"independientemente (?:de|del)", noun=True),
    ConditionCue("override", r"a pesar (?:de|del)", noun=True),
    ConditionCue("override", r"sin limitar", noun=True),
    ConditionCue("override", r"pese a", noun=True),
    ConditionCue("override", r"con excepción de lo anterior", noun=True),
    ConditionCue("exception", r"salvo que"),
    ConditionCue("exception", r"salvo (?:en )?(?:el|los) (?:supuesto|caso)s? (?:de|en) que"),
    ConditionCue("exception", r"salvo cuando"),
    ConditionCue("exception", r"salvo si"),
    ConditionCue("exception", r"excepto que"),
    ConditionCue("exception", r"excepto cuando"),
    ConditionCue("exception", r"excepto si"),
    ConditionCue("exception", r"a menos que"),
    ConditionCue("exception", r"a no ser que"),
    ConditionCue("exception", r"si no es que"),
    ConditionCue("exception", r"salvo en (?:el|los) (?:caso|supuesto)s? (?:de|del|previstos?)", noun=True),
    ConditionCue("exception", r"salvo(?! (?:que|cuando|si)\b)", noun=True),
    ConditionCue("exception", r"excepto en (?:el|los) (?:caso|supuesto)s? (?:de|del)", noun=True),
    ConditionCue("exception", r"excepto", noun=True),
    ConditionCue("exception", r"con (?:la )?(?:excepción|salvedad) (?:de|del)", noun=True),
    ConditionCue("exception", r"a excepción (?:de|del)", noun=True),
    ConditionCue("exception", r"excluid[oa]s?(?= (?:el|la|los|las)\b)", noun=True),
    ConditionCue("exception", r"excluyendo", noun=True),
    ConditionCue("exception", r"distint[oa]s? (?:de|del|a|al)", noun=True),
    ConditionCue("exception", r"más \w+ que(?= (?:las|los|el|la)\b)", noun=True),
    ConditionCue("condition", r"siempre y cuando"),
    ConditionCue("condition", r"siempre que"),
    ConditionCue("condition", r"en (?:el )?caso (?:de )?que"),
    ConditionCue("condition", r"en (?:los|el) (?:caso|supuesto)s? (?:de|en) (?:los |las |el |la )?(?:que|cuales|cual)"),
    ConditionCue("condition", r"en los casos que"),
    ConditionCue("condition", r"en el supuesto (?:de )?que"),
    ConditionCue("condition", r"para el caso (?:de )?que"),
    ConditionCue("condition", r"en la inteligencia (?:de )?que"),
    ConditionCue("condition", r"en el evento (?:de )?que"),
    ConditionCue("condition", r"a condición de que"),
    ConditionCue("condition", r"con la condición de que"),
    ConditionCue("condition", r"bajo la condición de que"),
    ConditionCue("condition", r"en la medida en que"),
    ConditionCue("condition", r"en tanto(?: en cuanto| y cuando)?"),
    ConditionCue("condition", r"en cuanto(?! (?:a|al)\b)"),
    ConditionCue("condition", r"de no(?= \w+(?:ar|er|ir)(?:se|lo|la)?\b)"),
    ConditionCue("condition", r"(?<=^|[.;:\n]\s{0,3})de(?= \w+(?:ar|er|ir)(?:se|lo|la)?\b)"),
    ConditionCue("condition", r"si(?! (?:bien|mismo)\b)"),
    ConditionCue("condition", r"cuando(?:quiera)?"),
    ConditionCue("condition", r"cada vez que"),
    ConditionCue("condition", r"con tal (?:de )?que"),
    ConditionCue("condition", r"en (?:el )?caso (?:de|del)", noun=True),
    ConditionCue("condition", r"en los casos (?:de|del)", noun=True),
    ConditionCue("condition", r"en (?:el )?supuestos? (?:de|del)", noun=True),
    ConditionCue("condition", r"en los supuestos (?:de|del|previstos)", noun=True),
    ConditionCue("condition", r"para el caso (?:de|del)", noun=True),
    ConditionCue("condition", r"en el evento (?:de|del)", noun=True),
    ConditionCue("condition", r"sujet[oa]s? (?:a|al)", noun=True),
    ConditionCue("condition", r"condicionad[oa]s? (?:a|al)", noun=True),
    ConditionCue("condition", r"supeditad[oa]s? (?:a|al)", noun=True),
    ConditionCue("condition", r"dependiendo (?:de|del)", noun=True),
    ConditionCue("condition", r"previ[oa]s?(?= (?!al?\b)(?:\p{L}+))", noun=True),
    ConditionCue("condition", r"mediando", noun=True),
    ConditionCue("condition", r"a reserva (?:de|del)", noun=True),
    ConditionCue("temporal", r"hasta que"),
    ConditionCue("temporal", r"hasta tanto"),
    ConditionCue("temporal", r"mientras(?: que)?"),
    ConditionCue("temporal", r"tan pronto como"),
    ConditionCue("temporal", r"una vez(?: que)?(?! (?:al|por|cada)\b)"),
    ConditionCue("temporal", r"en tanto no"),
    ConditionCue("temporal", r"durante(?= (?:el|la|toda|todo|su|dicho|dicha|este|esta)\b)", noun=True),
    ConditionCue("temporal", r"a partir de que", noun=True),
)

LIMIT_CUES = (
    LimitCue("==", r"equivalente al?", ("money", "percent", "number", "duration")),
    LimitCue(">=", r"igual o (?:superior|mayor) al?", ("money", "percent", "number", "duration", "other", "phrase")),
    LimitCue("<=", r"igual o (?:inferior|menor) al?", ("money", "percent", "number", "duration", "other", "phrase")),
    LimitCue(
        "<=",
        r"no (?:\w+ ){0,3}?(?:superior(?:es)?|mayor(?:es)?) (?:a|al|de|del|que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue("<=", r"no (?:\w+ ){0,3}?más (?:de|del|que)", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=",
        r"ni (?:mayor|superior|más) (?:a|al|de|del|que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        "<=",
        r"no (?:\w+ ){0,2}?(?:exceda|excederá|exceder|excedan|excederán|supere|superará|superar|superen|rebase|rebasará|rebasar)n?(?: de| del| el| los| las| la)?",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        "<=",
        r"sin (?:rebasar|exceder|superar)(?: de| del| el| los| las| la)?",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue("<=", r"como máximo", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"máximo(?: de)?", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"máxima de", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"un máximo de", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=",
        r"hasta(?: en| por)?(?: un| una| el| la)?(?: máximo| límite| total| importe| plazo)?(?: máximo)?(?: de| del)?(?= [\d(]| \w+ (?:\(|días|meses|años))",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue("<=", r"a lo sumo", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"hasta(?! que)", ("duration", "date", "other", "number", "percent", "money")),
    LimitCue("<=", r"a más tardar(?: el| en| dentro de| dentro de los)?", ("duration", "date", "other")),
    LimitCue(
        "<=",
        r"(?:en|dentro de)(?: el| un)?(?: plazo| término| período)(?: máximo| no mayor| improrrogable)?(?: de| del| a)",
        ("duration", "date", "other"),
    ),
    LimitCue(
        "<=", r"(?:en|dentro) del?(?: plazo| término)(?: máximo)? de(?: los| las)?", ("duration", "date", "other")
    ),
    LimitCue("<=", r"en (?:el|un) (?:plazo|término)(?: máximo)? de(?: los| las)?", ("duration", "date", "other")),
    LimitCue("<=", r"dentro (?:de|del)(?: los| las| la| el)?(?: primer[oa]?s?)?", ("duration", "date", "other")),
    LimitCue("<=", r"dentro del(?= (?:plazo|límite|término|importe))", ("phrase",)),
    LimitCue(
        "<=",
        r"en (?:los|las)(?= (?:\w+ )?(?:\(?\d|dos|tres|cuatro|cinco|seis|siete|ocho|diez|quince|treinta))",
        ("duration", "date", "other"),
    ),
    LimitCue(
        "<=",
        r"durante (?:los|las)(?= (?:\w+ )?(?:\(?\d|(?:dos|tres|diez|quince|treinta)\b(?! primeros)))",
        ("duration", "date", "other"),
    ),
    LimitCue("<=", r"a (?:los|las)(?= (?:\(?\d|dos|tres|cinco|diez|quince|treinta))", ("duration", "date", "other")),
    LimitCue("<=", r"por un plazo (?:máximo )?de", ("duration", "date", "other")),
    LimitCue(
        "<=", r"(?<!(?:transcurso|cumplimiento|vencimiento) del )plazo (?:máximo )?de", ("duration", "date", "other")
    ),
    LimitCue(
        ">=",
        r"no (?:\w+ ){0,3}?(?:inferior(?:es)?|menor(?:es)?) (?:a|al|de|del|que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(">=", r"no (?:\w+ ){0,3}?menos (?:de|del|que)", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        ">=",
        r"ni (?:menor|inferior|menos) (?:a|al|de|del|que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(">=", r"al menos", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"(?:por|cuando) (?:lo )?menos", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"como mínimo", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"mínim[oa] de", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"un mínimo de", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        ">=",
        r"igual(?:es)? o (?:superior(?:es)?|mayor(?:es)?) (?:a|al|de|que)",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        ">=",
        r"(?:superior|mayor)(?:es)? o igual(?:es)? (?:a|al|que)",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        "<=",
        r"igual(?:es)? o (?:inferior(?:es)?|menor(?:es)?) (?:a|al|de|que)",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        "<=",
        r"(?:inferior|menor)(?:es)? o igual(?:es)? (?:a|al|que)",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        ">",
        r"(?:superior(?:es)? (?:a|al)|mayor(?:es)? (?:a|al|de|del|que))",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        ">",
        r"más (?:de|del)(?= (?:\(?\d|un|una|dos|tres|cuatro|cinco|seis|diez|la mitad))",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        ">",
        r"(?:exceda|excede|excediendo|excedan|excedieran?|supere|supera|superen|superan|rebase|rebasen)(?: de| del| el| los| las| la)?",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(">", r"por encima (?:de|del)", ("duration", "money", "percent", "number", "other", "phrase")),
    LimitCue(
        ">",
        r"que (?:exceda|supere)n?(?: de| del| el| los| las| la)?",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue(
        "<",
        r"(?:inferior(?:es)?|menor(?:es)?) (?:a|al|de|del|que)",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        "<",
        r"menos (?:de|del)(?= (?:\(?\d|un|una|dos|tres|cuatro|cinco|seis|diez))",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue("<", r"por debajo (?:de|del)", ("duration", "money", "percent", "number", "other", "phrase")),
    LimitCue("<", r"antes (?:de|del)(?! (?:que|impuestos))", ("event", "date", "duration", "other")),
    LimitCue("<", r"(?<!ya sea )con anterioridad (?:a|al)", ("event", "date", "duration", "other")),
    LimitCue("<", r"previamente (?:a|al)", ("event", "date", "duration", "other")),
    LimitCue("<", r"(?<!del día )anterior(?:es)? (?:a|al)", ("event", "date", "duration", "other")),
    LimitCue("<", r"previ[oa]s? al?", ("event", "date", "duration", "other")),
    LimitCue(">", r"después (?:de|del)(?! que)", ("event", "date", "duration", "other")),
    LimitCue(">", r"(?<!anterioridad o )con posterioridad (?:a|al)", ("event", "date", "duration", "other")),
    LimitCue(">", r"posterior(?:es)? (?:a|al)", ("event", "date", "duration", "other")),
    LimitCue(">", r"tras(?= (?:el|la|los|las|su)\b)", ("event", "date", "duration", "other")),
    LimitCue(">", r"transcurrid[oa]s?", ("duration",)),
    LimitCue(
        ">=",
        r"o (?:más|superior(?:es)?|mayor(?:es)?)",
        ("duration", "money", "percent", "number", "other"),
        before=True,
    ),
    LimitCue(">=", r"como mínimo", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(">=", r"mínimo", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(">=", r"al menos", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(
        "<=",
        r"o (?:menos|inferior(?:es)?|menor(?:es)?)",
        ("duration", "money", "percent", "number", "other"),
        before=True,
    ),
    LimitCue("<=", r"como máximo", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue("<=", r"máximo", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue("<=", r"a lo sumo", ("duration", "money", "percent", "number", "other"), before=True),
)

GRAMMAR = ClauseGrammar(
    language="es",
    condition_cues=CONDITION_CUES,
    limit_cues=LIMIT_CUES,
    verb=VERB,
    main_clause=(
        r"(?:(?:el|la|los|las|este|esta|estos|estas|dicho|dicha|cada) (?:[\w\-]+ ){1,4})?(?:no |se |le |les )*"
        r"(?:podrá|podrán|deberá|deberán|será|serán|tendrá|tendrán|quedará|quedarán|procederá|se obliga|se obligan|\w{3,}(?:ará|erá|irá|arán|erán|irán))"
    ),
    comma_stop=(
        r"lo que|lo cual|en cuyo caso|\w+(?:ando|iendo)(?:se|le|lo)?|sin perjuicio|según|mediante|conforme|y (?:de|se|el|la)|pero|así como|o bien"
        r"|ni (?:se|resuelto)|satisfaciendo|de conformidad|hará|respectivamente"
    ),
    subject=r"el|la|los|las|toda|todo|todas|todos|cada|este|esta|dicho|dicha",
    range_start=r"\b(?:desde|entre|del?)\s(?:el\s)?\d[^,;]{0,40}",
    value=make_value_pattern(
        number_words=(
            r"un|una|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|dieciséis|dieciocho|veinte|veinti\w+"
            r"|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien|ciento|\w*cientos|\w*cientas|quinientos|mil"
        ),
        units=r"segundos?|minutos?|horas?|días?|semanas?|quincenas?|mes(?:es)?|trimestres?|semestres?|años?|anualidad(?:es)?",
        months=r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre",
        currencies=r"€|euros?|EUR|\$|US\$|USD|U\$S|MXN|COP|S/\.?|pesos(?: mexicanos| colombianos| argentinos)?|dólares(?: americanos| estadounidenses)?|soles|UTM|UF|UIT|SMLMV",
        percent=r"%|por ciento|por 100|por mil",
        scales=r"mil|millón|millones|M\.N",
        unit_adjectives=r"hábiles|naturales|corridos|laborables|calendario|primer[oa]?s?|consecutivos|seguidos|contractuales|judiciales|bancarios|administrativos",
        date_joiner=r"de|del",
        measures=r"km|metros?|m²|m2|kg|toneladas?|GWh|kWh|MW|bar|litros?",
    ),
    lead=r"un|una|el|la|los|las|de|del|a|al|total|en|importe|cantidad|plazo|máximo|mínimo|periodo|período|término|próximos|siguientes|primeros|suma|valor|día|por|equivalente|otros|último|últimos",
    event_stop=r"y|o|u|e|así como|para|por|salvo|mediante|sin|que|" + VERB,
    abbreviation=r"(?:\b(?:\p{L}|art|arts|Art|Arts|núm|núms|Núm|no|No|nº|Nº|Sr|Sra|Sres|Dr|Dra|D|Dña|Ud|Uds|Vd|Vds|pág|págs|p|ss|etc|inc|Inc|ap|cap|lit|Lic|Ing|Cía|Ltda|S\.A|S\.L|C\.V|EE\.UU|ej|aprox|máx|mín|párr|fr|frac|disp|cfr|Avda|Av)|p\. ?ej)\.$",
)
