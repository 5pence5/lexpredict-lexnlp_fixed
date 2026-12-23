"""The words of German conditions and constraints."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.clauses.clause_extraction import ClauseGrammar, ConditionCue, LimitCue, make_value_pattern

VERB = (
    r"so|dann|ist|sind|war|waren|hat|haben|hatte|wird|werden|wurde|wurden|kann|können|darf|dürfen|soll|sollen|muss|müssen|gilt|gelten"
    r"|bleibt|bleiben|besteht|bestehen|entfällt|entfallen|erfolgt|erfolgen|erhält|erhalten|haftet|haften|endet|beträgt|bedarf|bedürfen"
    r"|verlängert|verkürzt|erhöht|vermindert|verringert|trägt|tragen|findet|finden|tritt|treten|geht|gehen|hängt|steht|stehen|verpflichtet"
    r"|gewährt|zahlt|stellt|stellen|teilt|teilen|übernimmt|übernehmen|berechnet|informiert|kommt|kommen|beginnt|beginnen|verliert|entscheidet"
    r"|bestimmt|bestimmen|richtet|richten|obliegt|gehört|liegt|liegen|lässt|sieht|führt|führen|ergibt|wirkt|genügt|reicht|sorgt|legt|setzt"
    r"|behält|benennt|ersetzt|unterrichtet|wählt|leistet|leisten|erlischt|erlöschen|ruht|verfällt|verfallen|scheidet|scheiden|handelt|vereinbaren|vereinbart|verjähren|fällt|fallen|bedingt|dient|zieht|hafte|unterliegt|unterliegen|ruhen"
)

CONDITION_CUES = (
    ConditionCue("condition", r"mangels", noun=True),
    ConditionCue("override", r"trotz", noun=True),
    ConditionCue(
        "condition",
        r"bei(?= (?:kürzere[rmn]?|längere[rmn]?|Reisen|(?:einem|einer|einer\s+\w+) (?:Rücktritt|Kündigung|Verstoß|Verletzung|Überschreitung)))",
        noun=True,
    ),
    ConditionCue("exception", r"es sei denn,? dass"),
    ConditionCue("exception", r"es sei denn"),
    ConditionCue("exception", r"außer wenn"),
    ConditionCue("exception", r"außer dann,? wenn"),
    ConditionCue("exception", r"ausser wenn"),
    ConditionCue("exception", r"sofern nicht"),
    ConditionCue("exception", r"soweit nicht"),
    ConditionCue("exception", r"wenn nicht"),
    ConditionCue("exception", r"falls nicht"),
    ConditionCue("exception", r"außer"),
    ConditionCue("exception", r"ausser"),
    ConditionCue("exception", r"mit Ausnahme (?:von|der|des|dessen|derjenigen|derer)", noun=True),
    ConditionCue("exception", r"ausgenommen(?= (?!sind|ist|bleiben|werden|wird))", noun=True),
    ConditionCue("exception", r"abgesehen von", noun=True),
    ConditionCue("exception", r"ausgenommen (?:sind|ist)", noun=True),
    ConditionCue("override", r"unbeschadet(?: von)?", noun=True),
    ConditionCue("override", r"ungeachtet", noun=True),
    ConditionCue("override", r"unabhängig (?:von|davon,? ob)", noun=True),
    ConditionCue("override", r"(?:abweichend|in Abweichung) (?:von|vom|zu)", noun=True),
    ConditionCue("override", r"vorbehaltlos", noun=True),
    ConditionCue("override", r"auch wenn"),
    ConditionCue("override", r"selbst wenn"),
    ConditionCue("override", r"auch dann,? wenn"),
    ConditionCue("override", r"wenngleich"),
    ConditionCue("override", r"obwohl"),
    ConditionCue("condition", r"vorbehaltlich", noun=True),
    ConditionCue("condition", r"unter (?:dem )?Vorbehalt", noun=True),
    ConditionCue("condition", r"nach Maßgabe", noun=True),
    ConditionCue("condition", r"erst mit", noun=True),
    ConditionCue("condition", r"(?:im|in) Falle?(?! dass)", noun=True),
    ConditionCue(
        "condition",
        r"bei (?:Nichterfüllung|Nichteinhaltung|Nichtzahlung|Nichtabnahme|Verstoß|Verstößen|Verletzung|Verzug|Zahlungsverzug|Beendigung|Kündigung|Vorliegen|Eintritt|Ausfall|Verlust|Überschreitung|Unterschreitung|Änderung|Änderungen|Zuwiderhandlung|Zuwiderhandlungen|Bedarf|Ablehnung|Verspätung|Fehlen|Wegfall|Störungen|Mängeln|Streitigkeiten|Unmöglichkeit|höherer Gewalt|Vertragsende)(?![\w])",
        noun=True,
    ),
    ConditionCue("condition", r"(?-i:Bei)(?= )", noun=True),
    ConditionCue("condition", r"bei(?= (?:wiederholten|Unstimmigkeiten|Meinungsverschiedenheiten))", noun=True),
    ConditionCue("condition", r"für den Fall,? dass"),
    ConditionCue("condition", r"für den Fall"),
    ConditionCue("condition", r"in dem Fall,? dass"),
    ConditionCue("condition", r"in den Fällen,? in denen"),
    ConditionCue("condition", r"in den Fällen"),
    ConditionCue("condition", r"im Falle,? dass"),
    ConditionCue("condition", r"unter der (?:Voraussetzung|Bedingung),? dass"),
    ConditionCue("condition", r"unter den Voraussetzungen"),
    ConditionCue("condition", r"unter der (?:Voraussetzung|Bedingung)"),
    ConditionCue("condition", r"vorausgesetzt,? dass"),
    ConditionCue("condition", r"dann,? wenn"),
    ConditionCue("condition", r"nur wenn"),
    ConditionCue("condition", r"nur dann,? wenn"),
    ConditionCue("condition", r"wenn"),
    ConditionCue("condition", r"sofern"),
    ConditionCue("condition", r"soweit"),
    ConditionCue("condition", r"falls"),
    ConditionCue("condition", r"insofern als"),
    ConditionCue("condition", r"insoweit als"),
    ConditionCue("temporal", r"solange"),
    ConditionCue("temporal", r"sobald"),
    ConditionCue(
        "temporal",
        r"bis(?= (?:der|die|das|ein|eine|er|sie|es|alle) (?:[\w\-]+ ){1,12}(?:ist|sind|wird|werden|hat|haben|wurde|wurden)\b)",
    ),
    ConditionCue("temporal", r"bis dass"),
    ConditionCue("temporal", r"sooft"),
    ConditionCue(
        "temporal", r"(?<=^|[.:;)\n]\s*)während(?= (?:der|dem|des|dieser|dieses|einer|eines|ihrer|seiner)\b)", noun=True
    ),
    ConditionCue("temporal", r"bis zur", noun=True),
    ConditionCue(
        "temporal", r"bis zum (?=Abschluss|Eintritt|Inkrafttreten|Ablauf|Zeitpunkt|Ende|Erlöschen)", noun=True
    ),
)

LIMIT_CUES = (
    LimitCue("<=", r"(?:innerhalb|binnen)(?= (?:der|des) (?:in|im|nach|vertraglich)\b)", ("phrase",)),
    LimitCue(">", r"später als", ("duration", "date", "other")),
    LimitCue(
        "<=",
        r"(?:längstens|spätestens|höchstens)(?: aber| jedoch)? bis(?: zum| zur| zu)?",
        ("duration", "date", "event"),
    ),
    LimitCue(
        "<=",
        r"spätestens(?: jedoch| aber)?(?: am| zum| bis| mit| bis zum| innerhalb von| nach| binnen)?",
        ("duration", "date", "event"),
    ),
    LimitCue("<=", r"längstens(?: für)?", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"höchstens", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"maximal", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=", r"nicht (?:mehr|länger|höher|größer|später) als", ("duration", "money", "percent", "number", "other")
    ),
    LimitCue(
        "<=",
        r"bis zu (?:einem|einer) (?:Höchst|Maximal|Gesamt)?\w* (?:von|in Höhe von)",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue("<=", r"bis zu", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<=",
        r"(?:begrenzt|beschränkt) auf(?: \d\.(?= \d))?",
        ("duration", "money", "percent", "number", "other", "phrase"),
    ),
    LimitCue(
        "<=",
        r"(?:Höchst|Maximal)(?:betrag|wert|dauer|preis|satz)(?: von)?",
        ("duration", "money", "percent", "number", "other"),
    ),
    LimitCue("<=", r"darf \w+ nicht (?:über|unter)schreiten", ("duration", "money", "percent", "number", "other")),
    LimitCue("<=", r"bis zum", ("date", "other", "duration")),
    LimitCue("<=", r"bis", ("date", "other", "duration")),
    LimitCue("<=", r"bis spätestens", ("date", "other", "duration")),
    LimitCue("<=", r"innerhalb(?: von| der| einer| eines)?", ("duration",)),
    LimitCue("<=", r"innert", ("duration",)),
    LimitCue("<=", r"binnen", ("duration",)),
    LimitCue(">=", r"mindestens", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"wenigstens", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"zumindest", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        ">=", r"nicht (?:weniger|kürzer|niedriger|geringer) als", ("duration", "money", "percent", "number", "other")
    ),
    LimitCue(
        ">=", r"(?:Mindest)\w*(?: von| in Höhe von| beträgt)?", ("duration", "money", "percent", "number", "other")
    ),
    LimitCue(">=", r"ab(?= (?:einem|einer|\d))", ("duration", "money", "percent", "number", "other")),
    LimitCue(">=", r"frühestens(?: am| ab| nach| mit)?", ("date", "duration", "event")),
    LimitCue(">", r"mehr als", ("duration", "money", "percent", "number", "other")),
    LimitCue(">", r"länger als", ("duration", "money", "percent", "number", "other")),
    LimitCue(">", r"größer als", ("duration", "money", "percent", "number", "other")),
    LimitCue(">", r"höher als", ("duration", "money", "percent", "number", "other")),
    LimitCue(">", r"über(?= (?:\d|EUR|€|CHF))", ("duration", "money", "percent", "number", "other")),
    LimitCue(">", r"(?:über|unter)schreitet", ("duration", "money", "percent", "number", "other")),
    LimitCue("<", r"weniger als", ("duration", "money", "percent", "number", "other")),
    LimitCue("<", r"kürzer als", ("duration", "money", "percent", "number", "other")),
    LimitCue("<", r"kleiner als", ("duration", "money", "percent", "number", "other")),
    LimitCue("<", r"niedriger als", ("duration", "money", "percent", "number", "other")),
    LimitCue("<", r"geringer als", ("duration", "money", "percent", "number", "other")),
    LimitCue(
        "<", r"unter(?= (?:\d|EUR|€|CHF|der Hälfte))", ("duration", "money", "percent", "number", "other", "phrase")
    ),
    LimitCue(
        ">",
        r"nach(?! (?:Maßgabe|Maßgaben|§|Art\.|Absatz|Abs\.|Ziffer|Nummer|Satz|den (?:Vorschriften|Bestimmungen|Regelungen|Grundsätzen|Regeln|allgemeinen)|dem (?:Recht|Gesetz|Stand)|diesem|dieser|diesen|deutschem|Ansicht|Wahl|Art|billigem|Möglichkeit|Bedarf|oben|unten|außen|wie|Anlage))(?= (?:\d|zwei|drei|vier|fünf|sechs|acht|zehn|einem (?:Monat|Jahr)|rechtskräftige[mr] \w+|Ablauf|Abschluss|Zugang|Erhalt|Eingang|Beendigung|Beginn|Bekanntgabe|Kenntnis|Erteilung|Rechnung\w*|Lieferung|Abnahme|Ende|Vertrags\w*|Inkrafttreten|Zustellung|Eintritt|Auf\w*|Vorlage|Fertigstellung|Unterzeichnung|Rechtskraft|Fällig\w*|Erbringung|Einreichung|Prüfung|Zuschlag\w*|Übergabe|Mitteilung|Veröffentlichung|(?:der|dem|des|ihrer|seiner|erfolgter|vollständiger|Vor\w*|einer) \w+(?:ung|gang|schluss|lauf|ende|beginn|tritt|halt|nahme|gabe|stellung)\b))",
        ("event", "date", "duration", "other"),
    ),
    LimitCue(
        "<",
        r"vor(?= (?:\d|Ablauf|Abschluss|Beginn|Ende|Inkrafttreten|Vertrags\w*|Zugang|Eingang|Fertigstellung|Abnahme|Lieferung|Durchführung|Aufnahme|Antritt|(?:der|dem|Ihrer|seiner|jeder|einer|Beendigung) \w*(?:ung|gang|schluss|lauf|ende|beginn|tritt|nahme|gabe|start|termin|reise|fahrt)\b))",
        ("event", "date", "duration", "other"),
    ),
    LimitCue(
        ">=", r"(?:und|oder) (?:mehr|länger|darüber)", ("duration", "money", "percent", "number", "other"), before=True
    ),
    LimitCue("<=", r"(?:und|oder) weniger", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(
        "<=",
        r"nicht (?:übersteigt|übersteigen|überschreitet|überschreiten)",
        ("duration", "money", "percent", "number", "other"),
        before=True,
    ),
    LimitCue("<=", r"begrenzt", ("duration", "money", "percent", "other"), before=True),
    LimitCue("<=", r"beschränkt", ("duration", "money", "percent", "number", "other"), before=True),
    LimitCue(
        ">",
        r"(?:übersteigt|übersteigen|überschreitet|überschreiten)",
        ("duration", "money", "percent", "number", "other"),
        before=True,
    ),
    LimitCue(
        "<", r"(?:unterschreitet|unterschreiten)", ("duration", "money", "percent", "number", "other"), before=True
    ),
)

GRAMMAR = ClauseGrammar(
    language="de",
    condition_cues=CONDITION_CUES,
    limit_cues=LIMIT_CUES,
    verb=VERB,
    verb_second=True,
    verb_first=(
        r"Kommt|Ist|Sind|Wird|Werden|Hat|Haben|Kann|Können|Erfolgt|Erfolgen|Gerät|Geraten|Tritt|Treten|Sollte|Sollten|Soll"
        r"|Liegt|Liegen|Besteht|Bestehen|Macht|Machen|Verletzt|Verstößt|Verlangt|Stellt|Stellen|Ergibt|Ergeben|Entsteht|Entstehen"
        r"|Erhöht|Erhöhen|Bewirkt|Endet|Kündigt|Verweigert|Überschreitet|Unterschreitet|Übersteigt|Unterlässt|Fällt|Lässt|Bedarf|Muss|Müssen|Darf"
        r"|Wurde|Wurden|Weist|Nimmt|Zahlt|Unterbleibt|Scheitert|Handelt|Beauftragt|Erbringt|Erklärt|Findet|Steht|Stehen|Bleibt|Geht|Gehen|Gibt"
    ),
    value=make_value_pattern(
        number_words=(
            r"eine[mnrs]?|ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|\w{0,12}(?:zehn|zig|hundert|tausend)|ein(?:em|er)? halbe[nsr]?"
        ),
        units=(
            r"Sekunden?|Minuten?|Stunden?|(?:Kalender|Werk|Arbeits|Bankarbeits|Geschäfts)?tage?[ns]?|(?:Kalender)?wochen?"
            r"|(?:Kalender)?monate?[ns]?|Quartale?[ns]?|(?:Kalender|Geschäfts|Vertrags)?jahre?[ns]?"
        ),
        months=r"Januar|Jänner|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember",
        currencies=r"EUR|€|Euro|CHF|Fr\.|Franken|DM|USD|US-Dollar|Cent",
        percent=r"%|v\.\s?H\.|Prozent(?:punkte?n?)?|vom Hundert",
        scales=r"Tausend|Mio|Million(?:en)?|Mrd|Milliarde(?:n)?|TEUR",
        unit_adjectives=r"volle[nr]?|weitere[nr]?|aufeinanderfolgende[nr]?|ganze[nr]?",
        measures=r"km/h|km|cm|mm|m²|m³|qm|m|kg|t|kW|kWh|MW|Volt|V|bar|°C|MBit/s|GB|Liter|l",
    ),
    range_start=r"\b(?:vom|von|Zeitraum|zwischen)\s(?:dem\s)?\d[^,;]{0,40}",
    lead=r"jedoch|aber|folgende|jeweils|einem|einer|eines|ein|der|die|das|den|dem|des|zu|von|insgesamt|jeweils|je|ca\.|rund|etwa|einen|Betrag|Höhe|in|Frist|Zeitraum|Dauer|Zeit|für|auf|um|am|zum|ersten|nächsten|nach",
    event_stop=r"und|oder|sowie|bei|durch|gegenüber|schriftlich|unter|vom|um|wieder|zurück|in|für|in Textform|mit|zu|an|auf|"
    + VERB,
    abbreviation=(
        r"(?:\b(?:\p{L}|\d{1,2}|Abs|Art|Nr|Nrn|Ziff|bzw|ca|vgl|gem|ggf|inkl|zzgl|evtl|usw|etc|Dr|Prof|Str|St|Tel|Mio|Mrd|bspw|sog|lit|Buchst|Bekl|Kl|Aufl|Hs|Anm|Rn|Rz|Fr|max|mind|einschl|insb|exkl|abzgl|Std|Min|Verf|Beschl|Urt)|z\. ?B|d\. ?h|u\. ?a|i\. ?d\. ?R|i\. ?S\. ?d|o\. ?ä|s\. ?o|v\. ?H)\.$"
    ),
)
