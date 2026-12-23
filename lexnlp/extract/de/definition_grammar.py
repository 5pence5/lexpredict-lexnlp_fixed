"""How German contracts define their terms."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.clauses.definition_extraction import DefinitionGrammar
from lexnlp.extract.de.clause_grammar import GRAMMAR as CLAUSE_GRAMMAR

DEFINITION_GRAMMAR = DefinitionGrammar(
    language="de",
    joiner=r"und|oder|bzw\.|beziehungsweise|sowie|auch|zusammen|gemeinsam|jeweils|einzeln",
    article=r"der|die|das|den|dem|des|ein|eine|einer|einem|einen|eines|diese|dieser|dieses|jede|jeder|jedes|alle|sämtliche",
    means=(
        r"(?:im Sinne (?:[^.;:\"„“]{3,60} ))?(?:bedeutet|bedeuten|bezeichnet|bezeichnen|meint|meinen|umfasst|umfassen|ist|sind|steht für|gilt|gelten)"
        r"|hat die folgende Bedeutung|haben die folgende Bedeutung"
    ),
    bare_means=(
        r"(?:bedeutet|bedeuten|bezeichnet|bezeichnen|umfasst(?= (?:den|die|das|alle|sämtliche)\b)"
        r"|im Sinne (?:dieser|dieses|diese[rs]|des|der) [^.;:\n]{3,60}? (?:ist|sind)"
        r"|(?:ist|sind)(?= (?:jede|jeder|jedes|jedermann|alle|sämtliche|solche|diejenigen|derjenige|diejenige|dasjenige)\b| eine? (?:natürliche|juristische)\b)|, das (?:ist|sind)|das (?:ist|sind))"
    ),
    reference=r"(?:hat|haben) die (?:in|im)(?= [^.;]{3,80}(?:Bedeutung|festgelegt|definiert))|ist in(?= [^.;]{3,60}definiert)",
    inverted=(
        r"(?:Als|Unter) TERM werden(?= (?:alle|sämtliche|zudem|die|der|das)\b)",
        r"im Sinne [^.;,]{3,60} (?:bedeutet|bezeichnet|meint|ist|sind)(?! (?:der|die|das|ein|eine)\b) TERM(?= (?:der|die|das|ein|eine|jede|jeder|jedes|alle)\b)",
        r"Unter TERM im Sinne [^.;,]{3,60} (?:ist|sind)",
        r"(?:Als|Unter) TERM (?:gilt|gelten|versteht man|verstehen die (?:Vertragsp|P)arteien|im Sinne [^.;,]{3,60} (?:gilt|gelten|ist|sind))(?= (?:der|die|das|ein|eine|jede|jeder|jedes|alle|insbesondere)\b)",
        r"(?:(?<=[.;:\n]\s?)|^\s*)(?:ist|sind) TERM(?= (?:(?:jede|jeder|jedes|alle|ein|eine)\b|(?-i:\p{Lu}[\p{L}-]+), (?:die|der|das|welche)\b))",
    ),
    named=(r"(?<!\s)(?:,?\s+)(?:gelten|gilt|werden|wird) als TERM(?=\s*(?:[.;]|bezeichnet|im Sinne))",),
    label=(
        r"nachfolgend|nachstehend|im [Ff]olgenden|im [Ww]eiteren|fortan|künftig|sogenannte[rsn]?|sog\.|kurz|genannt|bezeichnet als|gemeinsam|zusammen|insgesamt|jeweils"
    ),
    name_label=r"(?:nachfolgend|nachstehend|im [Ff]olgenden|im [Ww]eiteren)(?: kurz| auch| gemeinsam| nur| als)?",
    not_label=r"mit dem Titel|betitelt|Überschrift|Marke|z\. ?B\.|wie|Aufschrift",
    plural_label=r"gemeinsam|zusammen|insgesamt|Parteien",
    boundary=(
        r"zwischen|vertreten durch|von|vom|mit|nach|bei|zum|zur|für|durch|auf|an|am|in|im|aus|über|unter|und(?= (?:der|die|das|dem|den)\b)|ist|sind|wird|werden|hat|haben|gemäß|laut"
        r"|dass|wenn|sowie|des(?=\s+\p{Lu}[\p{L}-]+\s*$)"
    ),
    small_words=r"und|für|zur|zum|von|mit|in|im|über|zu|an|auf|bei",
    not_term=r"auch|unter|es|er|sie|wir|ich|dies|dabei|hier|hierbei|hiervon|davon|ausgenommen|voraussetzung|ziel|zweck|grundlage|gegenstand|anlage|anhang|artikel|ja|nein",
    either=r"oder|bzw\.",
    copula=r"ist|sind|bezeichnet|bezeichnen",
    duty=r"hat|haben|muss|müssen|kann|können|darf|dürfen|soll|sollen|ist verpflichtet|verpflichtet sich|wird|werden|gilt|gelten|erfolgt|beträgt",
    glossary_heading=r"Begriffsbestimmung|Definition|Begriffe|bedeute[nt]|bezeichne[nt]|im Sinne (?:dieser|dieses|des|der)|Glossar",
    abbreviation=CLAUSE_GRAMMAR.abbreviation,
    compounds=True,
)
