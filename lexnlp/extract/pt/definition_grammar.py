"""How Portuguese contracts define their terms."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.clauses.definition_extraction import DefinitionGrammar
from lexnlp.extract.pt.clause_grammar import GRAMMAR as CLAUSE_GRAMMAR

DEFINITION_GRAMMAR = DefinitionGrammar(
    language="pt",
    joiner=r"ou|e|e/ou|individualmente|bem como|conjuntamente|em conjunto|respectivamente|simplesmente",
    article=r"o|a|os|as|um|uma|uns|umas|ao|à|do|da|este|esta|estes|estas|cada|qualquer|quaisquer|todo|toda|todos|todas|aquele|aquela|aqueles|aquelas",
    means=(
        r"(?:terá o seguinte significado|tem o seguinte significado|significa(?:rá|m|rão)?|refere(?:m)?-se|se refere(?:m)?|quer dizer|designa(?:rá)?|denota|é definid[oa] como|são definid[oa]s como"
        r"|entende(?:m)?-se(?: como| por)?|define(?:m)?-se como|(?:é|são|será|serão)(?! (?:nul|válid|inválid|responsáve)[oail]?s?\b)|compreende|corresponde(?=\s+a)|equivale(?=\s+a)|inclui|consiste em)"
    ),
    bare_means=(
        r"(?:significa(?:rá|m|rão)?|quer dizer|é definid[oa] como|são definid[oa]s como|entende(?:m)?-se(?: como| por)|define(?:m)?-se como|designa"
        r"|(?:é|são)(?= (?:todo|toda|todos|todas|aquele|aquela|aqueles|aquelas|qualquer|quaisquer|cada)\b| a pessoa (?:física|jurídica|natural|singular|coletiva)\b))"
    ),
    reference=r"(?:terá|terão|tem|têm) (?:o|um) (?:mesmo )?(?:significado|conteúdo|sentido)(?! seguinte)(?: que lhe(?:s)? (?:é|foi) (?:atribuído|dado))?(?: (?:atribuído|previsto|estabelecido|indicado|constante))?(?: n[oa]s?| em)?|(?:conforme|tal como|como) definid[oa]s? (?:em|n[oa]s?)",
    inverted=(
        r"(?:entende|entender|considera|consideram|entendem|define)(?:-se|-se-á|-se-ão)(?: por| como)? TERM(?:,)?(?= (?:o|a|os|as|aquele|aquela|aqueles|aquelas|todo|toda|todos|todas|qualquer|cada|um|uma)\b)",
    ),
    named=(),
    label=(
        r"doravante|a seguir|adiante|de ora em diante|daqui em diante|em diante|denominad[oa](?:\(?s\)?)?(?: por| como)?|designad[oa](?:\(?s\)?)?(?: individualmente)?(?: por| como)?|simplesmente|conhecid[oa]s? como|chamad[oa]s?|abreviadamente|conjuntamente|em conjunto|apenas|e individualmente"
    ),
    name_label=r"(?:abreviadamente |adiante )?(?:designad|denominad)[oa]s? (?:por|como)|denominad[oa]s?|(?:doravante|adiante|a seguir)(?:,? (?:denominad|designad)[oa]s?)?(?: simplesmente| apenas| abreviadamente)?(?: (?:por|como))?|conhecid[oa]s? como",
    not_label=r"intitulad[oa]s?|marca|lema|tais como|por exemplo|expressão|palavra|título",
    plural_label=r"conjuntamente|em conjunto|partes",
    boundary=(
        r"entre|por|pelo|pela|com|d[oa]s?(?= (?-i:\p{Lu}))|segundo|conforme|em|n[oa]s?|ao|aos|à|às|que(?= se\b)|perante|sob|desde|até|para|sobre|mediante|de um lado,?|de outro lado,?"
        r"|é|são|será|serão|tem|celebram|firmam"
    ),
    small_words=r"sobre|de|do|da|dos|das|e|para|em|no|na|por|a|o|della",
    not_term=r"também|isto|este|esta|ele|ela|nota|artigo|anexo|sim|não|cláusula|que"
    # a state after the name of a town, "São Paulo (SP)"
    r"|AC|AL|AP|AM|BA|CE|DF|ES|GO|MA|MT|MS|MG|PA|PB|PR|PE|PI|RJ|RN|RS|RO|RR|SC|SP|SE|TO",
    either=r"ou",
    copula=r"é|são|consiste em|refere-se a|caracteriza-se como",
    duty=r"deverá|deverão|poderá|poderão|obriga-se|obrigam-se|terá|terão|será|serão|deve|devem|pode|podem|tem|têm|fica|ficará|cabe",
    glossary_heading=r"definições|glossário|entende-se|considera(?:m)?-se|entendem-se|significado|seguintes termos|terminologia",
    state=r"nul[oa]s?|válid[oa]s?|inválid[oa]s?|eficaz|ineficaz|feit[oa]s?|\w+(?:ad|id)[oa]s?",
    abbreviation=CLAUSE_GRAMMAR.abbreviation,
)
