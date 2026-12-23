"""How Spanish contracts define their terms."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.clauses.definition_extraction import DefinitionGrammar
from lexnlp.extract.es.clause_grammar import GRAMMAR as CLAUSE_GRAMMAR

DEFINITION_GRAMMAR = DefinitionGrammar(
    language="es",
    joiner=r"o|u|y|e|y/o|individualmente|ya sea|bien|conjuntamente|indistintamente|respectivamente",
    article=r"el|la|los|las|lo|un|una|unos|unas|al|del|este|esta|estos|estas|cada|cualquier|todo|toda|todos|todas|aquel|aquella|aquellos|aquellas|el/los|la/las|el/la|los/las",
    means=(
        r"(?:tendrá el siguiente significado|tiene el siguiente significado|significa(?:rá|n|rán)?|se refiere(?:n)?|se referirá|hace(?:n)? referencia|hará referencia|quiere decir|designa(?:rá)?|denota"
        r"|se entiende(?:n)?(?: como| por)?|se entenderá(?:n)?(?: como| por)?(?! que\b)|se define(?:n)? como|(?:es|son|será(?:n)?)(?! (?:nul|válid|inválid|responsabl)[oae]s?\b)|comprende(?:rá)?|incluye(?:n)?|incluirá|consiste en|corresponde(?=\s+a))"
    ),
    bare_means=(
        r"(?:significa(?:rá|n|rán)?|quiere decir|se define(?:n)? como|se entiende(?:n)? (?:como|por)|se entenderá(?:n)? (?:como|por)|designa"
        r"|(?:es|son)(?= (?:todo|toda|todos|todas|aquel|aquella|aquellos|aquellas|cualquier|cada)\b| la persona (?:física|jurídica|natural)\b))"
    ),
    reference=r"(?:tendrá(?:n)?|tiene(?:n)?) el (?:mismo )?significado(?! siguiente)(?: que se (?:le |les )?(?:atribuye|asigna|indica|da|establece)(?:n)?)?(?: (?:atribuido|asignado|previsto|establecido|indicado))?(?: en)?|(?:según|tal como|conforme) se define(?:n)? en",
    inverted=(
        r"se (?:considera|considerará|consideran|considerarán|entiende|entenderá|entienden|entenderán)(?: por| como)? TERM(?:,)?(?: a)?(?= (?:el|la|los|las|aquel|aquella|aquellos|aquellas|todo|toda|todos|todas|cualquier|cada|siguientes|un|una)\b)(?: (?:los|las) siguientes:)?(?: las ofertas cuando)?",
        r"a (?:los|estos) efectos (?:de(?:l)? [^.;,]{3,60}, )?(?:se entiende por )TERM",
    ),
    named=(),
    label=(
        r"(?:de (?:ahora|aquí) )?en (?:adelante|lo sucesivo)|en lo que sigue|de aquí en más|en adelante también|a los efectos de (?:este|el presente) \w+|denominad[oa]s?|(?:se )?(?:les? )?denominará(?:n)?|serán denominados|será denominad[oa]|llamad[oa]s?|conocid[oa]s? como|designad[oa]s?|conjuntamente|parte(?:s)?|simplemente"
    ),
    name_label=r"(?<!\d\s)(?:de (?:ahora|aquí) )?en (?:adelante|lo sucesivo)(?:,? denominad[oa]s?)?|conocid[oa]s? como|a quien(?:es)? en (?:adelante|lo sucesivo) se (?:le|les) denominará",
    not_label=r"titulad[oa]s?|marca|lema|tales como|por ejemplo|leyenda|expresión|palabra",
    plural_label=r"conjuntamente|partes",
    boundary=(
        r"entre|por|con|de(?= (?:la|el|los|las)\b)(?: la| el| los| las)(?= (?-i:\p{Lu}))|del(?= (?-i:\p{Lu}))|según|en(?: el| la| los| las)?|que(?= (?:se|es)\b)|a|al|ante|bajo|desde|hasta|para|sobre|mediante|de(?= una parte| otra parte)(?: una parte| otra parte),?"
        r"|es|son|será|serán|tiene|celebran|suscriben|presente \w+,|parte,"
    ),
    small_words=r"de|del|la|las|el|los|y|e|para|en|por|a|al|della",
    not_term=r"también|esto|este|esta|ello|ella|él|nota|artículo|anexo|sí|no|cláusula|que",
    either=r"o|u",
    copula=r"es|son|consiste en|consisten en|se refiere a",
    duty=r"deberá|deberán|podrá|podrán|se obliga|se obligan|tendrá|tendrán|será|serán|debe|deben|puede|pueden|tiene|tienen|se efectuará|se realizará|queda|quedará|corresponde",
    glossary_heading=r"definiciones|glosario|se entender[áa]|se entiende|se considera|significado|siguientes términos|terminología",
    state=r"nul[oa]s?|válid[oa]s?|inválid[oa]s?|eficaz|ineficaz|resuelt[oa]s?|hech[oa]s?|\w+(?:ad|id)[oa]s?",
    abbreviation=CLAUSE_GRAMMAR.abbreviation,
)
