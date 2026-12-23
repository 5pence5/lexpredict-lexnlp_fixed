__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


class EsLanguageTokens:
    """
    Spanish parts of speech, used in a number of parsing methods
    """

    abbreviations = {
        "nr.",
        "abs.",
        "no.",
        "act.",
        "inc.",
        "p.",
        "pp.",
        "pág.",
        "págs.",
        "art.",
        "arts.",
        "ap.",
        "apdo.",
        "núm.",
        "núms.",
        "n.",
        "nº.",
        "fr.",
        "frac.",
        "párr.",
        "cap.",
        "sec.",
        "secc.",
        "sr.",
        "sra.",
        "d.",
        "dña.",
        "lic.",
        "ing.",
        "dr.",
        "dra.",
        "ud.",
        "uds.",
        "vd.",
        "vds.",
        "rec.",
        "exp.",
        "expte.",
        "etc.",
        "vid.",
        "cfr.",
        "s.a.",
        "s.l.",
        "s.l.u.",
        "s.a.u.",
        "c.v.",
        "r.l.",
        "ltda.",
        "cía.",
        "ee.uu.",
    }
    articles = ["el", "la", "los", "las"]
    conjunctions = ["y", "e", "o", "u"]
