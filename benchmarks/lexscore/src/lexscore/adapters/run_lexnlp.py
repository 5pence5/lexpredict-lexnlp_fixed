"""Ask LexNLP (2.x interface) for its answers.

LexNLP is AGPL. This script only calls its public functions from a separate
process; it contains none of its code.
"""

import importlib
import inspect

from protocol import serve

LANGUAGES = ("en", "de", "es", "pt")


def everywhere(module, name):
    return {lang: [(f"lexnlp.extract.{lang}.{module}", name)] for lang in LANGUAGES}


#: capability -> language -> places to look for (module, function); the first that exists is used.
#: A language without its own function is not covered, whatever the all_locales functions would fall back to.
WHERE = {
    "date": everywhere("dates", "get_date_annotations"),
    "duration": everywhere("durations", "get_duration_annotations"),
    "money": everywhere("money", "get_money_annotations"),
    "percent": everywhere("percents", "get_percent_annotations"),
    "amount": everywhere("amounts", "get_amount_annotations"),
    "ratio": everywhere("ratios", "get_ratio_annotations"),
    "distance": everywhere("distances", "get_distance_annotations"),
    "citation": everywhere("citations", "get_citation_annotations"),
    "definition": everywhere("definitions", "get_definition_annotations"),
    "court": everywhere("courts", "get_court_annotations"),
    "identifier": everywhere("identifiers", "get_identifier_annotations"),
    "law": everywhere("laws", "get_law_annotations"),
    "party": {"en": [("lexnlp.extract.en.entities.nltk_maxent", "get_company_annotations")]},
}
for quantity in ("amount", "money", "percent"):
    WHERE[quantity]["es"].append(("lexnlp.extract.es.numbers", f"get_{quantity}_annotations"))
# In German a reference to a decision has its own function; "citations" are gazettes and journals.
WHERE["citation"]["de"].insert(0, ("lexnlp.extract.de.court_citations", "get_court_citation_annotations"))
for lang in LANGUAGES:
    WHERE["law"][lang].append((f"lexnlp.extract.{lang}.regulations", "get_regulation_annotations"))
WHERE["company"] = WHERE["party"]
#: One function reads all of these. Lengths are asked for as ``distance``.
MEASURES = ("area", "volume", "mass", "energy")
for kind in MEASURES:
    WHERE[kind] = everywhere("measures", "get_measure_annotations")


def number(value):
    return None if value is None else format(value, "f")


#: Contract structure, which one function reads.
OUTLINE = {
    "clause": lambda outline: ((c.start, c.heading_end, " > ".join(c.path)) for c in outline.clauses),
    "contents": lambda outline: ((r.start, r.end, None) for r in outline.contents),
    "signature": lambda outline: ((r.start, r.end, None) for r in outline.signatures),
    "schedule": lambda outline: ((r.start, r.end, None) for r in outline.attachments),
}


def duration(annotation):
    """Business days stay business days. Everything else is in calendar days."""
    if "business day" in (annotation.duration_type, annotation.duration_type_en):
        return f"{number(annotation.amount)} business_day"
    unit = annotation.duration_type_en or annotation.duration_type
    if unit in ("hour", "minute", "second"):  # as the labels write them, not as a fraction of a day
        return f"{number(annotation.amount)} {unit}"
    return number(annotation.duration_days)


def measure(annotation):
    return f"{number(annotation.amount)} {annotation.unit}"


VALUE = {
    "date": lambda a: str(a.date)[:10],
    "duration": duration,
    "money": lambda a: f"{a.currency} {number(a.amount)}",
    "percent": lambda a: number(a.fraction * 100) if a.fraction is not None else None,
    "amount": lambda a: number(a.value),
    "ratio": lambda a: f"{number(a.left)}:{number(a.right)}",
    "distance": lambda a: f"{number(a.amount)} {a.distance_type}",
    "court": lambda a: a.name,
}


def find(places):
    for module, name in places:
        try:
            return getattr(importlib.import_module(module), name)
        except (ModuleNotFoundError, AttributeError):
            continue
    raise NotImplementedError


def build(capability, language):
    if capability == "sentence":
        # The 2.x line has one splitter, trained on English, for every language.
        from lexnlp.nlp.en.segments.sentences import get_sentence_span

        return lambda text: ((start, end, None) for start, end, _ in get_sentence_span(text))
    if capability in OUTLINE:
        try:
            from lexnlp.nlp.en.segments.outline import get_outline
        except ModuleNotFoundError as error:
            raise NotImplementedError from error
        read = OUTLINE[capability]
        return lambda text: read(get_outline(text))
    extract = find(WHERE.get(capability, {}).get(language, []))
    value = measure if capability in MEASURES else VALUE.get(capability, lambda annotation: None)
    # Amounts take much longer on long texts with this left on.
    parameters = inspect.signature(extract).parameters
    options = {"extended_sources": False} if "extended_sources" in parameters else {}

    def read(text, region=None):
        if "region" in parameters:
            options["region"] = region
        found = extract(text, **options)
        return ((*a.coords, value(a)) for a in found if capability not in MEASURES or a.kind == capability)

    return read


if __name__ == "__main__":
    serve(build)
