"""Ask LexNLP (2.x interface) for its answers.

LexNLP is AGPL. This script only calls its public functions from a separate
process; it contains none of its code.
"""

import importlib
import inspect

from protocol import serve

LANGUAGES = ("en", "de", "es", "pt")
#: capability -> language -> (module, function)
WHERE = {
    "date": {lang: (f"lexnlp.extract.{lang}.dates", "get_date_annotations") for lang in LANGUAGES},
    "duration": {lang: (f"lexnlp.extract.{lang}.durations", "get_duration_annotations") for lang in ("en", "de", "pt")},
    "money": {lang: (f"lexnlp.extract.{lang}.money", "get_money_annotations") for lang in LANGUAGES},
    "percent": {lang: (f"lexnlp.extract.{lang}.percents", "get_percent_annotations") for lang in LANGUAGES},
    "amount": {lang: (f"lexnlp.extract.{lang}.amounts", "get_amount_annotations") for lang in LANGUAGES},
    "ratio": {lang: (f"lexnlp.extract.{lang}.ratios", "get_ratio_annotations") for lang in LANGUAGES},
    "distance": {lang: (f"lexnlp.extract.{lang}.distances", "get_distance_annotations") for lang in LANGUAGES},
    "party": {"en": ("lexnlp.extract.en.entities.nltk_maxent", "get_company_annotations")},
    "citation": {"en": ("lexnlp.extract.en.citations", "get_citation_annotations")},
    "definition": {"en": ("lexnlp.extract.en.definitions", "get_definition_annotations")},
    "law": {
        "en": ("lexnlp.extract.en.regulations", "get_regulation_annotations"),
        "es": ("lexnlp.extract.es.regulations", "get_regulation_annotations"),
        "pt": ("lexnlp.extract.pt.regulations", "get_regulation_annotations"),
    },
}
WHERE["company"] = WHERE["party"]
#: One function reads all of these. Lengths are asked for as ``distance``.
MEASURES = ("area", "volume", "mass", "energy")
for kind in MEASURES:
    WHERE[kind] = {lang: (f"lexnlp.extract.{lang}.measures", "get_measure_annotations") for lang in LANGUAGES}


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
    if annotation.duration_type == "business day":
        return f"{number(annotation.amount)} business_day"
    return number(annotation.duration_days)


VALUE = {
    "date": lambda a: str(a.date)[:10],
    "duration": duration,
    "money": lambda a: f"{a.currency} {number(a.amount)}",
    "percent": lambda a: number(a.fraction * 100) if a.fraction is not None else None,
    "amount": lambda a: number(a.value),
    "ratio": lambda a: f"{number(a.left)}:{number(a.right)}",
    "distance": lambda a: f"{number(a.amount)} {a.distance_type}",
}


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
    try:
        module, name = WHERE[capability][language]
        extract = getattr(importlib.import_module(module), name)
    except (KeyError, ModuleNotFoundError, AttributeError) as error:
        raise NotImplementedError from error
    value = VALUE.get(capability, lambda annotation: None)
    # Amounts take much longer on long texts with this left on.
    options = {"extended_sources": False} if "extended_sources" in inspect.signature(extract).parameters else {}
    if capability in MEASURES:
        return lambda text: (
            (*a.coords, f"{number(a.amount)} {a.unit}") for a in extract(text, **options) if a.kind == capability
        )
    return lambda text: ((*a.coords, value(a)) for a in extract(text, **options))


if __name__ == "__main__":
    serve(build)
