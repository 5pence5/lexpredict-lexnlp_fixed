"""Ask the new LexNLP 3.0 library (working name lexnext) for its answers."""

import re

from protocol import serve

LOCALES = {"en": "en-US", "de": "de-DE", "es": "es-ES", "pt": "pt-BR"}
#: capability -> the library's own kinds
KINDS = {
    "date": {"date"},
    "duration": {"duration"},
    "money": {"money"},
    "percent": {"percent"},
    "ratio": {"ratio"},
    "distance": {"distance"},
    "definition": {"term.definition"},
    "citation": {"citation.case"},
    "law": {"citation.legislation", "citation.rule"},
    "court": {"citation.court"},
    "identifier": {"identifier"},
    "clause": {"clause.numbered"},
    "party": {"party", "mention.party"},
    "party_role": {"party"},
    "party_alias": {"party"},
    "party_label": {"party"},
    "deadline": {"deadline"},
    "obligation": {"obligation"},
    "prohibition": {"prohibition"},
    "permission": {"permission"},
    "exemption": {"exemption"},
}


PARTY_PARTS = {"party_role": ("role",), "party_alias": ("alias",), "party_label": ("role", "alias")}


def plain(number):
    return format(number, "f")


def written(value):
    """Give a core value the form that labels use. None when the text leaves it open."""
    name = type(value).__name__
    if name == "DateValue" and None not in (value.year, value.month, value.day):
        return f"{value.year:04}-{value.month:02}-{value.day:02}"
    if name == "DurationValue":
        return f"{plain(value.count)} {'business_' if value.business else ''}{value.unit}"
    if name == "MoneyValue":
        return f"{value.currency} {plain(value.amount)}"
    if name == "PercentValue":
        return plain(value.percent)
    return None


def deadline(rule):
    """``30 day after`` for a period. None for a deadline that is a date."""
    if rule.offset is None:
        return None
    direction = {"after": " after", "before": " before", "notice": " before"}.get(rule.relation, "")
    return written(rule.offset) + direction


def clause_path(result, item):
    """Every number from the outermost clause down, such as ``4 > 4.2 > (a)``."""
    path = []
    while item is not None:
        above = next(iter(result.relations_from(item.id, "clause.part_of")), None)
        parent = result.get(above.target_id) if above else None
        label = item.value.label
        if parent is not None and label.startswith(parent.value.label):
            label = label[len(parent.value.label) :]
        path.append(label.removeprefix("Article ").strip())
        item = parent
    return " > ".join(reversed(path))


def answers(capability, text, found):
    for item in found:
        if capability in ("money", "percent") and item.kind != capability:
            continue  # money.cap and the like cover whole clauses around an amount
        sure = () if item.confidence is None else (item.confidence,)
        if capability in PARTY_PARTS:
            wanted = PARTY_PARTS[capability]
            for part in item.parts:
                if part.role in wanted:
                    yield part.start, part.end, item.value.name, *sure
        elif capability == "party":
            if item.kind == "party" or item.provenance.rule_id == "name":
                name = next((p for p in item.parts if p.role == "name"), item)
                yield name.start, name.end, None, *sure
        elif capability in ("obligation", "prohibition", "permission", "exemption"):
            trigger = next(p for p in item.parts if p.role == "trigger")
            yield trigger.start, trigger.end, item.value.actor or "none", *sure
        elif capability == "deadline":
            # "Promptly" and "on demand" are deadlines without a number, which labels leave out.
            if item.value.offset or re.search(r"\b(1[89]|20)\d\d\b", text[item.start : item.end]):
                yield item.start, item.end, deadline(item.value), *sure
        elif capability == "clause":
            heading = next((p for p in item.parts if p.role == "heading"), item)
            yield item.start, heading.end, clause_path(found, item), *sure
        else:
            yield item.start, item.end, written(item.value), *sure


def build(capability, language):
    if capability not in KINDS or language not in LOCALES:
        raise NotImplementedError
    from lexnext import extract
    from lexnext.core.errors import CoreError

    locale, kinds = LOCALES[language], KINDS[capability]
    try:
        extract("Test.", locale=locale, kinds=kinds)
    except CoreError as error:
        raise NotImplementedError from error

    def read(text, region=None):
        # The country decides whether 01/02/2026 is in January or February, and what "$" means.
        place = f"{language}-{region}" if region else locale
        return answers(capability, text, extract(text, locale=place, kinds=kinds))

    return read


if __name__ == "__main__":
    serve(build)
