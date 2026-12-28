"""Puts a finding into one plain sentence."""

from __future__ import annotations

from lexnext.compare.classify import Finding

_VALUE_NAMES = {
    "duration": "time period",
    "amount": "amount",
    "percent": "percentage",
    "number": "number",
    "date": "date",
}
_LIMIT = 90


def shorten(text: str, limit: int = _LIMIT) -> str:
    """Return the text on one line, cut in the middle when long."""
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    head = line[: limit * 2 // 3].rsplit(" ", 1)[0]
    tail = line[-limit // 4 :].split(" ", 1)[-1]
    return f"{head} … {tail}"


def summarize(finding: Finding, old_text: str, new_text: str) -> str:
    """Describe a finding, quoting the words that changed."""
    old, new = shorten(old_text), shorten(new_text)
    kind, way = finding.kind, finding.direction
    if finding.kind in _VALUE_NAMES and (finding.old_value or finding.new_value):
        name = finding.about or _VALUE_NAMES[kind]
        name = name[0].upper() + name[1:]
        if finding.old_value and finding.new_value:
            longer = {
                ("duration", "increased"): "lengthened",
                ("duration", "decreased"): "shortened",
                ("date", "changed"): "changed",
            }.get((kind, way), {"increased": "raised", "decreased": "lowered"}.get(way, "changed"))
            return f"{name} {longer} from {finding.old_value} to {finding.new_value}."
        if finding.new_value:
            return f"{name} of {finding.new_value} added: “{new}”."
        return f"{name} of {finding.old_value} removed: “{old}”."
    if finding.rule == "value.unit":
        return f"The unit changed from “{old}” to “{new}”."
    if finding.rule == "modality.swap":
        a, b = finding.old_value, finding.new_value
        return f"“{old}” became “{new}”: {a} is now {b}."
    if finding.rule == "value.identifier" and not (finding.old_value and finding.new_value):
        return f"“{shorten(finding.old_value or finding.new_value or '')}” {way}."
    if finding.rule == "value.identifier":
        return f"“{shorten(finding.old_value or '')}” became “{shorten(finding.new_value or '')}”."
    if finding.rule == "law.year":
        return f"“{finding.old_value}” became “{finding.new_value}”."
    if finding.rule == "reference.stale":
        return f"“{new}” still has its old number, but that number is now a different clause."
    if finding.rule == "reference.target":
        return f"The reference to “{old}” now goes to “{new}”, which is a different clause."
    if finding.rule == "party.mutual":
        return f"The parties covered changed from “{old}” to “{new}”."
    if finding.rule == "party.swapped":
        return f"The parties changed places: “{old}” became “{new}”."
    label = {
        "party": "Party",
        "scope": "Scope",
        "condition": "Condition",
        "exception": "Exception",
        "standard": "Standard",
        "law": "Law or forum",
        "reference": "Reference",
        "definition": "Definition",
        "modality": "Duty or right",
        "obligation_added": "New duty",
        "obligation_removed": "Duty",
        "amount": "Amount",
        "other": "Wording",
    }.get(kind, "Wording")
    if old and new:
        moved = f" ({way})" if way not in {"changed", "added", "removed"} else ""
        return f"{label} changed{moved}: “{old}” became “{new}”."
    if new:
        return f"{label}: “{new}”." if kind == "obligation_added" else f"{label} added: “{new}”."
    return f"{label} removed: “{old}”."
