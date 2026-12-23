"""Reads a Word file into a ``Document``."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Final
from xml.etree import ElementTree as ET

from lexnext import Annotation, Document, Issue
from lexnext.readers.word.assemble import Assembler, NoteCall, Reference, block_id, plain_text
from lexnext.readers.word.errors import WordReadError
from lexnext.readers.word.numbering import Numbering
from lexnext.readers.word.numformat import format_number
from lexnext.readers.word.package import Package, Source
from lexnext.readers.word.properties import Styles, is_on
from lexnext.readers.word.story import BlockItem, StoryReader
from lexnext.readers.word.view import Grid, Line, Revisions, Shown, View

_MESSAGES: Final = {
    "word.too_deep": "some content is nested too deeply and was left out",
    "word.embedded_document": "the file embeds another document, which was not read",
    "word.linked_document": "the file links to another document, which was not read",
    "word.missing_list": "some paragraphs use a list that the file does not define",
    "word.missing_part": "a part of the file is missing or damaged and was left out",
    "word.pictures_only": "the file is nearly all pictures, so its text may be in a scan",
    "word.stale_references": "some cross-references show a number their target no longer has",
    "word.broken_references": "some cross-references point to something that is not there",
    "word.unknown_format": "a list uses a number format that is shown as plain digits",
}
_CORE_PROPERTIES: Final = {
    "title": "title", "creator": "author", "created": "created", "modified": "modified",
    "lastModifiedBy": "last_modified_by", "revision": "revision", "language": "language",
}  # fmt: skip
_INVISIBLE: Final = re.compile(r"[\s\u200b-\u200f\u202a-\u202e\u2066-\u2069]+")
_LONG_WORD: Final = re.compile(r"[^\W\d_]{3,}\.?")
_BROKEN: Final = re.compile(r"\s*(?:error!|fehler!|erreur|¡error!|errore|fout!)", re.IGNORECASE)


def read_docx(source: Source, *, revisions: Revisions = "final") -> Document:
    """Read a ``.docx`` file.

    ``source`` is a path, the bytes of the file, or a file opened in binary mode.
    ``revisions`` picks what the text shows: ``final`` is the contract with all tracked changes
    accepted, ``original`` is the contract before them, and ``all`` holds both. Changes that are
    not in the text are still there as annotations.

    Raises ``WordReadError`` when the file is not a Word document that can be read. Smaller
    problems do not stop the reading. They are listed in ``Document.issues``.
    """
    if revisions not in {"final", "original", "all"}:
        raise ValueError("revisions must be 'final', 'original' or 'all'")
    return _Reader(Package(source), revisions).read()


class _Reader:
    def __init__(self, package: Package, revisions: Revisions) -> None:
        self._package = package
        self._codes: dict[str, None] = {}
        self._links = {r.id: r for r in package.relationships(package.main)}
        self._styles = Styles.read(self._part("styles"))
        self._numbering = Numbering(self._part("numbering"), self._styles)
        self._revisions = revisions
        self._view = View(self._styles, self._numbering, revisions, self._report)
        self._out = Assembler()

    def _report(self, code: str) -> None:
        self._codes[code] = None

    def _part(self, kind: str) -> ET.Element | None:
        for link in self._links.values():
            if link.type == kind and not link.external:
                return self._xml(link.target)
        return None

    def _part_name(self, kind: str) -> str | None:
        for link in self._links.values():
            if link.type == kind and not link.external and self._package.has(link.target):
                return link.target
        return None

    def _xml(self, name: str) -> ET.Element | None:
        """Read a part that the document can do without."""
        if not self._package.has(name):
            self._report("word.missing_part")
            return None
        try:
            return self._package.xml(name)
        except WordReadError as error:
            if error.code in {"word.too_large", "word.doctype"}:
                raise
            self._report("word.missing_part")
            return None

    def read(self) -> Document:
        """Read every story in turn."""
        main = self._package.main
        root = self._package.xml(main)
        body = root.find("w_body")
        if body is None:
            raise WordReadError("word.no_document", "the file holds no Word document")
        stories = StoryReader(main, root, self._styles, self._report)
        items = stories.blocks(body)
        out = self._out
        if self._revisions != "original":
            self._number_before(items)
        out.story(self._view.lay_out(items, self._view.counters()))
        settings = self._part("settings")
        for kind in ("footnote", "endnote"):
            self._notes(kind, root, settings)
        self._regions(root)
        self._comments()
        self._references()
        self._external_links()
        text = out.text
        if out.pictures and len(text.strip()) < 200:
            self._report("word.pictures_only")
        return Document(
            text,
            blocks=tuple(out.blocks()),
            annotations=tuple(_within(out.annotations, len(text))),
            origins=tuple(out.origins),
            issues=tuple(Issue(code, _MESSAGES[code]) for code in self._codes),
            metadata=tuple(self._metadata(settings).items()),
        )

    def _number_before(self, items: list[BlockItem]) -> None:
        """Work out the numbers as they were before the tracked changes."""
        if not _has_changes(items):
            return
        view = View(self._styles, self._numbering, "original", lambda _: None)
        for line in _lines(view.lay_out(items, view.counters())):
            source = line.sources[-1]
            if line.number is not None:
                self._out.before[(source.part, source.index)] = line.number.text.strip()

    def _notes(self, kind: str, root: ET.Element, settings: ET.Element | None) -> None:
        calls = [call for call in self._out.calls if call.kind == kind]
        name = self._part_name(kind + "s")
        if not calls or name is None:
            return
        part = self._xml(name)
        if part is None:
            return
        stories = StoryReader(name, part, self._styles, self._report)
        notes = {note.get("w_id", ""): note for note in part.findall("w_" + kind)}
        number_format = _note_format(kind, root, settings)
        counters = self._view.counters()
        number = 0
        for call in calls:
            note = notes.get(call.id)
            if note is None:
                continue
            number += not call.custom
            shown = self._view.lay_out(stories.blocks(note), counters)
            mark = None if call.custom else format_number(number, number_format)
            self._out.note(NoteCall(kind, call.id, call.at, call.custom), mark, shown)

    def _regions(self, root: ET.Element) -> None:
        """Write each header and footer once, in the order in which sections use them."""
        seen: set[str] = set()
        counters = self._view.counters()
        for section, properties in enumerate(root.iter("w_sectPr"), 1):
            for reference in properties:
                kind = {"w_headerReference": "header", "w_footerReference": "footer"}.get(
                    reference.tag
                )
                link = self._links.get(reference.get("r_id", ""))
                if kind is None or link is None or link.external or link.target in seen:
                    continue
                seen.add(link.target)
                part = self._xml(link.target)
                if part is None:
                    continue
                stories = StoryReader(link.target, part, self._styles, self._report)
                shown = self._view.lay_out(stories.blocks(part), counters)
                if plain_text(shown).strip():
                    pages = reference.get("w_type", "default")
                    self._out.region(kind, shown, {"section": section, "pages": pages})

    def _comments(self) -> None:
        name = self._part_name("comments")
        part = self._xml(name) if name is not None else None
        if name is None or part is None:
            return
        stories = StoryReader(name, part, self._styles, self._report)
        by_paragraph: dict[str, str] = {}
        for comment in part.findall("w_comment"):
            for paragraph in comment.iter("w_p"):
                by_paragraph[paragraph.get("w14_paraId", "")] = comment.get("w_id", "")
        parents: dict[str, str] = {}
        done: dict[str, bool] = {}
        extended = self._part("commentsExtended")
        for extra in extended.iter("w15_commentEx") if extended is not None else ():
            identifier = by_paragraph.get(extra.get("w15_paraId", ""))
            if identifier is None:
                continue
            done[identifier] = extra.get("w15_done", "0") in {"1", "true"}
            parent = by_paragraph.get(extra.get("w15_paraIdParent", "-"))
            if parent is not None:
                parents[identifier] = parent
        for comment in part.findall("w_comment"):
            identifier = comment.get("w_id", "")
            place = self._out.comments.get(identifier)
            if place is None and identifier in parents:
                place = self._out.comments.get(parents[identifier])
            if place is None:
                continue
            shown = self._view.lay_out(stories.blocks(comment), self._view.counters())
            end = place.start if place.end is None else max(place.start, place.end)
            self._out.annotations.append(
                Annotation(
                    "comment",
                    min(place.start, self._out.position),
                    min(end, self._out.position),
                    plain_text(shown),
                    (
                        ("id", identifier),
                        ("author", comment.get("w_author")),
                        ("date", comment.get("w_date")),
                        ("reply_to", parents.get(identifier)),
                        ("resolved", done.get(identifier, False)),
                    ),
                )
            )

    def _references(self) -> None:
        text = self._out.text
        for reference in self._out.references:
            found = reference.field
            name = found.option("l") if found.name == "HYPERLINK" else None
            name = name or found.argument()
            if not name or reference.end <= reference.start:
                continue
            target = self._out.bookmarks.get(name)
            node = target[0] if target and target[0] < len(self._out.nodes) else None
            attributes: dict[str, str | bool | None] = {
                "field": found.name,
                "bookmark": name,
                "target": None if node is None else block_id(node),
            }
            shown = text[reference.start : reference.end]
            if _BROKEN.match(shown) or (node is None and not name.startswith("_top")):
                self._report("word.broken_references")
            elif node is not None:
                stale = self._is_stale(reference, node, shown)
                if stale is not None:
                    attributes["stale"] = stale
                    if stale:
                        self._report("word.stale_references")
            self._out.annotations.append(
                Annotation("ref", reference.start, reference.end, None, tuple(attributes.items()))
            )

    def _is_stale(self, reference: Reference, node: int, shown: str) -> bool | None:
        """Compare the number a reference shows with the number its target has now."""
        if reference.field.name != "REF" or not set(reference.field.switches) & set("rnw"):
            return None
        label = self._out.nodes[node].label
        if label is None or label.origin != "automatic" or label.full is None:
            return None
        seen = _bare(shown)
        full, own = _bare(label.full), _bare(label.text)
        return not (seen and (seen == own or full.endswith(seen) or seen.endswith(own)))

    def _external_links(self) -> None:
        for start, end, where in self._out.links:
            address = where if isinstance(where, str) else None
            if isinstance(where, tuple):
                part, identifier, _ = where
                links = (
                    self._links
                    if part == self._package.main
                    else {r.id: r for r in self._package.relationships(part)}
                )
                link = links.get(identifier)
                address = link.target if link is not None and link.external else None
            if address and end > start:
                self._out.annotations.append(
                    Annotation("link", start, end, None, (("address", address),))
                )

    def _metadata(self, settings: ET.Element | None) -> dict[str, str | int | bool | None]:
        found: dict[str, str | int | bool | None] = {
            "format": "docx",
            "revisions": self._revisions,
            "tracked_changes": any(a.kind.startswith("revision.") for a in self._out.annotations),
        }
        if settings is not None and is_on(settings.find("w_trackRevisions")):
            found["tracking_on"] = True
        for link in self._package.relationships(""):
            if link.external or not self._package.has(link.target):
                continue
            if link.type in {"core-properties", "extended-properties"}:
                root = self._xml(link.target)
                for item in root.iter() if root is not None else ():
                    local = item.tag.rpartition("}")[2]
                    if link.type == "core-properties" and local in _CORE_PROPERTIES and item.text:
                        found[_CORE_PROPERTIES[local]] = item.text.strip()
                    elif local == "Application" and item.text:
                        found["application"] = item.text.strip()
        found.setdefault("language", self._styles.language)
        return found


def _within(annotations: list[Annotation], size: int) -> list[Annotation]:
    """Sort annotations, and pull in those that sat on a line end that was dropped."""
    kept = [
        a if a.end <= size else replace(a, start=min(a.start, size), end=size) for a in annotations
    ]
    return sorted(kept, key=lambda a: (a.start, a.end))


def _note_format(kind: str, root: ET.Element, settings: ET.Element | None) -> str:
    """Return the number format of the notes. The document's sections beat its settings."""
    for place in (*root.iter("w_sectPr"), *((settings,) if settings is not None else ())):
        found = place.find(f"w_{kind}Pr/w_numFmt")
        if found is not None:
            return found.get("w_val", "decimal")
    return "decimal" if kind == "footnote" else "lowerRoman"


def _bare(label: str) -> str:
    """Reduce a number to what two forms of it have in common."""
    return _INVISIBLE.sub("", _LONG_WORD.sub("", label)).rstrip(".:").lower()


def _lines(shown: list[Shown]) -> list[Line]:
    out: list[Line] = []
    for item in shown:
        if isinstance(item, Grid):
            for _, cells in item.rows:
                for cell in cells or ():
                    out.extend(_lines(cell.lines))
        else:
            out.append(item)
    return out


def _has_changes(items: list[BlockItem]) -> bool:
    for item in items:
        if hasattr(item, "rows"):
            for row in item.rows:
                if row.changes or any(c.changes or _has_changes(c.items) for c in row.cells):
                    return True
        elif (
            item.mark_changes
            or item.old_properties is not None
            or any(i.changes for i in item.items)
        ):
            return True
    return False


__all__ = ["read_docx"]
