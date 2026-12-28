"""Reads a Word file into a ``Document``."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final
from xml.etree import ElementTree as ET

from lexnext import Annotation, Document, Issue
from lexnext.readers._apart import (
    CRASHED,
    TOO_SLOW,
    Answer,
    as_json,
    document_from,
    read_apart,
)
from lexnext.readers.word.assemble import Assembler, Reference, block_id, plain_text, printed_text
from lexnext.readers.word.errors import WordReadError
from lexnext.readers.word.numbering import Numbering
from lexnext.readers.word.numformat import format_number
from lexnext.readers.word.package import Package, Relationship, Source, read_source
from lexnext.readers.word.properties import Styles, int_child, is_on, to_int
from lexnext.readers.word.story import BlockItem, StoryReader
from lexnext.readers.word.view import Grid, Line, Revisions, Shown, View

_REGIONS: Final = {"w_headerReference": "header", "w_footerReference": "footer"}
_MESSAGES: Final = {
    "word.too_deep": "some content is nested too deeply and was left out",
    "word.embedded_document": "the file embeds another document, which was not read",
    "word.linked_document": "the file links to another document, which was not read",
    "word.missing_list": "some paragraphs use a list that the file does not define",
    "word.missing_part": "a part of the file is missing or damaged and was left out",
    "word.pictures_only": "the file is nearly all pictures, so its text may be in a scan",
    "word.unseen_text": "some text in the result is white or tiny, so a person may not see it",
    "word.unclosed_field": "a field has no end, so its code may show in the text",
    "word.unplaced_comments": "some comments are not attached to any place and were left out",
    "word.page_numbered_notes": "notes restart on each page, so their numbers may differ",
    "word.stale_references": "some cross-references show a number their target no longer has",
    "word.broken_references": "some cross-references point to something that is not there",
    "word.struck_text": "some words are struck out; they are in the text, marked emphasis.strike",
    "word.unknown_format": "a list uses a number format that is shown as plain digits",
}
_CORE_PROPERTIES: Final = {
    "title": "title", "creator": "author", "created": "created", "modified": "modified",
    "lastModifiedBy": "last_modified_by", "revision": "revision", "language": "language",
}  # fmt: skip
_INVISIBLE: Final = re.compile(r"[\s\u200b-\u200f\u202a-\u202e\u2066-\u2069]+")
_LONG_WORD: Final = re.compile(r"[^\W\d_]{3,}\.?")
_BROKEN: Final = re.compile(r"\s*(?:error!|fehler!|erreur|¡error!|errore|fout!)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Limits:
    """What reading one file may use, at most."""

    seconds: float = 120
    memory: int = 2_000_000_000
    """In bytes. It has no effect on Windows and macOS, which offer no such limit."""


LIMITS: Final = Limits()
_FAILURES: Final = {
    TOO_SLOW: "reading the file took longer than the limit",
    CRASHED: "reading the file failed, or needed more memory than the limit",
}

_SMALLEST: Final = 4
"""Half points. Letters of this size or less cannot be read on paper."""
_PAPER: Final = frozenset({"", "auto", "ffffff"})


def _has_unseen_text(body: ET.Element, revisions: Revisions) -> bool:
    """Return whether a run is white on white paper, or tiny. Such text may be there for programs.

    Only what a run itself says is looked at. White text in a table, or under a shade or
    highlight, is usually a heading on a dark ground, so it is left alone.
    """
    gone = {
        "original": {"w_ins", "w_moveTo"},
        "final": {"w_del", "w_moveFrom"},
        "all": set(),
    }[revisions]
    todo = [(body, False)]
    while todo:
        parent, dark = todo.pop()
        for element in parent:
            if element.tag in gone:
                continue
            if element.tag != "w_r":
                looks = element.find("w_pPr") if element.tag == "w_p" else None
                if looks is not None and revisions == "original":
                    old = looks.find("w_pPrChange/w_pPr")
                    if old is not None:
                        looks = old
                shaded = element.tag in {"w_tbl", "w_txbxContent"} or _is_shaded(looks)
                todo.append((element, dark or shaded))
                continue
            look = element.find("w_rPr")
            if look is None:
                todo.append((element, dark))
                continue
            if revisions == "original":
                old = look.find("w_rPrChange/w_rPr")
                if old is not None:
                    look = old
            if is_on(look.find("w_vanish")):
                continue
            size = int_child(look, "w_sz")
            color = look.find("w_color")
            white = color is not None and color.get("w_val", "").lower() == "ffffff"
            pale = white and not dark and not _is_shaded(look)
            tiny = size is not None and 0 < size <= _SMALLEST
            if (pale or tiny) and any(
                (t.text or "").strip() for t in element if t.tag in {"w_t", "w_delText"}
            ):
                return True
    return False


def _is_shaded(look: ET.Element | None) -> bool:
    if look is None:
        return False
    if look.find("w_highlight") is not None or look.find("w_pStyle") is not None:
        return True  # a style may bring a shade of its own
    shade = look.find("w_shd")
    if shade is None:
        return False
    return shade.get("w_fill", "").lower() not in _PAPER or shade.get("w_themeFill") is not None


def read_docx(
    source: Source, *, revisions: Revisions = "final", limits: Limits | None = LIMITS
) -> Document:
    """Read a ``.docx`` file.

    ``source`` is a path, the bytes of the file, or a file opened in binary mode.
    ``revisions`` picks what the text shows: ``final`` is the contract with all tracked changes
    accepted, ``original`` is the contract before them, and ``all`` holds both. Changes that are
    not in the text are still there as annotations.

    A file can be made to use up time and memory, so each is read in a process of its own, which
    is stopped at the ``limits``. ``None`` turns this off, for files that you trust. That saves
    a fraction of a second a file.

    Raises ``WordReadError`` when the file is not a Word document that can be read. Smaller
    problems do not stop the reading. They are listed in ``Document.issues``.
    """
    if revisions not in {"final", "original", "all"}:
        raise ValueError("revisions must be 'final', 'original' or 'all'")
    return read_all(source, (revisions,), limits)[0]


def read_all(
    source: Source, revisions: Sequence[Revisions], limits: Limits | None
) -> list[Document]:
    """Read one file in several ways."""
    data = read_source(source)
    if limits is None:
        package = Package(data)
        if len(revisions) == 1:
            return [_Reader(package, revisions[0]).read()]
        # Charge the main part to every view. A note used only by one
        # version must not eat into the other version's allowance.
        shared = _Shared(package.xml(package.main))
        return [_Reader(package.another_view(), r).read(shared) for r in revisions]
    answer = read_apart(
        f"{__name__}:work",
        data,
        {"revisions": list(revisions)},
        seconds=limits.seconds,
        memory=limits.memory,
    )
    if "documents" in answer:
        return [document_from(d, None) for d in answer["documents"]]
    code = answer["error"]
    if code in _FAILURES:
        raise WordReadError(f"word.{code}", _FAILURES[code])
    raise WordReadError(code, answer["message"])


def work(data: bytes, options: dict[str, Any], alive: Callable[[], None]) -> Answer:  # noqa: ARG001
    """Read the file, in the other process."""
    try:
        found = read_all(data, options["revisions"], None)
    except WordReadError as error:
        return {"error": error.code, "message": error.message}
    return {"documents": [as_json(d) for d in found]}


@dataclass(slots=True)
class _Shared:
    """The read-only body and its original numbers, only for views of one file."""

    root: ET.Element
    items: list[BlockItem] | None = None
    issues: tuple[str, ...] = ()
    numbers: dict[tuple[str, int], str] | None = None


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
        self._targets: dict[str, dict[str, Relationship]] = {package.main: self._links}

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

    def _stories(self, name: str, root: ET.Element) -> StoryReader:
        return StoryReader(
            name, root, self._styles, self._report, original=self._revisions == "original"
        )

    def _body(self, root: ET.Element, body: ET.Element, shared: _Shared | None) -> list[BlockItem]:
        if shared is None:
            return self._stories(self._package.main, root).blocks(body)
        if shared.items is not None:
            for code in shared.issues:
                self._report(code)
            return shared.items
        # A tracked change of style may give the runs themselves different
        # properties in each view. In that case share only the XML.
        if any(node.tag in {"w_pPrChange", "w_rPrChange"} for node in body.iter()):
            return self._stories(self._package.main, root).blocks(body)
        prior = set(self._codes)
        shared.items = self._stories(self._package.main, root).blocks(body)
        shared.issues = tuple(code for code in self._codes if code not in prior)
        return shared.items

    def read(self, shared: _Shared | None = None) -> Document:
        """Read every story in turn."""
        root = shared.root if shared is not None else self._package.xml(self._package.main)
        body = root.find("w_body")
        if body is None:
            raise WordReadError("word.no_document", "the file holds no Word document")
        if _has_unseen_text(body, self._revisions):
            self._report("word.unseen_text")
        items = self._body(root, body, shared)
        out = self._out
        if self._revisions != "original":
            if shared is not None and shared.numbers is not None:
                out.before = shared.numbers
            elif _has_changes(items):
                original = View(self._styles, self._numbering, "original", lambda _: None)
                out.before = _numbers(original.lay_out(items, original.counters()))
        shown = self._view.lay_out(items, self._view.counters())
        if self._revisions == "original" and shared is not None and shared.items is not None:
            shared.numbers = _numbers(shown) if _has_changes(items) else {}
        out.story(shown)
        settings = self._part("settings")
        sections = _sections(root)
        for kind in ("footnote", "endnote"):
            self._notes(kind, sections, settings)
        self._regions(sections, settings)
        self._comments()
        self._references()
        self._external_links()
        if self._package.has_damaged_links:
            self._report("word.missing_part")
        text = out.text
        if out.pictures and len(text.strip()) < 200:
            self._report("word.pictures_only")
        if any(a.kind == "emphasis.strike" for a in out.annotations):
            self._report("word.struck_text")
        return Document(
            text,
            blocks=tuple(out.blocks()),
            annotations=tuple(_within(out.annotations, len(text))),
            origins=tuple(out.origins),
            issues=tuple(Issue(code, _MESSAGES[code]) for code in self._codes),
            metadata=tuple(self._metadata(settings).items()),
        )

    def _notes(self, kind: str, sections: list[ET.Element], settings: ET.Element | None) -> None:
        calls = [call for call in self._out.calls if call.kind == kind]
        name = self._part_name(kind + "s")
        if not calls or name is None:
            return
        part = self._xml(name)
        if part is None:
            return
        stories = self._stories(name, part)
        notes = {note.get("w_id", ""): note for note in part.findall("w_" + kind)}
        rules = [NoteRules.read(kind, section, settings) for section in (*sections, None)]
        if any(rule.restart == "eachPage" for rule in rules):
            self._report("word.page_numbered_notes")
        counters = self._view.counters()
        written: dict[str, tuple[str | None, int]] = {}
        number = section = -1
        for call in calls:
            note = notes.get(call.id)
            if note is None:
                continue
            if call.changes:
                self._out.lost_note(call, stories.blocks(note))
                continue
            rule = rules[min(call.section, len(rules) - 1)]
            if section < 0 or (rule.restart == "eachSect" and call.section != section):
                number = rule.start - 1
            section = call.section
            if call.id in written:
                self._out.point_to_note(call, *written[call.id])
                continue
            number += not call.custom
            shown = self._view.lay_out(stories.blocks(note), counters)
            mark = None if call.custom else format_number(number, rule.format)
            written[call.id] = (mark, self._out.note(call, mark, shown))

    def _printed(self, sections: list[ET.Element], settings: ET.Element | None) -> set[str]:
        """Return the headers and footers that some page can show."""
        even = settings is not None and bool(is_on(settings.find("w_evenAndOddHeaders")))
        out: set[str] = set()
        current: dict[tuple[str, str], str] = {}  # A section without its own keeps the last one.
        for properties in sections:
            for reference in properties:
                link = self._links.get(reference.get("r_id", ""))
                if reference.tag in _REGIONS and link is not None and not link.external:
                    pages = reference.get("w_type", "default")
                    current[reference.tag, pages] = self._package.key(link.target)
            first = self._has_first_page(properties)
            shown = {"default": True, "first": first, "even": even}
            out.update(key for (_, pages), key in current.items() if shown.get(pages, True))
        return out

    def _has_first_page(self, properties: ET.Element) -> bool:
        """Return whether the first page of a section differs, before or after a tracked change."""
        now = bool(is_on(properties.find("w_titlePg")))
        change = properties.find("w_sectPrChange")
        if change is None or self._view.revisions == "final":
            return now
        before = bool(is_on(change.find("w_sectPr/w_titlePg")))
        return before if self._view.revisions == "original" else before or now

    def _regions(self, sections: list[ET.Element], settings: ET.Element | None) -> None:
        """Write each header and footer once, in the order in which sections use them."""
        printed = self._printed(sections, settings)
        seen: set[str] = set()
        counters = self._view.counters()
        for section, properties in enumerate(sections, 1):
            for reference in properties:
                kind = _REGIONS.get(reference.tag)
                link = self._links.get(reference.get("r_id", ""))
                if kind is None or link is None or link.external:
                    continue
                key = self._package.key(link.target)
                if key in seen:
                    continue
                seen.add(key)
                part = self._xml(link.target)
                if part is None:
                    continue
                stories = self._stories(link.target, part)
                shown = self._view.lay_out(stories.blocks(part), counters)
                if key not in printed:
                    text = printed_text(shown).strip()
                    if text:
                        self._out.unused_region(kind, text)
                elif not printed_text(shown).strip():
                    self._out.remember(shown, kind)
                else:
                    pages = reference.get("w_type", "default")
                    self._out.region(kind, shown, {"section": section, "pages": pages})

    def _comments(self) -> None:
        name = self._part_name("comments")
        part = self._xml(name) if name is not None else None
        if name is None or part is None:
            return
        stories = self._stories(name, part)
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
                self._report("word.unplaced_comments")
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
            shown = text[reference.start : min(reference.end, reference.start + 300)]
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
        return not (seen and (_ends_with(full, seen) or _ends_with(seen, own)))

    def _external_links(self) -> None:
        for start, end, where in self._out.links:
            address = where if isinstance(where, str) else None
            if isinstance(where, tuple):
                part, identifier, _ = where
                if part not in self._targets:
                    self._targets[part] = {r.id: r for r in self._package.relationships(part)}
                link = self._targets[part].get(identifier)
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


@dataclass(frozen=True, slots=True)
class NoteRules:
    """How a section numbers its notes."""

    format: str
    start: int = 1
    restart: str = "continuous"

    @classmethod
    def read(cls, kind: str, section: ET.Element | None, settings: ET.Element | None) -> NoteRules:
        """Read the rules of a section, which beat those of the settings."""
        found: dict[str, str] = {}
        for place in (settings, section):
            rules = place.find(f"w_{kind}Pr") if place is not None else None
            for rule in rules if rules is not None else ():
                found[rule.tag] = rule.get("w_val", "")
        return cls(
            found.get("w_numFmt") or ("decimal" if kind == "footnote" else "lowerRoman"),
            to_int(found.get("w_numStart")) or 1,
            found.get("w_numRestart", "continuous"),
        )


def _sections(root: ET.Element) -> list[ET.Element]:
    """Return the properties of each section, without those from before a tracked change."""
    old = {id(e) for change in root.iter("w_sectPrChange") for e in change.iter("w_sectPr")}
    return [section for section in root.iter("w_sectPr") if id(section) not in old]


def _bare(label: str) -> str:
    """Reduce a number to what two forms of it have in common."""
    return _INVISIBLE.sub("", _LONG_WORD.sub("", label)).rstrip(".:").lower()


def _ends_with(label: str, end: str) -> bool:
    """Return whether a number ends with another, as ``2.1(a)`` does with ``(a)``.

    Whole numbers count, so 12 does not end with 2.
    """
    if not end or not label.endswith(end):
        return False
    before = label[: -len(end)][-1:]
    return not (before.isalnum() and end[0].isalnum())


def _numbers(shown: list[Shown]) -> dict[tuple[str, int], str]:
    return {
        (line.source.part, line.source.index): line.number.text.strip()
        for line in _lines(shown)
        if line.number is not None
    }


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
