# SPDX-License-Identifier: MIT
"""Writes a version as a Word file with the amendments as tracked changes."""

from __future__ import annotations

import io
import re
import zipfile
from xml.sax.saxutils import escape, quoteattr

from .history import AppliedChange, OpenPoint, Version
from .marked import mark
from .render import summary, title_of

_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml"
_NOT_XML = re.compile(r"[^\t\n\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_STAMP = (1980, 1, 1, 0, 0, 0)  # the same version gives the same bytes


def _clean(text: str) -> str:
    return _NOT_XML.sub(" ", text)


def _run(text: str, *, removed: bool = False) -> str:
    tag = "w:delText" if removed else "w:t"
    pieces = text.split("\t")
    inner = "<w:tab/>".join(f'<{tag} xml:space="preserve">{escape(p)}</{tag}>' for p in pieces)
    return f"<w:r>{inner}</w:r>"


class _Writer:
    def __init__(self) -> None:
        self.paragraphs: list[str] = []
        self.current: list[str] = []
        self.comments: list[str] = []
        self.number = 0

    def _by(self, change: AppliedChange) -> str:
        self.number += 1
        date = f' w:date="{change.effective}T00:00:00Z"' if change.effective else ""
        return f'w:id="{self.number}" w:author={quoteattr(_clean(change.amendment))}{date}'

    def end_paragraph(self, tracked: str = "") -> None:
        mark_change = f"<w:pPr><w:rPr>{tracked}</w:rPr></w:pPr>" if tracked else ""
        self.paragraphs.append(f"<w:p>{mark_change}{''.join(self.current)}</w:p>")
        self.current = []

    def add(self, text: str, kind: str, change: AppliedChange | None) -> None:
        lines = _clean(text.replace("\r\n", "\n")).split("\n")
        for n, line in enumerate(lines):
            if n:
                tracked = ""
                if change is not None:
                    tag = "w:ins" if kind == "added" else "w:del"
                    tracked = f"<{tag} {self._by(change)}/>"
                self.end_paragraph(tracked)
            if not line:
                continue
            if change is None:
                self.current.append(_run(line))
            elif kind == "added":
                self.current.append(f"<w:ins {self._by(change)}>{_run(line)}</w:ins>")
            else:
                self.current.append(f"<w:del {self._by(change)}>{_run(line, removed=True)}</w:del>")

    def comment(self, p: OpenPoint) -> None:
        number = len(self.comments)
        said = [f"May not be current. {p.reason}.", " ".join(p.instruction.text.split())[:1500]]
        body = "".join(f"<w:p>{_run(_clean(line))}</w:p>" for line in said)
        author = quoteattr(_clean(p.amendment))
        self.comments.append(f'<w:comment w:id="{number}" w:author={author}>{body}</w:comment>')
        self.current.append(f'<w:r><w:commentReference w:id="{number}"/></w:r>')


def to_docx(version: Version) -> bytes:
    """Return a Word file: each amendment is the author of its changes, doubts are comments.

    Accepting every change gives the wording in force. Only the text is kept, not the
    layout of the original file.
    """
    writer = _Writer()
    for line in (title_of(version), summary(version), *version.warnings, ""):
        writer.add(line, "same", None)
        writer.end_paragraph()
    for run, points in mark(version).runs:
        for p in points:
            writer.comment(p)
        writer.add(run.text, run.kind, run.change)
    writer.end_paragraph()
    body = "".join(writer.paragraphs)
    parts = {
        "[Content_Types].xml": f'<Types xmlns="{_PACKAGE}/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/word/document.xml" ContentType="{_MAIN}.document.main+xml"/>'
        f'<Override PartName="/word/comments.xml" ContentType="{_MAIN}.comments+xml"/></Types>',
        "_rels/.rels": f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="rId1" '
        f'Type="{_OFFICE}/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/_rels/document.xml.rels": f'<Relationships xmlns="{_PACKAGE}/relationships">'
        f'<Relationship Id="rId1" Type="{_OFFICE}/comments" Target="comments.xml"/>'
        "</Relationships>",
        "word/document.xml": f"<w:document {_W}><w:body>{body}</w:body></w:document>",
        "word/comments.xml": f"<w:comments {_W}>{''.join(writer.comments)}</w:comments>",
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as file:
        for name, content in parts.items():
            info = zipfile.ZipInfo(name, _STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            file.writestr(info, _HEAD + content)
    return out.getvalue()
