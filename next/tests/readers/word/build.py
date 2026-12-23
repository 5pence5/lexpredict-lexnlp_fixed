"""Builds small Word files from plain XML, so that every test shows what is in its file."""

from __future__ import annotations

import io
import zipfile
from xml.sax.saxutils import escape

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
SPACES = (
    f'{W} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
    'xmlns:w15="http://schemas.microsoft.com/office/word/2012/wordml" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"'
)
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"
WHO = 'w:id="9" w:author="Ann" w:date="2026-01-02T03:04:05Z"'


def run(text: str, look: str = "") -> str:
    """A run of text with optional character properties."""
    properties = f"<w:rPr>{look}</w:rPr>" if look else ""
    return f'<w:r>{properties}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def para(
    content: str = "",
    *,
    num: int | None = None,
    level: int | None = None,
    style: str | None = None,
    extra: str = "",
    mark: str = "",
) -> str:
    """A paragraph. Plain text becomes a run, and XML is taken as it is."""
    if content and not content.startswith("<"):
        content = run(content)
    parts = f'<w:pStyle w:val="{style}"/>' if style else ""
    if num is not None or level is not None:
        inner = "" if level is None else f'<w:ilvl w:val="{level}"/>'
        inner += "" if num is None else f'<w:numId w:val="{num}"/>'
        parts += f"<w:numPr>{inner}</w:numPr>"
    parts += extra
    if mark:
        parts += f"<w:rPr>{mark}</w:rPr>"
    return f"<w:p><w:pPr>{parts}</w:pPr>{content}</w:p>"


def lvl(
    index: int,
    text: str,
    fmt: str = "decimal",
    *,
    start: int | None = 1,
    extra: str = "",
    left: int | None = None,
) -> str:
    """A level of a list."""
    begin = "" if start is None else f'<w:start w:val="{start}"/>'
    left = 720 * (index + 1) if left is None else left
    indent = f'<w:pPr><w:ind w:left="{left}" w:hanging="720"/></w:pPr>'
    return (
        f'<w:lvl w:ilvl="{index}">{begin}<w:numFmt w:val="{fmt}"/>{extra}'
        f'<w:lvlText w:val="{text}"/>{indent}</w:lvl>'
    )


def abstract(identifier: int, *levels: str, extra: str = "") -> str:
    """A list definition."""
    return f'<w:abstractNum w:abstractNumId="{identifier}">{extra}{"".join(levels)}</w:abstractNum>'


def num(identifier: int, target: int, **starts: int) -> str:
    """A list, with start overrides given as ``l0=1, l1=5``."""
    overrides = "".join(
        f'<w:lvlOverride w:ilvl="{name[1:]}"><w:startOverride w:val="{value}"/></w:lvlOverride>'
        for name, value in starts.items()
    )
    return f'<w:num w:numId="{identifier}"><w:abstractNumId w:val="{target}"/>{overrides}</w:num>'


LEGAL = abstract(0, lvl(0, "%1."), lvl(1, "%1.%2"), lvl(2, "(%3)", "lowerLetter"),
                 lvl(3, "(%4)", "lowerRoman")) + num(1, 0)  # fmt: skip
"""Clauses numbered 1. / 1.1 / (a) / (i)."""


def table(*rows: list[str]) -> str:
    """A table of cells. Plain text becomes a paragraph."""
    out = "<w:tbl>"
    for row in rows:
        cells = (c if c.startswith("<") else para(c) for c in row)
        out += "<w:tr>" + "".join(f"<w:tc>{cell}</w:tc>" for cell in cells) + "</w:tr>"
    return out + "</w:tbl>"


def field(code: str, result: str = "") -> str:
    """A complex field."""
    shown = f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>{run(result)}' if result else ""
    return (
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve"> {escape(code)} </w:instrText></w:r>{shown}'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )


def bookmark(name: str) -> str:
    """An empty bookmark."""
    return f'<w:bookmarkStart w:id="1" w:name="{name}"/><w:bookmarkEnd w:id="1"/>'


def inserted(content: str) -> str:
    """Tracked insertion of runs."""
    return f"<w:ins {WHO}>{content}</w:ins>"


def deleted(text: str) -> str:
    """Tracked deletion of text."""
    return f'<w:del {WHO}><w:r><w:delText xml:space="preserve">{text}</w:delText></w:r></w:del>'


def docx(
    *body: str,
    numbering: str = "",
    styles: str = "",
    parts: dict[str, tuple[str, str]] | None = None,
    raw: dict[str, bytes] | None = None,
) -> bytes:
    """A Word file. ``parts`` maps a part name to its relationship type and its XML."""
    found = dict(parts or {})
    if numbering:
        found["numbering.xml"] = ("numbering", f"<w:numbering {SPACES}>{numbering}</w:numbering>")
    if styles:
        found["styles.xml"] = ("styles", f"<w:styles {SPACES}>{styles}</w:styles>")
    links = "".join(
        f'<Relationship Id="r{i}" Type="{_REL}/{kind}" Target="{name}"/>'
        for i, (name, (kind, _)) in enumerate(found.items())
    )
    links = f'<Relationships xmlns="{_PACKAGE}">{links}</Relationships>'
    document = f"<w:document {SPACES}><w:body>{''.join(body)}</w:body></w:document>"
    files: dict[str, str | bytes] = {
        "_rels/.rels": f'<Relationships xmlns="{_PACKAGE}"><Relationship Id="a" '
        f'Type="{_REL}/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/document.xml": document,
        "word/_rels/document.xml.rels": links,
    }
    files |= {f"word/{name}": xml for name, (_, xml) in found.items()}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in (files | dict(raw or {})).items():
            archive.writestr(name, data)
    return stream.getvalue()
