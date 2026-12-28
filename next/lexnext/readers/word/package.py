"""Opens the zip container of a Word file and parses its XML parts safely.

Word files come from strangers, so this module assumes the worst: sizes are checked while
unpacking, document type declarations are refused, and no path or address in the file is followed.
"""

from __future__ import annotations

import copy
import io
import os
import posixpath
import zipfile
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Final
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from xml.parsers import expat

from lexnext.readers.word.errors import WordReadError

type Source = str | os.PathLike[str] | bytes | bytearray | memoryview | BinaryIO

MAX_PART_BYTES: Final = 256 * 1024 * 1024
MAX_TOTAL_BYTES: Final = 512 * 1024 * 1024
MAX_TAGS: Final = 3_000_000
"""Tags in all parts together. Each costs far more memory than its bytes in the file, which can
be next to none: a million empty paragraphs pack into 10 KB."""
MAX_ATTRIBUTES: Final = 12_000_000
"""Attributes in all parts together."""
_METHODS: Final = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
"""The only ways to pack that Word uses. The others can unpack without a bound."""
_CHUNK: Final = 1 << 20
_OLE_MAGIC: Final = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_RELS: Final = "{http://schemas.openxmlformats.org/package/2006/relationships}"

# Transitional, strict and extension namespaces, all brought to one short prefix.
_PREFIXES: Final = {
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main": "w_",
    "http://purl.oclc.org/ooxml/wordprocessingml/main": "w_",
    "http://schemas.microsoft.com/office/word/2006/wordml": "w_",  # Text boxes of strict files.
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships": "r_",
    "http://purl.oclc.org/ooxml/officeDocument/relationships": "r_",
    "http://schemas.openxmlformats.org/officeDocument/2006/math": "m_",
    "http://purl.oclc.org/ooxml/officeDocument/math": "m_",
    "http://schemas.openxmlformats.org/markup-compatibility/2006": "mc_",
    "http://schemas.microsoft.com/office/word/2010/wordml": "w14_",
    "http://schemas.microsoft.com/office/word/2012/wordml": "w15_",
    "http://www.w3.org/XML/1998/namespace": "xml_",
    "urn:schemas-microsoft-com:vml": "v_",
}


@dataclass(frozen=True, slots=True)
class Relationship:
    """A link from one part of the file to another, or to an outside address."""

    id: str
    type: str
    """The last word of the relationship type, such as ``footnotes``."""
    target: str
    """A part name, or the address when ``external``."""
    external: bool


class Package:
    """The parts of an open Word file."""

    def __init__(self, source: Source) -> None:
        data = read_source(source)
        if data[:8] == _OLE_MAGIC:
            if "EncryptedPackage".encode("utf-16-le") in data:
                raise WordReadError("word.encrypted", "the file is protected by a password")
            raise WordReadError(
                "word.old_format", "this is the old .doc format; save it as .docx first"
            )
        try:
            self._zip = zipfile.ZipFile(io.BytesIO(data))
        except (zipfile.BadZipFile, ValueError, OSError, NotImplementedError) as error:
            raise WordReadError("word.not_a_zip", "the file is not a .docx file") from error
        self._names = {_part_key(info.filename): info for info in self._zip.infolist()}
        self._budget = MAX_TOTAL_BYTES
        self._tags = MAX_TAGS
        self._attributes = MAX_ATTRIBUTES
        self._links: dict[str, list[Relationship]] = {}
        self.has_damaged_links = False
        """Whether the links of some part could not be read, so that content may be missing."""
        self.main = self._find_main()

    def another_view(self) -> Package:
        """Share the archive while keeping the remaining read limits separate."""
        other = copy.copy(self)
        other._links = self._links.copy()
        return other

    def _find_main(self) -> str:
        for relationship in self.relationships(""):
            if relationship.type == "officeDocument" and self.has(relationship.target):
                return relationship.target
        if self.has("word/document.xml"):
            return "word/document.xml"
        raise WordReadError("word.no_document", "the file holds no Word document")

    @staticmethod
    def key(name: str) -> str:
        """Return the form of a part name that is the same for all its spellings."""
        return _part_key(name)

    def has(self, name: str) -> bool:
        """Return whether a part exists. Names are compared without regard to case."""
        return _part_key(name) in self._names

    def read(self, name: str) -> bytes:
        """Return the bytes of a part."""
        info = self._names.get(_part_key(name))
        if info is None:
            raise WordReadError("word.missing_part", "a part of the file is missing")
        if info.compress_type not in _METHODS:
            raise WordReadError("word.unreadable_zip", "the file uses zip features Word does not")
        limit = min(MAX_PART_BYTES, self._budget)
        pieces: list[bytes] = []
        size = 0
        try:
            with self._zip.open(info) as stream:
                while piece := stream.read(_CHUNK):
                    size += len(piece)
                    if size > limit:
                        raise WordReadError("word.too_large", "the file unpacks to too much data")
                    pieces.append(piece)
        except WordReadError:
            raise
        except (zipfile.BadZipFile, zlib.error, EOFError, OSError, ValueError) as error:
            raise WordReadError("word.damaged", "a part of the file is damaged") from error
        except (RuntimeError, NotImplementedError) as error:
            raise WordReadError(
                "word.unreadable_zip", "the file uses zip features Word does not"
            ) from error
        self._budget -= size
        return b"".join(pieces)

    def xml(self, name: str) -> ET.Element:
        """Parse a part. Tags and attributes get short prefixes such as ``w_``."""
        data = self.read(name)
        self._tags -= data.count(b"<")
        self._attributes -= data.count(b"=")
        if self._tags < 0 or self._attributes < 0:
            raise WordReadError("word.too_large", "the file holds too many elements")
        return parse_xml(data)

    def relationships(self, part: str) -> list[Relationship]:
        """Return the relationships of a part. The empty name means the whole file."""
        found = self._links.get(part)
        if found is None:
            try:
                found = self._read_links(part)
            except WordReadError as error:
                if not part or error.code in {"word.too_large", "word.doctype"}:
                    raise
                self.has_damaged_links = True
                found = []
            self._links[part] = found
        return found

    def _read_links(self, part: str) -> list[Relationship]:
        folder, base = posixpath.split(part)
        name = posixpath.join(folder, "_rels", base + ".rels")
        if not self.has(name):
            return []
        found: list[Relationship] = []
        for item in self.xml(name).iter(_RELS + "Relationship"):
            target = item.get("Target", "")
            external = item.get("TargetMode") == "External"
            if not external:
                joined = target if target.startswith("/") else posixpath.join("/", folder, target)
                target = posixpath.normpath(unquote(joined)).lstrip("/")
            kind = item.get("Type", "").rpartition("/")[2]
            found.append(Relationship(item.get("Id", ""), kind, target, external))
        return found


def parse_xml(data: bytes) -> ET.Element:
    """Parse XML that may be hostile."""
    _refuse_doctype(data)
    try:
        root = ET.fromstring(data)  # noqa: S314 - declarations were refused above
    except (ET.ParseError, ValueError, LookupError) as error:
        raise WordReadError("word.bad_xml", "a part of the file is not valid XML") from error
    _shorten_names(root)
    return root


class _RootReachedError(Exception):
    """Stops the first look at a part."""


def _refuse_doctype(data: bytes) -> None:
    """Refuse document type declarations. They can only stand before the first element."""
    parser = expat.ParserCreate()

    def doctype(*_: object) -> None:
        raise WordReadError("word.doctype", "the file declares its own XML entities")

    def start(*_: object) -> None:
        raise _RootReachedError

    parser.StartDoctypeDeclHandler = doctype
    parser.StartElementHandler = start
    try:
        parser.Parse(data, True)
    except _RootReachedError:
        return
    except WordReadError:
        raise
    except (expat.ExpatError, ValueError, LookupError) as error:
        raise WordReadError("word.bad_xml", "a part of the file is not valid XML") from error


def _shorten_names(root: ET.Element) -> None:
    short: dict[str, str] = {}

    def shorten(name: str) -> str:
        found = short.get(name)
        if found is None:
            found = name
            if name.startswith("{"):
                space, _, local = name[1:].partition("}")
                prefix = _PREFIXES.get(space)
                if prefix is not None:
                    found = prefix + local
            short[name] = found
        return found

    for element in root.iter():
        element.tag = shorten(element.tag)
        if element.attrib:
            element.attrib = {shorten(name): value for name, value in element.attrib.items()}


def _part_key(name: str) -> str:
    return name.replace("\\", "/").lstrip("/").lower()


def read_source(source: Source) -> bytes:
    """Return the bytes of the file."""
    if isinstance(source, bytes | bytearray | memoryview):
        return bytes(source)
    if isinstance(source, str | os.PathLike):
        with open(source, "rb") as stream:
            return stream.read()
    data = source.read()
    if not isinstance(data, bytes):
        raise TypeError("open the file in binary mode")
    return data
