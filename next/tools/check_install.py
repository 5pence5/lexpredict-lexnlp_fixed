"""Uses an installed copy the way the quick start tells a newcomer to.

Run it with the Python that the package was installed into, from any other folder:
``python check_install.py path/to/supply-agreement.txt``. It fails if the source folder
is what gets imported, because then the installation is not what was tested.
"""

from __future__ import annotations

import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import lexnext

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CONTENT_TYPES = (
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
    'officedocument.wordprocessingml.document.main+xml"/></Types>'
)
RELATIONS = (
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="r1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
    'relationships/officeDocument" Target="word/document.xml"/></Relationships>'
)


def write_docx(text: str, path: Path) -> None:
    """Write the text as a small Word file, one paragraph for each line."""
    paragraphs = "".join(
        f"<w:p><w:r><w:t>{escape(line)}</w:t></w:r></w:p>" for line in text.splitlines() if line
    )
    with zipfile.ZipFile(path, "w") as package:
        package.writestr("[Content_Types].xml", CONTENT_TYPES)
        package.writestr("_rels/.rels", RELATIONS)
        package.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{W}"><w:body>{paragraphs}</w:body></w:document>',
        )


def write_pdf(lines: list[str], path: Path) -> None:
    """Write a one-page PDF file with a line of plain English for each item."""
    shown = " ".join(f"({line}) Tj T*" for line in lines)
    stream = f"BT /F1 11 Tf 14 TL 72 750 Td {shown} ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = bytearray(b"%PDF-1.4\n")
    places = []
    for number, item in enumerate(objects, 1):
        places.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, item)
    start = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % place for place in places)
    data += b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start
    path.write_bytes(data)


def run(*arguments: str | Path) -> str:
    """Run the installed command, and return what it shows."""
    scripts = Path(sysconfig.get_path("scripts"))
    command = scripts / ("lexnext.exe" if sys.platform == "win32" else "lexnext")
    done = subprocess.run([command, *arguments], capture_output=True, check=False)
    shown = done.stdout.decode("utf-8")
    if done.returncode:
        raise SystemExit(f"{arguments}: status {done.returncode}\n{shown}\n{done.stderr.decode()}")
    return shown


def expect(shown: str, *wanted: str) -> None:
    """Stop unless every one of these is there."""
    for words in wanted:
        if words not in shown:
            raise SystemExit(f"{words!r} is missing from:\n{shown}")


def main() -> None:
    """Read the example as text, Word and PDF, alone and as a folder."""
    if Path(lexnext.__file__).is_relative_to(Path(__file__).resolve().parents[1] / "lexnext"):
        raise SystemExit("this is the source folder, not an installed copy")
    example = Path(sys.argv[1]).resolve()
    text = example.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as name:
        # A space and an accent, as in many real folders.
        folder = Path(name) / "Verträge 2027"
        folder.mkdir()
        write_docx(text, folder / "agreement.docx")
        write_pdf(
            ["1. The Buyer shall pay the Supplier 500 euros within 30 days of the invoice."],
            folder / "letter.pdf",
        )
        (folder / "agreement.txt").write_text(text, encoding="utf-8")
        for file in ("agreement.txt", "agreement.docx"):
            expect(
                run(folder / file, "--locale", "en-GB", "--format", "summary"),
                "Harbour Mills Limited (Supplier)",
                "£12,500 per month",
                "Clause 7.4 does not exist",
            )
        expect(run(folder / "letter.pdf", "-f", "summary"), "The Buyer shall pay", "500 euros")
        table = Path(name) / "out.csv"
        run(folder, "--format", "csv", "-o", table)  # several processes
        expect(table.read_text(encoding="utf-8-sig"), "agreement.docx", "letter.pdf", "£12,500")
    print(f"works on {sys.platform}, Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
