"""Writes small PDF files for the tests, with nothing but the standard library."""

from __future__ import annotations

from collections.abc import Sequence

# Widths of Helvetica at size 1000 are not needed: the tests place each line by hand.
_FONTS = {"F1": "Helvetica", "F2": "Helvetica-Bold", "F3": "Times-Roman"}


def text(x: float, y: float, words: str, *, size: float = 10, font: str = "F1") -> str:
    """Place one line. ``y`` counts down from the top of a 792 point page."""
    words = words.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    return f"BT /{font} {size} Tf 1 0 0 1 {x} {792 - y} Tm ({words}) Tj ET\n"


def rule(x0: float, y0: float, x1: float, y1: float) -> str:
    """Draw a thin line."""
    return f"0.5 w {x0} {792 - y0} m {x1} {792 - y1} l S\n"


def paragraph(x: float, y: float, *lines: str, size: float = 10, font: str = "F1") -> str:
    """Place lines 12 points apart."""
    return "".join(text(x, y + 12 * i, t, size=size, font=font) for i, t in enumerate(lines))


def pdf(
    *pages: str, rotate: int = 0, box: Sequence[int] = (0, 0, 612, 792), ascent: int | None = None
) -> bytes:
    """Return a PDF file with the given page contents.

    With ``ascent``, the fonts state that height, in thousandths of the font size.
    """
    about = (
        ""
        if ascent is None
        else f"/FirstChar 32 /LastChar 126 /Widths [{'500 ' * 95}] /FontDescriptor "
        f"<< /Type /FontDescriptor /FontName /Odd /Flags 32 /Ascent {ascent} /Descent -210 "
        f"/ItalicAngle 0 /StemV 80 /CapHeight 700 /FontBBox [-100 -210 1000 {ascent}] >> "
    )
    fonts = " ".join(f"/{k} {i + 3} 0 R" for i, k in enumerate(_FONTS))
    first = 3 + len(_FONTS)
    kids = " ".join(f"{first + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        *(
            f"<< /Type /Font /Subtype /{'TrueType' if about else 'Type1'} "
            f"/BaseFont /{'Odd' if about else name} {about}/Encoding /WinAnsiEncoding >>"
            for name in _FONTS.values()
        ),
    ]
    for i, page in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [{' '.join(map(str, box))}] "
            f"/Rotate {rotate} /Resources << /Font << {fonts} >> >> "
            f"/Contents {first + 2 * i + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(page.encode('cp1252'))} >>\nstream\n{page}\nendstream")
    out = b"%PDF-1.4\n"
    places = []
    for number, content in enumerate(objects, 1):
        places.append(len(out))
        out += f"{number} 0 obj\n{content}\nendobj\n".encode("cp1252")
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{p:010d} 00000 n \n".encode() for p in places)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF".encode()
    )
    return out
