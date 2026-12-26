from __future__ import annotations

import io
import zipfile
from datetime import date
from decimal import Decimal, localcontext
from xml.etree import ElementTree

import pytest

from lexnext.portfolio.workbook import (
    Item,
    Link,
    Sheet,
    file_address,
    starts_like_formula,
    write_workbook,
)

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def page(*items: Item) -> tuple[ElementTree.Element, zipfile.ZipFile]:
    data = write_workbook([Sheet("One", [10], [items], filtered=False)])
    archive = zipfile.ZipFile(io.BytesIO(data))
    for name in archive.namelist():
        ElementTree.fromstring(archive.read(name))  # every part is sound XML
    return ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml")), archive


@pytest.mark.parametrize(
    "text",
    ["=1+1", "+1", "-1", "@SUM(A1)", "\t=1", " =1", '=HYPERLINK("http://x")', "|x", "\uff1d1"],
)
def test_text_that_looks_like_a_formula_stays_text(text: str) -> None:
    assert starts_like_formula(text)
    sheet, archive = page(Item(text))
    (cell,) = sheet.iterfind(".//m:c", NS)
    assert cell.get("t") == "inlineStr"
    assert cell.find("m:f", NS) is None
    styles = ElementTree.fromstring(archive.read("xl/styles.xml"))
    style = styles.findall("m:cellXfs/m:xf", NS)[int(cell.get("s", "0"))]
    assert style.get("quotePrefix") == "1"


def test_values_keep_their_types_and_long_numbers_their_digits() -> None:
    sheet, _ = page(
        Item(date(2026, 5, 1)),
        Item(Decimal("20000.50")),
        Item(Decimal("12345678901234567")),
        Item(date(1850, 1, 1)),
    )
    values = ["".join(cell.itertext()) for cell in sheet.iterfind(".//m:c", NS)]
    assert values == ["46143", "20000.50", "12,345,678,901,234,567", "1850-01-01"]


def test_the_precision_limit_uses_the_original_digits_even_under_a_short_decimal_context() -> None:
    with localcontext() as context:
        context.prec = 4
        sheet, _ = page(
            Item(Decimal("100000000000000000000000000001")),
            Item(Decimal("123456789012345.67")),
            Item(Decimal("123456789012345.000")),
        )
    cells = sheet.findall(".//m:c", NS)
    assert [cell.get("t") for cell in cells] == ["inlineStr", "inlineStr", None]
    assert "".join(cells[0].itertext()) == "100,000,000,000,000,000,000,000,000,001"
    assert "".join(cells[1].itertext()) == "123,456,789,012,345.67"
    assert "".join(cells[2].itertext()) == "123456789012345.000"


@pytest.mark.parametrize("number", ["1.2E+1000000", "1.234E-1000000"])
def test_extreme_exponents_stay_short_and_exact(number: str) -> None:
    sheet, _ = page(Item(Decimal(number)))
    (cell,) = sheet.iterfind(".//m:c", NS)
    assert cell.get("t") == "inlineStr"
    assert "".join(cell.itertext()) == number


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
def test_workbook_numbers_must_be_finite(number: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        page(Item(Decimal(number)))


def test_odd_characters_give_sound_xml() -> None:
    sheet, _ = page(Item("a\x00<b>&\ud800 _x000D_ " + "y" * 40_000))
    text = "".join(sheet.itertext())
    assert text.startswith("a\ufffd<b>&\ufffd _x005F_x000D_")
    assert len(text) < 32_800


def test_a_file_name_never_becomes_a_web_address() -> None:
    assert file_address("../a b/http:/é#1?.pdf") == "../a%20b/http%3A/%C3%A9%231%3F.pdf"
    _, archive = page(Item("x", link=Link(file_address("a&b.pdf"), outside=True, tip='say "x"')))
    assert b'Target="a%26b.pdf"' in archive.read("xl/worksheets/_rels/sheet1.xml.rels")


def test_equal_sheets_give_equal_bytes() -> None:
    sheet = Sheet("One", [10], [[Item("x")]])
    assert write_workbook([sheet]) == write_workbook([sheet])
