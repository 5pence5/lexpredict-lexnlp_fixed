# SPDX-License-Identifier: MIT
"""Fetch each source in sources.toml and turn it into the text we label.

CUAD text keeps its exact length, so CUAD's own lawyer-made labels still line up.
Only private contact details are covered. Everything else becomes one paragraph per block, a blank line between
blocks. Needs pandoc, pdftotext and LibreOffice for the formats they read.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import tomllib
import urllib.request
import xml.etree.ElementTree as ElementTree
from functools import cache
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
CUAD = "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json"
_MARKER = re.compile(
    r"\s*(?:\(?(?:\d{1,2}|[a-zA-Z]|[ivxIVX]{1,5})[.)]|\d{1,2}(?:\.\d{1,2})+\.?|[•\uf0b7\-–o])\s+\S|\s*“[^”]+” means"
)

# A long line with no closing punctuation, then a line that starts no new item: one paragraph.
_CUT = re.compile(r"(?<=[^\n]{60}[\w,’')])\n+(?=[^\n]*\S)(?!" + _MARKER.pattern + r")(?!“)")


def sources() -> dict[str, dict[str, Any]]:
    return tomllib.loads((HERE / "sources.toml").read_text(encoding="utf-8"))["contract"]


def download(url: str, cache_dir: Path) -> Path:
    path = cache_dir / re.sub(r"[^\w.-]", "_", url.split("//", 1)[1])[-180:]
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            path.write_bytes(reply.read())
    return path


def _run(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=120).stdout


@cache
def _cuad(cache_dir: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(download(CUAD, cache_dir).read_text())["data"]
    return {doc["title"].strip(): doc["paragraphs"][0] for doc in data}


def cuad_answers(title: str, cache_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """CUAD's human labels for one contract, by category."""
    return {qa["id"].rsplit("__", 1)[-1]: qa["answers"] for qa in _cuad(cache_dir)[title]["qas"]}


def _raw(source: dict[str, Any], cache_dir: Path) -> str:
    url = source["url"]
    if saved := source.get("saved"):  # typed or cut out by hand from a scan or a longer page
        return (HERE / "saved" / saved).read_text("utf-8")
    if source.get("govuk_page"):
        page = json.loads(download("https://www.gov.uk/api/content" + source["govuk_page"], cache_dir).read_text())
        html = cache_dir / (source["govuk_page"].rsplit("/", 1)[-1][:80] + ".body.html")
        html.write_text(page["details"]["body"])
        return _run("pandoc", "-f", "html", "-t", "plain", "--wrap=none", str(html))
    path = download(url, cache_dir)
    if start := source.get("cfr"):
        return cfr(path.read_text("utf-8"), start)
    kind = source.get("format") or url.lower().rsplit(".", 1)[-1]
    if kind in {"htm", "html"}:
        return _run("pandoc", "-f", "html", "-t", "plain", "--wrap=none", str(path))
    if kind == "pdf":
        return unwrap(drop(_run("pdftotext", "-layout", str(path), "-"), source))
    with tempfile.TemporaryDirectory() as out:
        _run(
            "soffice",
            f"-env:UserInstallation=file://{out}/profile",
            "--headless",
            "--convert-to",
            "txt:Text (encoded):UTF8",
            "--outdir",
            out,
            str(path),
        )
        return next(Path(out).glob("*.txt")).read_text("utf-8-sig")


def cfr(xml: str, start: str) -> str:
    """The part of a Code of Federal Regulations file that opens with one heading."""
    root = ElementTree.fromstring(xml)
    parts = [e for e in root.iter() if e.tag in {"APPENDIX", "EXTRACT", "SECTION"} and start in " ".join(e.itertext())]
    smallest = min(parts, key=lambda e: len("".join(e.itertext())))
    return "\n".join(
        " ".join("".join(e.itertext()).split()) for e in smallest.iter() if e.tag in {"SUBJECT", "HD", "P", "FP"}
    )


def drop(text: str, source: dict[str, Any]) -> str:
    """Take out page headers, footers and link text named in sources.toml."""
    for pattern in source.get("drop", []):
        text = re.sub(pattern, "", text, flags=re.MULTILINE)
    return text


def unwrap(text: str) -> str:
    """Join the lines a PDF broke, keeping numbered items apart."""
    out: list[str] = []
    joining = False
    for line in text.replace("\f", "\n").split("\n"):
        if not line.strip():
            joining = False
        elif joining and not _MARKER.match(line):
            out[-1] += " " + line.strip()
        else:
            out.append(line.strip())
            joining = True
    text = "\n".join(out)
    return _CUT.sub(" ", text)


def clean(text: str, source: dict[str, Any]) -> str:
    text = drop(text.replace("\r\n", "\n").replace("\xa0", " "), source)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    lines = [line for line in lines if re.search(r"\w", line)]
    text = "\n\n".join(lines)
    text = re.sub(r"([a-z,])\n\n(?=[a-z]{2,}[ ,])", r"\1 ", text)  # a sentence cut by a page end
    if start := source.get("start"):
        text = text[text.index(start) :]
    if stop := source.get("stop"):
        text = text[: text.rindex(stop)]
    return text.strip() + "\n"


def mask(text: str, source: dict[str, Any]) -> str:
    """Cover private contact details with as many X's, so no position moves."""
    for start, end in source.get("mask", []):
        text = text[:start] + re.sub(r"\S", "X", text[start:end]) + text[end:]
    return text


def make(source: dict[str, Any], cache_dir: Path) -> str:
    if title := source.get("cuad"):
        return mask(_cuad(cache_dir)[title]["context"], source)
    return mask(clean(_raw(source, cache_dir), source), source)
