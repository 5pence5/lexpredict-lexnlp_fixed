"""Tests for the samples, the page builder and the local server."""

from __future__ import annotations

import base64
import datetime
import http.client
import importlib.util
import json
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

DEMO = Path(__file__).resolve().parents[1]


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, DEMO / f"{name}.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


reading = load("reading")
dates = load("dates")
worth = load("worth")
explorer = load("explorer")
build_samples = load("build_samples")


def test_results_are_up_to_date() -> None:
    done = subprocess.run(
        [sys.executable, str(DEMO / "build_samples.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("sample", explorer.load_samples(), ids=lambda s: s["key"])
def test_every_fact_quotes_the_text(sample: dict[str, Any]) -> None:
    ids = set()
    for fact in sample["result"]["extractions"]:
        assert sample["text"][fact["start"] : fact["end"]] == fact["text"]
        ids.add(fact["id"])
    assert len(ids) == len(sample["result"]["extractions"])
    for link in sample["result"]["relations"]:
        assert {link["source_id"], link["target_id"]} <= ids


@pytest.mark.parametrize("sample", explorer.load_samples(), ids=lambda s: s["key"])
def test_samples_say_so_and_hold_no_contact_details(sample: dict[str, Any]) -> None:
    assert "Sample written by Claude" in sample["result"]["sample"]["note"]
    for words in (sample["text"], json.dumps(sample["result"]), json.dumps(sample["live"])):
        assert not re.search(r"\w@\w|\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b", words)
        assert not re.search(r"/s/ (?!\[)|Name: +(?!\[|Name:|\s)\w", words)


def test_an_ambiguous_quote_stops_the_build() -> None:
    with pytest.raises(build_samples.SampleError, match="more than once"):
        build_samples.locate("pay and pay", {"quote": "pay"}, "x")
    assert build_samples.locate("pay and pay", {"quote": "pay", "within": "and pay"}, "x") == (
        8,
        11,
    )


def test_the_page_is_self_contained() -> None:
    page = explorer.build_page()
    assert "{{" not in re.sub(r'<script type="application/json".*?</script>', "", page, flags=re.S)
    assert not re.search(r'(?:src|href)=["\']?https?:|@import|url\(', page)


class BadFileError(ValueError):
    code = "bad"
    message = "it has a password"


def fake_reader(data: bytes) -> Any:
    if data == b"locked":
        raise BadFileError
    if data == b"broken":
        raise RuntimeError("secret clause")
    marks = [SimpleNamespace(kind="revision.insert"), SimpleNamespace(kind="comment")]
    issues = [SimpleNamespace(message="a list is odd")]
    return SimpleNamespace(text=data.decode(), annotations=marks, issues=issues)


@pytest.fixture
def server() -> Any:
    def engine(text: str) -> dict[str, Any]:
        if text == "fail":
            raise RuntimeError("secret clause")
        return {"schema": "extraction/1", "extractions": [], "relations": []}

    def comparer(old: str, new: str) -> dict[str, Any]:
        return {"changes": [old, new]}

    library = reading.Library()
    library.readers = {".docx": fake_reader}
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0), explorer.make_handler([], engine, comparer, library)
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()
    httpd.server_close()


def ask(
    port: int, method: str, path: str, body: str | None = None, **headers: str
) -> tuple[int, str]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
    reply = connection.getresponse()
    return reply.status, reply.read().decode()


def test_the_server_runs_the_extractor(server: int) -> None:
    status, body = ask(
        server, "POST", "/api/extract", json.dumps({"text": "a"}), Content_Type="application/json"
    )
    assert (status, json.loads(body)["schema"]) == (200, "extraction/1")
    assert ask(server, "GET", "/")[0] == 200


def test_the_server_compares_two_versions(server: int) -> None:
    body = json.dumps({"old": "a", "new": "b"})
    headers = {"Content-Type": "application/json"}
    status, reply = ask(server, "POST", "/api/compare", body, **headers)
    assert (status, json.loads(reply)["changes"]) == (200, ["a", "b"])
    assert ask(server, "POST", "/api/compare", json.dumps({"old": "a"}), **headers)[0] == 400
    assert json.loads(ask(server, "GET", "/api/status")[1])["compare"] is True


def test_the_server_reads_files_and_says_what_is_not_in_the_text(server: int) -> None:
    def read(name: str, data: bytes) -> tuple[int, dict[str, Any]]:
        body = json.dumps({"name": name, "data": base64.b64encode(data).decode()})
        status, reply = ask(server, "POST", "/api/read", body, Content_Type="application/json")
        return status, json.loads(reply)

    status, found = read("Deal.DOCX", b"One\nTwo")
    assert (status, found["text"], found["lines"]) == (200, "One\nTwo", True)
    assert [n.split(":")[0] for n in found["notes"]] == [
        "Tracked changes",
        "Comments left out of the text",
        "A list is odd.",
    ]
    assert read("a.docx", b"locked") == (
        422,
        {"error": "This file was not read: it has a password."},
    )
    status, found = read("a.docx", b"broken")
    assert status == 422
    assert "secret" not in found["error"]
    assert read("a.pdf", b"x")[0] == 422


def test_doubtful_words_of_a_scan_and_time_limits_reach_the_reader() -> None:
    given: dict[str, Any] = {}

    def read_pdf(data: bytes, limits: Any = None) -> Any:
        given["limits"] = limits
        if data == b"slow":
            raise PdfReadError("pdf.too_slow")
        marks = [
            SimpleNamespace(kind="reading.doubtful", start=4, end=7),
            SimpleNamespace(kind="comment", start=0, end=3),
        ]
        return SimpleNamespace(text=data.decode(), annotations=marks, issues=[])

    module = SimpleNamespace(Limits=dict)
    library = reading.Library()
    library.missing = {}
    library.readers = {".pdf": reading.with_limits(read_pdf, module)}
    assert library.open("a.pdf", b"One Two")["doubtful"] == [[4, 7]]
    assert given["limits"] == reading.LIMITS
    with pytest.raises(reading.ReadError, match="took too long"):
        library.open("a.pdf", b"slow")
    assert reading.with_limits(read_pdf, SimpleNamespace()) is read_pdf


def test_the_extractor_gets_the_whole_document() -> None:
    library = reading.Library()
    library.readers = {".docx": fake_reader}
    library.open("a.docx", b"One")
    kind = library.whole(lambda *given: [type(g).__name__ for g in given])
    assert kind("One", "Two") == ["SimpleNamespace", "str"]


class PdfReadError(ValueError):
    """Stands in for the PDF reader's error, which is known by its code."""

    def __init__(self, code: str) -> None:
        super().__init__("secret clause")
        self.code = code


def test_pdf_files_get_page_numbers_and_plain_errors() -> None:
    def read_pdf(data: bytes) -> Any:
        if data in (b"locked", b"bad"):
            raise PdfReadError("pdf.password" if data == b"locked" else "pdf.damaged")
        origins = [
            SimpleNamespace(start=start, attributes=(("page", page),))
            for start, page in ((0, 1), (2, 1), (4, 2))
        ]
        issues = [SimpleNamespace(message="page 1 is a scan")]
        return SimpleNamespace(text=data.decode(), annotations=[], issues=issues, origins=origins)

    library = reading.Library()
    library.readers = {".pdf": read_pdf}
    library.missing = {}
    assert library.open("a.pdf", b"One\nTwo")["pages"] == [[0, 1], [4, 2]]
    for data, expected in ((b"locked", "needs a password"), (b"bad", "damaged"), (b" ", "a scan")):
        with pytest.raises(reading.ReadError, match=expected) as caught:
            library.open("a.pdf", data)
        assert "secret" not in str(caught.value)
    library.missing = {".pdf": "pypdfium2"}
    with pytest.raises(reading.ReadError, match="pip install pypdfium2"):
        library.open("a.pdf", b"One")


def test_due_dates_keep_their_doubts_and_the_next_repeat() -> None:
    def entry(start: int, day: str | None, doubts: tuple[str, ...] = (), **more: Any) -> Any:
        due = day and SimpleNamespace(date=datetime.date.fromisoformat(day), doubts=doubts)
        fields = {"start": start, "end": start + 1, "trigger": "receipt", "meaning": "latest"}
        certain = bool(due) and not doubts
        return SimpleNamespace(
            **fields, due=due, certain=certain, **{"missing": None, "missing_code": None, **more}
        )

    entries = [
        entry(0, "2026-03-01", ("a holiday is not known",)),
        entry(1, None, missing="no date", missing_code="event_date"),
        entry(2, "2026-01-30"),
        entry(2, "2026-02-28"),
        entry(2, "2026-03-30"),
    ]
    doubtful, waiting, repeated = dates.as_rows(entries, "2026-02-01")
    assert (doubtful["certain"], doubtful["doubts"]) == (False, ["a holiday is not known"])
    assert (waiting["date"], waiting["needs_event"]) == (None, True)
    assert (repeated["date"], repeated["repeats"]) == ("2026-02-28", True)


@pytest.mark.parametrize(("fields", "usable"), [("due", False), ("certain missing_code", True)])
def test_an_older_core_leaves_the_dates_to_the_page(
    monkeypatch: pytest.MonkeyPatch, fields: str, usable: bool
) -> None:
    entry = type("TimelineEntry", (), {"__annotations__": dict.fromkeys(fields.split(), str)})
    module = SimpleNamespace(TimelineEntry=entry, timeline=lambda *_, **__: ())
    monkeypatch.setattr(dates.importlib, "import_module", lambda _: module)
    assert (dates.core_timeline() is not None) is usable


def test_a_review_is_added_to_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    result = SimpleNamespace(to_dict=lambda: {"extractions": []})
    found = {"points": [{"group": "gap"}], "doubtful": []}
    module = SimpleNamespace(
        GROUPS={"gap": "Gaps"}, review=lambda _: SimpleNamespace(to_dict=lambda: found)
    )
    monkeypatch.setattr(worth.importlib, "import_module", lambda _: module)
    reviewer = worth.core_review()
    assert reviewer
    added = worth.with_review(lambda _: result, reviewer)("text")
    assert added["extractions"] == []
    assert added["review"]["points"] == [{"group": "gap", "group_title": "Gaps"}]


def test_a_review_that_fails_keeps_the_facts() -> None:
    def broken(_: Any) -> dict[str, Any]:
        raise ValueError("secret words of the contract")

    result = SimpleNamespace(to_dict=lambda: {"extractions": [1]})
    added = worth.with_review(lambda _: result, broken)("text")
    assert added == {"extractions": [1], "review": {"failed": "ValueError"}}


def test_a_core_without_a_review_adds_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(worth.importlib, "import_module", missing)
    assert worth.core_review() is None


def test_recorded_reviews_quote_the_text() -> None:
    for sample in explorer.load_samples():
        review = sample["live"]["review"]
        for point in (*review["points"], *review["doubtful"]):
            for quote in point["quotes"]:
                assert sample["text"][quote["start"] : quote["end"]] == quote["text"]


def test_the_server_works_out_dates() -> None:
    def timeline(*given: str) -> dict[str, Any]:
        return {"timeline": list(given)}

    handler = explorer.make_handler([], None, timeline=timeline)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        body = json.dumps({"text": "a", "events": "{}", "start": "2026-01-01"})
        status, reply = ask(
            httpd.server_port, "POST", "/api/dates", body, Content_Type="application/json"
        )
        assert (status, json.loads(reply)["timeline"]) == (200, ["a", "{}", "2026-01-01"])
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_recorded_comparison_matches_both_versions() -> None:
    found = [s for s in explorer.load_samples() if s["compare"]]
    assert found
    for sample in found:
        newer = sample["compare"]
        assert "changes that Claude made" in newer["about"]
        for change in newer["result"]["changes"]:
            for side, text in ((change["old"], sample["text"]), (change["new"], newer["text"])):
                if side["start"] is not None:
                    assert text[side["start"] : side["end"]] == side["text"]


def test_the_server_refuses_other_sites(server: int) -> None:
    assert ask(server, "GET", "/api/status", Host="evil.example")[0] == 403
    assert ask(server, "POST", "/api/extract", '{"text": "a"}', Content_Type="text/plain")[0] == 403


def test_an_extractor_failure_does_not_repeat_contract_text(server: int) -> None:
    status, body = ask(
        server, "POST", "/api/extract", '{"text": "fail"}', Content_Type="application/json"
    )
    assert status == 500
    assert "secret" not in body


@pytest.mark.parametrize("sample", explorer.load_samples(), ids=lambda s: s["key"])
def test_real_output_is_kept_apart_from_the_sample(sample: dict[str, Any]) -> None:
    live = sample["live"]
    assert "sample" not in live
    assert live["run"]["source"]
    for fact in live["extractions"]:
        assert sample["text"][fact["start"] : fact["end"]] == fact["text"]
        assert not fact["provenance"]["extractor_id"].startswith("sample.")


def test_the_page_can_load_nothing_from_elsewhere_and_not_be_framed(server: int) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    connection.request("GET", "/")
    policy = connection.getresponse().headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy


@pytest.mark.parametrize(
    ("body", "length", "status"),
    [('{"text":' + "[" * 200_000, None, 400), ("", "\u00b2", 413), ("", "-1", 413)],
)
def test_odd_requests_get_an_answer(server: int, body: str, length: str | None, status: int) -> None:
    more = {"Content-Length": length} if length else {}
    found = ask(server, "POST", "/api/extract", body, Content_Type="application/json", **more)
    assert found[0] == status
