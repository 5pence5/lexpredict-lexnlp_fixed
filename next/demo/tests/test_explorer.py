"""Tests for the samples, the page builder and the local server."""

from __future__ import annotations

import http.client
import importlib.util
import json
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

DEMO = Path(__file__).resolve().parents[1]


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, DEMO / f"{name}.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


@pytest.fixture
def server() -> Any:
    def engine(text: str) -> dict[str, Any]:
        if text == "fail":
            raise RuntimeError("secret clause")
        return {"schema": "extraction/1", "extractions": [], "relations": []}

    def comparer(old: str, new: str) -> dict[str, Any]:
        return {"changes": [old, new]}

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), explorer.make_handler([], engine, comparer))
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
