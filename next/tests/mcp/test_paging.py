from __future__ import annotations

import pytest

from lexnext.mcp import Folders, Toolbox
from lexnext.mcp.show import BUDGET, plain, render_page


@pytest.mark.parametrize("source", [list, iter])
def test_render_only_as_far_as_the_budget(source):
    calls = []

    def render(number):
        calls.append(number)
        return {"number": number, "quote": "x" * (BUDGET // 2)}

    answer = render_page(source(range(20)), 10, 7, render)
    assert calls == [10, 11]
    assert answer["total"] == 20
    assert answer["next_offset"] == 11
    assert [item["number"] for item in answer["items"]] == [10]
    rest = render_page(source(range(20)), answer["next_offset"], 1, render)
    assert calls == [10, 11, 11]
    assert rest["next_offset"] == 12
    assert [item["number"] for item in rest["items"]] == [11]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_display_only_the_requested_facts(tmp_path, monkeypatch, newline):
    words = newline.join(f"{i}. Pay £{i + 100} in full." for i in range(20))
    (tmp_path / "fees.txt").write_bytes(words.encode("utf-8"))
    tools = Toolbox(Folders([tmp_path]), locale="en")
    calls = []
    original = Toolbox._fact

    def show(contract, fact):
        calls.append(fact.start)
        return original(contract, fact)

    monkeypatch.setattr(Toolbox, "_fact", staticmethod(show))
    answer = tools.get_facts("fees.txt", ["money"], offset=17, limit=2)
    assert calls == [words.index("£117"), words.index("£118")]
    assert answer["total"] == 20
    assert answer["next_offset"] == 19
    assert [row["quote"] for row in answer["items"]] == ["£117", "£118"]
    last = tools.get_facts("fees.txt", ["money"], offset=19, limit=2)
    assert "next_offset" not in last
    assert len(calls) == 3
    assert tools.get_facts("fees.txt", ["money"], offset=20)["items"] == []
    assert len(calls) == 3


def test_zero_is_a_value():
    data = {"type": "time", "hour": 0, "minute": 0, "seconds": 0.0, "unknown": False}
    assert plain({"time": data, "other": None}) == {
        "time": {"hour": 0, "minute": 0, "seconds": 0.0}
    }
