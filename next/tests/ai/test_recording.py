"""Recording replies and playing them back."""

from __future__ import annotations

import json
import threading

import pytest

from lexnext.ai import Asker, Model, ModelError, Recorder, Replay, Reply, Request
from tests.ai.fakes import Fake, points

TEXT = "The fee is $5 per year."
ODD = 'lone \ud800 pair \ud83d\ude00 😀 \u2028 \x85 \r\n "é" \x00'


def request(document: str) -> Request:
    return Request("s", document, "t", {"type": "object"}, 10)


def test_a_recording_gives_the_same_answer(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    recorder = Recorder(Fake(points(("The fee is $5 per year.", TEXT))), path)
    first = Asker(recorder).ask(TEXT, "What is the fee?")
    again = Asker(Replay(path)).ask(TEXT, "What is the fee?")
    assert first
    assert again.statements == first.statements
    assert [c.request_sha256 for c in again.calls] == [c.request_sha256 for c in first.calls]


def test_replay_still_refuses_an_answer_that_drops_the_unit(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    recorder = Recorder(Fake(points(("The fee is $5.", TEXT))), path)
    first = Asker(recorder).ask(TEXT, "What is the fee?")
    again = Asker(Replay(path)).ask(TEXT, "What is the fee?")
    assert first.status == "withheld"
    assert again.status == first.status
    assert not again.statements


def test_every_character_and_number_comes_back(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    replies = [Reply(ODD, "m", "length", 5, None), Reply("", "m", "refusal")]
    waiting = iter(replies)
    recorder = Recorder(Fake(lambda _: next(waiting)), path)
    asked = [request(ODD), request("other")]
    assert [recorder.generate(r) for r in asked] == replies
    replay = Replay(path)
    assert [replay.generate(r) for r in asked] == replies


def test_requests_are_stored_only_as_hashes(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    Recorder(Fake("reply"), path).generate(request("Zanzibar"))
    assert "Zanzibar" not in path.read_text(encoding="utf-8")
    assert (
        json.loads(path.read_text(encoding="utf-8"))["request"] == request("Zanzibar").fingerprint
    )


def test_something_not_recorded_is_an_error(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ModelError, match="not_recorded") as caught:
        Replay(path).generate(request("Zanzibar"))
    assert caught.value.fatal
    assert "Zanzibar" not in str(caught.value)


def test_a_failure_is_not_recorded(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    with pytest.raises(ModelError):
        Recorder(Fake(ModelError("timeout", "slow")), path).generate(request("a"))
    assert not path.exists()


def test_threads_do_not_mix_lines(tmp_path) -> None:
    path = tmp_path / "replies.jsonl"
    recorder = Recorder(Fake(lambda r: r.document * 5000), path)
    threads = [
        threading.Thread(target=recorder.generate, args=(request(letter),)) for letter in "abcdefgh"
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    replay = Replay(path)
    for letter in "abcdefgh":
        assert replay.generate(request(letter)).text == letter * 5000


def test_a_recorder_goes_where_its_model_goes(tmp_path) -> None:
    fake = Fake("x", allow_send_to="api.example.com", name="n", context_tokens=9000)
    recorder = Recorder(fake, tmp_path / "r")
    assert isinstance(recorder, Model)
    assert recorder.destination is fake.destination
    assert (recorder.name, recorder.allow_send_to, recorder.context_tokens) == (
        "n",
        "api.example.com",
        9000,
    )


@pytest.mark.parametrize("field", ["system", "document", "task", "schema", "max_output_tokens"])
def test_a_fingerprint_covers_everything_sent(field: str) -> None:
    base = {"system": "s", "document": "d", "task": "t", "schema": {}, "max_output_tokens": 1}
    changed = {**base, field: {"a": 1} if field == "schema" else base[field] * 2}  # type: ignore[operator]
    assert Request(**base).fingerprint != Request(**changed).fingerprint  # type: ignore[arg-type]
