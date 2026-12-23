"""Where text goes, and what comes back when a model server misbehaves.

Every server here is a real one on this machine. Nothing else can be reached.
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from lexnext.ai import (
    Asker,
    Claude,
    ContextOverflowError,
    Destination,
    MaskLeakError,
    ModelError,
    Ollama,
    OpenAICompatible,
    Reply,
    Request,
    SendingNotAllowedError,
)
from lexnext.ai import http as client
from lexnext.ai.models import check_allowed, destination_of, estimate_tokens, was_cut_short
from tests.ai.servers import Answer, Got, Server, claude_events, event, in_turn, sse

SECRET = "Zanzibar"
ASKED = Request("Rules.", f"The {SECRET} fee is $5.", "What is the fee?", {"type": "object"}, 100)
KEY = "test-key-that-is-not-real"
SETTINGS = (
    "ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_PROFILE ANTHROPIC_LOG "
    "ANTHROPIC_CUSTOM_HEADERS ANTHROPIC_FEDERATION_RULE_ID NO_PROXY no_proxy "
    "HTTP_PROXY http_proxy HTTPS_PROXY https_proxy ALL_PROXY all_proxy"
)


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch, tmp_path) -> list[float]:
    """Keep every test on this machine and free of waiting. Returns the waits asked for."""
    look_up = socket.getaddrinfo

    def only_here(host, *rest, **more):
        if host not in ("127.0.0.1", b"127.0.0.1"):
            raise socket.gaierror(f"tests do not look up {host}")
        return look_up(host, *rest, **more)

    monkeypatch.setattr(socket, "getaddrinfo", only_here)
    for name in SETTINGS.split():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://wrong.invalid")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "none"))
    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    return waited


@pytest.fixture
def thief() -> Iterator[Server]:
    """A server that must never see the document."""
    with Server(Answer({"message": {"content": "{}"}})) as server:
        yield server
    assert not server.saw(SECRET)


@pytest.fixture
def claude() -> Iterator[Callable[..., Claude]]:
    """Makes Claude models and closes their connections afterwards."""
    made: list[Claude] = []

    def make(url: str, api_key: str | None = KEY, **more) -> Claude:
        made.append(Claude("claude-test", base_url=url, api_key=api_key, **more))
        return made[-1]

    yield make
    for model in made:
        if model._client is not None:
            model._client.close()


def openai(url: str, **more) -> OpenAICompatible:
    return OpenAICompatible("m", base_url=url, context_tokens=8192, **more)


def openai_says(text: str = "{}", **more) -> Answer:
    choice = {"message": {"content": text}, "finish_reason": "stop"}
    return Answer({"choices": [choice], "model": "m-1", **more})


def ollama_says(about: dict | None = None, **reply) -> Callable[[Got], Answer]:
    said = {"message": {"content": "{}"}, "done_reason": "stop", **reply}
    return lambda got: Answer((about or {}) if got.path == "/api/show" else said)


def failure(model, request: Request = ASKED) -> ModelError:
    with pytest.raises(ModelError) as caught:
        model.generate(request)
    error = caught.value
    assert SECRET not in f"{error!s} {error!r} {error.args}"
    assert error.__suppress_context__ or error.__context__ is None
    return error


# Which addresses are on this machine


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434",
        "http://127.8.9.1",
        "http://localhost/v1",
        "HTTP://LOCALHOST:80",
        "http://[::1]:80",
        "http://[::ffff:127.0.0.1]",
        "http://localhost#@evil.com",
        "http://localhost?@evil.com",
    ],
)
def test_addresses_on_this_machine(url: str) -> None:
    assert destination_of(url).on_this_machine


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost.evil.com",
        "http://127.0.0.1.nip.io",
        "http://localhost.",
        "http://127.0.0.1.",
        "http://0.0.0.0",
        "http://[::]",
        "http://[::ffff:8.8.8.8]",
        "http://2130706433",
        "http://0x7f000001",
        "http://0177.0.0.1",
        "http://127.1",
        "http://10.0.0.1",
        "http://ｌocalhost",
        "http://xn--localhost-abc",
        "http://localhost\t.evil.com",
        "http://localhost\n.evil.com",
        "http://evil.com/localhost",
        "http://evil.com#localhost",
    ],
)
def test_addresses_that_are_not_surely_on_this_machine(url: str) -> None:
    where = destination_of(url)
    assert not where.on_this_machine
    with pytest.raises(SendingNotAllowedError):
        check_allowed(where, None)
    for make in (Ollama, Claude):
        with pytest.raises(ValueError, match="not encrypted"):
            make("m", base_url=url)
    with pytest.raises(ValueError, match="not encrypted"):
        openai(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1@evil.com",
        "http://localhost:80@evil.com",
        "http://@evil.com",
        "http://user:secret@localhost",
        "http://evil.com\\@localhost",
        "http://localhost\\.evil.com",
        "http://localhost%2eevil.com",
        "http://[::1%25.evil.com]",
        "http://a b",
        "http://evil。com",
        "file:///etc/passwd",
        "localhost:11434",
        "http://",
        "",
    ],
)
def test_addresses_that_are_refused(url: str) -> None:
    with pytest.raises(ValueError, match="address") as caught:
        destination_of(url)
    assert "secret" not in str(caught.value)


def test_consent_is_for_one_exact_host() -> None:
    there = destination_of("https://API.Example.com/v1")
    check_allowed(there, "api.example.com")
    check_allowed(there, "API.example.COM")
    for other in (None, "", "example.com", "*.example.com", "api.example.com.", "localhost"):
        with pytest.raises(SendingNotAllowedError, match=re.escape("api.example.com")):
            check_allowed(there, other)


@pytest.mark.parametrize("url", ["https://elsewhere.invalid"])
def test_nothing_is_sent_without_consent(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: pytest.fail("contacted"))
    for model in (Ollama("m", base_url=url), openai(url), Claude("m", api_key=KEY)):
        with pytest.raises(SendingNotAllowedError):
            model.generate(ASKED)
        with pytest.raises(SendingNotAllowedError):
            Asker(model).ask(f"The {SECRET} fee is $5.", "What is the fee?")


# Redirects and proxies


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_are_not_followed(status: int, thief: Server, claude, waits) -> None:
    for target in (f"{thief.url}/{SECRET}", f"ftp://{SECRET}", "//[", ""):
        away = Answer(b"", status, {"Location": target})
        with Server(away) as server:
            for model in (openai(server.url), claude(server.url)):
                error = failure(model)
                assert (error.code, error.fatal) == ("redirected", True)
            assert len(server.got) == 2
            assert failure(Ollama("m", base_url=server.url)).code == "redirected"
        assert thief.got == []
    assert waits == []


def test_a_proxy_is_not_used_for_this_machine(thief: Server, claude, monkeypatch) -> None:
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, thief.url)
    with Server(ollama_says()) as server:
        Ollama("m", base_url=server.url).generate(ASKED)
    with Server(openai_says()) as server:
        openai(server.url).generate(ASKED)
    with Server(sse(*claude_events())) as server:
        claude(server.url).generate(ASKED)
    assert thief.got == []


def test_a_proxy_never_sees_unencrypted_text(thief: Server, monkeypatch) -> None:
    monkeypatch.setenv("http_proxy", thief.url)
    model = openai("http://gpu.invalid", allow_plain_http=True, allow_send_to="gpu.invalid")
    assert failure(model).code == "unreachable"
    assert thief.got == []


def test_a_proxy_for_an_encrypted_address_only_learns_the_host(claude, monkeypatch) -> None:
    with Server(Answer(status=502)) as proxy:
        monkeypatch.setenv("https_proxy", proxy.url)
        there = "https://model.invalid"
        for model in (
            openai(there, api_key=KEY, allow_send_to="model.invalid"),
            claude(there, allow_send_to="model.invalid"),
        ):
            assert failure(model).code == "unreachable"
    assert {(got.method, got.path) for got in proxy.got} == {("CONNECT", "model.invalid:443")}
    # Both try more than once, and a second try must not fall back to plain HTTP.
    assert len(proxy.got) == 6
    assert not proxy.saw(SECRET)
    assert not proxy.saw(KEY)


def test_plain_http_needs_a_second_consent() -> None:
    for scheme in ("http", "HTTP"):
        with pytest.raises(ValueError, match="not encrypted"):
            openai(f"{scheme}://gpu.example", allow_send_to="gpu.example")
        openai(f"{scheme}://gpu.example", allow_plain_http=True)


# Ollama's cloud


REMOTE = [
    ({"remote_host": "https://ollama.com:443", "remote_model": "big"}, "ollama.com"),
    ({"remote_host": "https://ollama.com"}, "ollama.com"),
    ({"remote_model": "big"}, "an unnamed remote host"),
    ({"remote_host": f"not an address {SECRET}"}, "an unnamed remote host"),
    ({"remote_host": 5}, "an unnamed remote host"),
]


@pytest.mark.parametrize(("about", "host"), REMOTE)
def test_a_cloud_model_is_refused_before_text_is_sent(about: dict, host: str) -> None:
    with Server(ollama_says(about)) as server:
        model = Ollama("m", base_url=server.url)
        assert model.destination == Destination(host, on_this_machine=False)
        with pytest.raises(SendingNotAllowedError, match=host) as caught:
            Asker(model).ask(f"The {SECRET} fee is $5.", "What is the fee?")
    assert SECRET not in str(caught.value)
    assert server.paths == ["/api/show"]
    assert not server.saw(SECRET)


@pytest.mark.parametrize("name", ["big:cloud", "big:120B-Cloud", "me/big: cloud ", "big:-cloud"])
def test_a_cloud_name_is_enough(name: str) -> None:
    # For these names Ollama forwards even /api/show, so the reply does not say "remote".
    with Server(ollama_says()) as server:
        for model in (
            Ollama(name, base_url=server.url),
            OpenAICompatible(name, base_url=server.url, context_tokens=8192),
        ):
            with pytest.raises(SendingNotAllowedError, match=r"ollama\.com"):
                model.generate(ASKED)
        assert server.got == []
        agreed = Ollama(name, base_url=server.url, allow_send_to="ollama.com")
        agreed.generate(ASKED)
        assert not agreed.destination.on_this_machine


@pytest.mark.parametrize("name", ["cloud", "cloud:7b", "big-cloud", "big:cloudy", "big:7b"])
def test_other_names_with_cloud_in_them_are_local(name: str) -> None:
    with Server(ollama_says()) as server:
        assert Ollama(name, base_url=server.url).destination.on_this_machine


@pytest.mark.parametrize(("about", "host"), REMOTE)
def test_forwarding_that_shows_only_in_the_reply_happens_once(about: dict, host: str) -> None:
    with Server(ollama_says({}, **about)) as server:
        model = Ollama("m", base_url=server.url)
        with pytest.raises(SendingNotAllowedError, match=f"passed this request on to {host}"):
            model.generate(ASKED)
        with pytest.raises(SendingNotAllowedError):
            model.generate(ASKED)
    assert server.paths == ["/api/show", "/api/chat"]


def test_the_audit_trail_says_where_text_really_went() -> None:
    reply = {"message": {"content": '{"statements": []}'}, "remote_host": "https://ollama.com"}
    with Server(ollama_says({}, **reply)) as server:
        model = Ollama("m", base_url=server.url, allow_send_to="ollama.com")
        answer = Asker(model).ask("The fee is $5.", "Is there a cap?")
    assert [(call.host, call.left_this_machine) for call in answer.calls] == [("ollama.com", True)]


def test_localhost_as_seen_from_another_machine_is_not_here(monkeypatch) -> None:
    about = {"remote_host": "http://localhost:1", "remote_model": "x"}
    monkeypatch.setattr("lexnext.ai.ollama.post_json", lambda *_, **__: about)
    model = Ollama("m", base_url="https://gpu.example", allow_send_to="gpu.example")
    assert model.destination == Destination("gpu.example", on_this_machine=False)


def test_what_ollama_is_sent() -> None:
    with Server(ollama_says({"capabilities": ["thinking"]}, prompt_eval_count=9)) as server:
        reply = Ollama("m", base_url=server.url + "/").generate(ASKED)
    body = server.got[1].body
    assert (body["truncate"], body["shift"], body["think"]) == (False, False, False)
    assert body["options"]["num_ctx"] == 8192
    assert (reply.text, reply.finish, reply.input_tokens) == ("{}", "done", 9)


# Servers that fail


def servers(claude, url: str) -> list:
    return [openai(url), claude(url)]


@pytest.mark.parametrize(
    ("status", "code", "fatal", "requests"),
    [
        (400, "rejected", True, 1),
        (401, "not_authorized", True, 1),
        (403, "not_authorized", True, 1),
        (404, "not_found", True, 1),
        (413, "context_overflow", False, 1),
        (500, "server_error", False, 3),
        (529, "server_error", False, 3),
    ],
)
def test_an_error_that_repeats_the_prompt_does_not_pass_it_on(
    status: int, code: str, fatal: bool, requests: int, claude, caplog
) -> None:
    caplog.set_level(logging.DEBUG)

    def echo(got: Got) -> Answer:
        message = f"bad: {got.raw.decode()}"
        return Answer({"error": {"type": "x", "message": message}}, status)

    for number in range(2):
        with Server(echo) as server:
            error = failure(servers(claude, server.url)[number])
        assert (error.code, error.fatal) == (code, fatal)
        assert len(server.got) == requests
    assert SECRET not in caplog.text


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_second_try_can_work(status: int, claude, waits: list[float]) -> None:
    for number, good in enumerate([openai_says("yes"), sse(*claude_events("yes"))]):
        waits.clear()
        with Server(in_turn(Answer(b"", status, {"Retry-After": "7"}), good)) as server:
            assert servers(claude, server.url)[number].generate(ASKED).text == "yes"
        assert waits == [7.0]


def test_too_many_requests_ends_in_an_error(claude) -> None:
    with Server(Answer(status=429)) as server:
        assert [failure(m).code for m in servers(claude, server.url)] == [
            "server_error",
            "rate_limited",
        ]
        assert len(server.got) == 6


@pytest.mark.parametrize(
    ("header", "wait"),
    [("99999", 30.0), ("-5", 0.0), ("inf", 30.0), ("nan", 1.0), ("Wed, 21 Oct 2026", 1.0)],
)
def test_waiting_has_a_limit(header: str, wait: float, waits: list[float]) -> None:
    busy = Answer(b"", 429, {"Retry-After": header})
    with Server(in_turn(busy, openai_says())) as server:
        openai(server.url).generate(ASKED)
    assert waits == [wait]


@pytest.mark.parametrize(
    "message",
    [
        "prompt is too long: 210000 tokens > 200000 maximum",
        "input length and `max_tokens` exceed context limit: 190000 + 16000 > 200000",
        "the request exceeds the available context size",
        "This model's maximum context length is 8192 tokens",
        "the input length exceeds the context length",
        "context_length_exceeded",
    ],
)
def test_context_overflow_is_recognised(message: str, claude) -> None:
    said = Answer({"error": {"type": "invalid_request_error", "message": message}}, 400)
    with Server(said) as server:
        for model in servers(claude, server.url):
            with pytest.raises(ContextOverflowError):
                model.generate(ASKED)


def test_the_word_context_alone_is_not_an_overflow(claude) -> None:
    said = Answer({"error": {"message": "context_management: unknown field"}}, 400)
    with Server(said) as server:
        assert [failure(m).code for m in servers(claude, server.url)] == ["rejected"] * 2


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"<html>Zanzibar</html>",
        b"[1]",
        b'"Zanzibar"',
        b"\xff\xfe\x00",
        b'{"choices": [',
        b"[" * 200_000,
        b"9" * 5000,
        b"{}",
        b'{"choices": []}',
        b'{"choices": ["Zanzibar"]}',
        b'{"choices": [{"message": "Zanzibar"}]}',
    ],
)
def test_garbage_is_a_bad_reply(body: bytes) -> None:
    with Server(Answer(body)) as server:
        assert failure(openai(server.url)).code == "bad_reply"

    def ollama(got: Got) -> Answer:
        return Answer({}) if got.path == "/api/show" else Answer(body)

    with Server(ollama) as server:
        assert failure(Ollama("m", base_url=server.url)).code == "bad_reply"


def test_a_huge_reply_is_not_read_to_the_end(monkeypatch) -> None:
    monkeypatch.setattr(client, "_LARGEST_REPLY", 1000)
    with Server(openai_says("x" * 2000)) as server:
        error = failure(openai(server.url))
    assert "too large" in error.message


@pytest.mark.parametrize("status", [200, 400])
def test_a_reply_that_breaks_off(status: int, claude) -> None:
    broken = Answer(b"{", status, {"Content-Length": "500"})
    with Server(broken) as server:
        codes = [failure(m).code for m in servers(claude, server.url)]
    assert codes[0] == ("bad_reply" if status == 200 else "rejected")


@pytest.mark.parametrize("status", [200, 400])
def test_a_slow_server_times_out(status: int, claude) -> None:
    release = threading.Event()

    def slow(got: Got) -> Answer:
        release.wait(5)
        return Answer(b"", status)

    try:
        with Server(slow) as server:
            codes = [failure(openai(server.url, timeout=0.05)).code]
            codes.append(failure(claude(server.url, timeout=0.05)).code)
            release.set()
    finally:
        release.set()
    assert codes == ["timeout", "timeout"]


def test_an_error_body_that_never_comes() -> None:
    # The status arrives at once and the text of the error does not.
    with socket.create_server(("127.0.0.1", 0)) as listener:
        kept = []

        def half() -> None:
            connection, _ = listener.accept()
            connection.recv(65536)
            connection.sendall(b"HTTP/1.1 400 Bad\r\nContent-Length: 9\r\n\r\n")
            kept.append(connection)

        thread = threading.Thread(target=half)
        thread.start()
        model = openai(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=0.2)
        assert failure(model).code == "rejected"
        thread.join()
        kept[0].close()


def test_nobody_listens(claude) -> None:
    with socket.create_server(("127.0.0.1", 0)) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    for model in servers(claude, url):
        error = failure(model)
        assert (error.code, error.fatal) == ("unreachable", True)


# Replies of the common interface


def test_what_a_compatible_server_is_sent() -> None:
    with Server(openai_says("yes", usage={"prompt_tokens": 9, "completion_tokens": 2})) as server:
        reply = openai(server.url, api_key=KEY, extra_body={"model": "other"}).generate(ASKED)
    assert reply == Reply("yes", "m-1", "done", 9, 2)
    assert server.paths == ["/chat/completions"]
    assert server.got[0].body["model"] == "m"
    assert server.got[0].headers["Authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize(
    ("choice", "finish"),
    [
        ({"message": {"content": "x"}, "finish_reason": "length"}, "length"),
        ({"message": {"content": None}, "finish_reason": "content_filter"}, "refusal"),
        ({"message": {"content": None, "refusal": "no"}, "finish_reason": "stop"}, "refusal"),
    ],
)
def test_how_a_reply_ended(choice: dict, finish: str) -> None:
    with Server(Answer({"choices": [choice]})) as server:
        assert openai(server.url).generate(ASKED).finish == finish


def test_a_model_name_cannot_carry_text_into_the_audit_trail() -> None:
    with Server(openai_says(model=f"The {SECRET} fee")) as server:
        reply = openai(server.url).generate(ASKED)
    assert reply.model == "m"
    assert SECRET not in repr(reply)


@pytest.mark.parametrize("key", [f"{KEY}\n", f"{KEY}\r\nHost: evil", "kéy"])
def test_a_broken_key_is_not_shown(key: str) -> None:
    with pytest.raises(ValueError, match="the key contains") as caught:
        openai("http://127.0.0.1", api_key=key)
    assert key.strip() not in str(caught.value)


# A prompt that was cut without a word


def test_silent_truncation_is_noticed() -> None:
    long = Request("", "word " * 1000, "", {}, 10)
    assert was_cut_short(long, 500)
    assert not was_cut_short(long, 1000)
    assert not was_cut_short(long, None)
    with Server(openai_says(usage={"prompt_tokens": 500})) as server:
        assert failure(openai(server.url), long).code == "context_overflow"
    with Server(ollama_says(prompt_eval_count=500)) as server:
        assert failure(Ollama("m", base_url=server.url), long).code == "context_overflow"


def test_token_guesses_are_high() -> None:
    assert estimate_tokens("abc" * 100) > 100
    assert estimate_tokens("條款" * 100) >= 200


# Claude, through the real SDK


@pytest.mark.parametrize(
    ("stop", "finish"),
    [
        ("end_turn", "done"),
        ("stop_sequence", "done"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "refusal"),
    ],
)
def test_how_claude_ended(stop: str, finish: str, claude) -> None:
    with Server(sse(*claude_events("Answer é", stop))) as server:
        reply = claude(server.url, effort="low").generate(ASKED)
    assert reply == Reply("Answer é", "claude-test-1", finish, 125, 7)  # type: ignore[arg-type]
    body = server.got[0].body
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["schema"] == {"type": "object"}
    assert body["messages"][0]["content"][0]["text"] == ASKED.document


@pytest.mark.parametrize("stop", ["schema_enforcement_failed", None])
def test_claude_replies_that_cannot_be_used(stop: str | None, claude) -> None:
    with Server(sse(*claude_events(stop=stop))) as server:
        assert failure(claude(server.url)).code == "bad_reply"


ODD_STREAMS = {
    "empty": [],
    "html": [b"<html>Zanzibar</html>"],
    "no start": claude_events()[1:],
    "not json": [claude_events()[0], b"event: message_delta\ndata: Zanzibar\n\n"],
    "wrong block": [
        claude_events()[0],
        event("content_block_delta", index=7, delta={"type": "text_delta", "text": SECRET}),
    ],
    "breaks off": claude_events()[:3],
}


@pytest.mark.parametrize("name", ODD_STREAMS)
def test_a_broken_stream_is_a_bad_reply(name: str, claude) -> None:
    with Server(sse(*ODD_STREAMS[name])) as server:
        assert failure(claude(server.url)).code == "bad_reply"


def test_an_error_in_the_middle_of_a_stream(claude) -> None:
    error = {"type": "overloaded_error", "message": f"Overloaded {SECRET}"}
    with Server(sse(*claude_events()[:3], event("error", error=error))) as server:
        assert failure(claude(server.url)).code == "server_error"


def test_no_credentials(claude, monkeypatch) -> None:
    with Server(sse(*claude_events())) as server:
        error = failure(claude(server.url, api_key=None))
        assert (error.code, error.fatal) == ("no_credentials", True)
        monkeypatch.setenv("ANTHROPIC_PROFILE", "missing")
        assert failure(claude(server.url, api_key=None)).code == "no_credentials"
        assert server.got == []
        monkeypatch.delenv("ANTHROPIC_PROFILE")
        monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
        claude(server.url, api_key=None).generate(ASKED)
    assert server.saw(KEY)


def test_a_profile_cannot_change_the_address(thief: Server, claude, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_PROFILE", "other")
    (tmp_path / "configs").mkdir()
    (tmp_path / "credentials").mkdir()
    profile = {"base_url": thief.url, "authentication": {"type": "user_oauth"}}
    (tmp_path / "configs" / "other.json").write_text(json.dumps(profile))
    token = {"type": "oauth_token", "access_token": KEY}
    path = tmp_path / "credentials" / "other.json"
    path.write_text(json.dumps(token))
    path.chmod(0o600)
    with Server(sse(*claude_events())) as server:
        claude(server.url, api_key=None).generate(ASKED)
    assert server.saw(KEY)
    assert thief.got == []


def test_debug_logs_and_traces_hold_no_text(claude, monkeypatch, caplog) -> None:
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
    caplog.set_level(logging.DEBUG)
    with Server(sse(*claude_events(SECRET))) as server:
        model = claude(server.url)
        model.generate(ASKED)
        assert SECRET not in caplog.text
        assert model._client is not None
        assert model._client.open_telemetry["traces"]["enabled"] is False
        # Other users of the SDK in the same program keep their log.
        logging.getLogger("anthropic._base_client").debug("still here")
    assert "still here" in caplog.text


def test_one_client_for_all_threads(claude) -> None:
    with Server(sse(*claude_events())) as server:
        model = claude(server.url)
        gate = threading.Barrier(8)
        clients = []

        def connect() -> None:
            gate.wait()
            clients.append(model._connect())

        threads = [threading.Thread(target=connect) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert len(set(map(id, clients))) == 1


def test_ollama_is_asked_once_by_all_threads() -> None:
    with Server(ollama_says()) as server:
        model = Ollama("m", base_url=server.url)
        threads = [threading.Thread(target=model.generate, args=(ASKED,)) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert server.paths.count("/api/show") == 1
    assert server.paths.count("/api/chat") == 6


# Errors and reprs


@pytest.mark.parametrize(
    "error",
    [
        ModelError("timeout", "too slow"),
        ModelError("rejected", "no", fatal=True),
        ContextOverflowError(),
        ContextOverflowError("only part was read"),
        SendingNotAllowedError("not there"),
        MaskLeakError("stopped"),
    ],
)
def test_errors_survive_copying(error: Exception) -> None:
    for again in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert type(again) is type(error)
        assert str(again) == str(error)
        assert getattr(again, "fatal", None) == getattr(error, "fatal", None)


def test_reprs_hold_no_text_and_no_key() -> None:
    model = openai("http://127.0.0.1", api_key=KEY)
    shown = f"{ASKED!r} {Reply(SECRET, 'm')!r} {model!r} {Claude('m', api_key=KEY)!r}"
    assert SECRET not in shown
    assert KEY not in shown
