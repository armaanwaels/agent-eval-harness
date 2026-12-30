"""Tests for the two vendor adapters. A stub stands in for the network and no real key is used.

The bodies are written by hand after the vendors' own Python packages (see the module docstring).
"""

import http.client
import io
import json
import socket
import urllib.error
import urllib.request

import pytest

from agent_eval_harness import adapters
from agent_eval_harness.adapters import AnthropicBackend, OpenAIBackend, post_json
from agent_eval_harness.backends import Backend, BackendError, MeteredBackend, ModelRequest, ToolUse
from agent_eval_harness.netguard import NetworkBlockedError
from agent_eval_harness.sql_tool import SqlTool
from agent_eval_harness.usage import Usage, UsageLedger

KEY = "sk-Test-0123456789"
USER = {"role": "user", "text": "How much coal?"}
RESULTS = {"role": "tool", "results": [{"id": "c1", "ok": True, "content": "3"}, {"id": "c2", "ok": False, "content": "error (x): y"}]}
CALLS = [{"id": "c1", "name": "run_sql", "arguments": {"query": "x"}}, {"id": "c2", "name": "run_sql", "arguments": {}}]
SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"], "additionalProperties": False}
SPEC = {"name": "find", "description": "Find it.", "parameters": {
    "query": {"type": "string", "description": "What.", "required": True},
    "k": {"type": "integer", "description": "How many.", "required": False}}}
SPEC_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["query"], "properties": {
    "query": {"type": "string", "description": "What."}, "k": {"type": "integer", "description": "How many."}}}

THINKING = {"type": "thinking", "thinking": "", "signature": "abc"}
CLAUDE_CONTENT = [THINKING, {"type": "text", "text": "Let me look."},
                  {"type": "tool_use", "id": "c1", "name": "run_sql", "input": {"query": "x"}, "caller": None},
                  {"type": "tool_use", "id": "c2", "name": "run_sql", "input": {}}]
CLAUDE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x-1", "content": [{"type": "text", "text": "3"}],
          "stop_reason": "end_turn", "usage": {"input_tokens": 10, "cache_creation_input_tokens": 4, "cache_read_input_tokens": 5,
                                               "output_tokens": 7, "service_tier": "standard"}}
CHAT_CALLS = [{"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": '{"query":  "x"}'}},
              {"id": "c2", "type": "function", "function": {"name": "run_sql", "arguments": "{}"}}]
CHAT = {"id": "chat_1", "object": "chat.completion", "model": "gpt-x-1", "service_tier": "default",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "3", "refusal": None}}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 7, "total_tokens": 26,
                  "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 4},
                  "completion_tokens_details": {"reasoning_tokens": 2}}}


class Stub:
    """A transport that keeps what it was sent and returns one fixed answer."""

    def __init__(self, body, status=200):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.status = status
        self.sent = []

    def __call__(self, url, headers, body, timeout):
        self.sent.append((url, headers, json.loads(body), timeout))
        return self.status, self.body


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)


def _claude(body=CLAUDE, status=200, **more):
    return AnthropicBackend("claude-x", transport=Stub(body, status), **more)


def _chat(body=CHAT, status=200, **more):
    return OpenAIBackend("gpt-x", transport=Stub(body, status), **more)


BOTH = pytest.mark.parametrize("make, good", [(_claude, CLAUDE), (_chat, CHAT)], ids=["anthropic", "openai"])


def _request(messages=(USER,), system="s", **more):
    return ModelRequest(role="agent", system=system, messages=messages, max_output_tokens=100, **more)


def _sent(backend, request):
    backend.complete(request)
    (call,) = backend._transport.sent
    return call


def _chat_with(finish="stop", **message):
    return {**CHAT, "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": None, **message}}]}


# What is sent


def test_anthropic_request():
    url, headers, body, timeout = _sent(_claude(), _request(tools=[SPEC]))
    assert url == "https://api.anthropic.com/v1/messages" and timeout == 300
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert headers["anthropic-version"] == "2026-10-21" and headers["Content-Type"] == "application/json"
    assert body == {
        "model": "claude-x", "max_tokens": 100, "service_tier": "standard_only", "system": "s",
        "messages": [{"role": "user", "content": "How much coal?"}],
        "tools": [{"name": "find", "description": "Find it.", "input_schema": SPEC_SCHEMA}],
    }


def test_openai_request():
    url, headers, body, timeout = _sent(_chat(timeout=9), _request(tools=[SPEC]))
    assert url == "https://api.openai.com/v1/chat/completions" and timeout == 9
    assert headers["Authorization"] == f"Bearer {KEY}" and headers["Content-Type"] == "application/json"
    assert body == {
        "model": "gpt-x", "max_completion_tokens": 100, "service_tier": "default",
        "messages": [{"role": "developer", "content": "s"}, {"role": "user", "content": "How much coal?"}],
        "tools": [{"type": "function", "function": {"name": "find", "description": "Find it.", "parameters": SPEC_SCHEMA}}],
    }


def test_another_endpoint_gets_the_older_field_names_and_no_openai_settings():
    backend = _chat(base_url="http://localhost:8000/v1/", name="local", key_env=None)
    url, headers, body, _ = _sent(backend, _request())
    assert backend.name == "local" and url == "http://localhost:8000/v1/chat/completions"
    assert "Authorization" not in headers
    assert body == {"model": "gpt-x", "max_tokens": 100, "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "How much coal?"}]}


def test_schema_effort_and_no_system_prompt():
    request = _request(system="", schema=SCHEMA)
    body = _sent(_claude(effort="low"), request)[2]
    assert body["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert "system" not in body and "tools" not in body
    body = _sent(_chat(effort="low"), request)[2]
    assert body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": SCHEMA}}
    assert [message["role"] for message in body["messages"]] == ["user"] and "tools" not in body


@BOTH
def test_the_specs_of_a_real_tool_are_accepted(make, good):
    (tool,) = _sent(make(), _request(tools=[SqlTool.spec(SqlTool)]))[2]["tools"]
    schema = tool.get("input_schema") or tool["function"]["parameters"]
    assert schema["required"] == ["query"] and schema["properties"]["query"]["type"] == "string"


# The tool loop


def test_anthropic_tool_loop_sends_the_content_back_as_it_came():
    reply = _claude({**CLAUDE, "content": CLAUDE_CONTENT, "stop_reason": "tool_use"}).complete(_request())
    assert (reply.text, reply.stop_reason) == ("Let me look.", "tool_calls")
    assert reply.tool_calls == (ToolUse("c1", "run_sql", {"query": "x"}), ToolUse("c2", "run_sql", {}))
    messages = _sent(_claude(), _request([USER, reply.message(), RESULTS]))[2]["messages"]
    assert messages[1] == {"role": "assistant", "content": CLAUDE_CONTENT}
    assert messages[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "c1", "content": "3", "is_error": False},
        {"type": "tool_result", "tool_use_id": "c2", "content": "error (x): y", "is_error": True}]}


def test_openai_tool_loop_sends_the_calls_back_as_they_came():
    reply = _chat(_chat_with("tool_calls", tool_calls=CHAT_CALLS)).complete(_request())
    assert (reply.text, reply.stop_reason) == ("", "tool_calls")
    assert reply.tool_calls == (ToolUse("c1", "run_sql", {"query": "x"}), ToolUse("c2", "run_sql", {}))
    messages = _sent(_chat(), _request([USER, reply.message(), RESULTS]))[2]["messages"]
    assert messages[2] == {"role": "assistant", "content": None, "tool_calls": CHAT_CALLS}
    assert messages[3:] == [{"role": "tool", "tool_call_id": "c1", "content": "3"},
                            {"role": "tool", "tool_call_id": "c2", "content": "error (x): y"}]


def test_messages_with_no_replay_are_built_from_text_and_calls():
    messages = [USER, {"role": "assistant", "text": "", "tool_calls": CALLS, "replay": None}, RESULTS,
                {"role": "assistant", "text": "3", "tool_calls": [], "replay": None}, USER]
    sent = _sent(_claude(), _request(messages))[2]["messages"]
    assert sent[1]["content"] == [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]} for c in CALLS]
    assert sent[3]["content"] == [{"type": "text", "text": "3"}]
    sent = _sent(_chat(), _request(messages))[2]["messages"]
    assert [json.loads(c["function"]["arguments"]) for c in sent[2]["tool_calls"]] == [{"query": "x"}, {}]
    assert [c["id"] for c in sent[2]["tool_calls"]] == ["c1", "c2"]
    assert sent[5] == {"role": "assistant", "content": "3"}


@BOTH
def test_a_replay_that_does_not_fit_is_refused_before_it_is_sent(make, good):
    own = make().complete(_request()).message()
    other = (_chat if make is _claude else _claude)().complete(_request()).message()
    changed = {**own, "tool_calls": CALLS}
    for messages in ([USER, other, USER], [USER, changed, RESULTS]):
        backend = make()
        with pytest.raises(ValueError, match="replay"):
            backend.complete(_request(messages))
        assert backend._transport.sent == []


@pytest.mark.parametrize("arguments", ['{"query": ', '{"k": NaN}', ""])
def test_openai_arguments_that_are_not_json_are_kept_as_text(arguments):
    call = {"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": arguments}}
    reply = _chat(_chat_with("tool_calls", tool_calls=[call])).complete(_request())
    assert reply.tool_calls == (ToolUse("c1", "run_sql", arguments),)
    assert reply.message()["replay"]


# What comes back


@BOTH
def test_a_plain_reply_and_its_usage(make, good):
    backend = make()
    assert isinstance(backend, Backend)
    reply = backend.complete(_request())
    assert (reply.text, reply.stop_reason, reply.tool_calls) == ("3", "end", ())
    assert reply.served_model == good["model"]
    # 19 prompt tokens in both. Anthropic reports 10 without the cached ones, OpenAI 19 with them.
    assert reply.usage == Usage(input_tokens=10, cache_write_tokens=4, cache_read_tokens=5, output_tokens=7)


@pytest.mark.parametrize("reason, expected", [
    ("end_turn", "end"), ("tool_use", "tool_calls"), ("max_tokens", "max_tokens"), ("refusal", "refusal"),
    ("model_context_window_exceeded", "other"), ("pause_turn", "other"), ("new_reason", "other"), (None, "other"),
])
def test_anthropic_stop_reasons(reason, expected):
    assert _claude({**CLAUDE, "stop_reason": reason}).complete(_request()).stop_reason == expected


@pytest.mark.parametrize("reason, message, expected", [
    ("stop", {"content": "3"}, "end"), ("tool_calls", {"tool_calls": CHAT_CALLS}, "tool_calls"),
    ("stop", {"tool_calls": CHAT_CALLS}, "tool_calls"), ("length", {"tool_calls": CHAT_CALLS}, "max_tokens"),
    ("content_filter", {}, "refusal"), ("stop", {"refusal": "No."}, "refusal"), ("new_reason", {}, "other"),
])
def test_openai_finish_reasons(reason, message, expected):
    reply = _chat(_chat_with(reason, **message)).complete(_request())
    assert reply.stop_reason == expected
    assert reply.text == (message.get("content") or message.get("refusal") or "")


def test_a_reply_anthropic_says_to_discard_is_an_error_with_its_usage():
    with pytest.raises(BackendError, match="schema") as caught:
        _claude({**CLAUDE, "stop_reason": "schema_enforcement_failed"}).complete(_request())
    assert caught.value.usage.output_tokens == 7


# Usage that is missing, odd or not at the standard price


@BOTH
def test_missing_or_broken_usage_is_unknown_and_not_zero(make, good):
    for usage in (None, {}, "7", {**good["usage"], "output_tokens": -1, "completion_tokens": -1},
                  {**good["usage"], "input_tokens": "10", "prompt_tokens": "19"}):
        assert make({**good, "usage": usage}).complete(_request()).usage is None


def test_usage_without_cache_details():
    usage = {"input_tokens": 10, "output_tokens": 7, "cache_creation_input_tokens": None}
    assert _claude({**CLAUDE, "usage": usage}).complete(_request()).usage == Usage(input_tokens=10, output_tokens=7)
    for details in ({}, {"prompt_tokens_details": None}, {"prompt_tokens_details": {"cached_tokens": None}}):
        body = {**CHAT, "usage": {"prompt_tokens": 10, "completion_tokens": 7, **details}}
        assert _chat(body).complete(_request()).usage == Usage(input_tokens=10, output_tokens=7)


def test_more_cached_tokens_than_prompt_tokens_is_unknown():
    body = {**CHAT, "usage": {"prompt_tokens": 3, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 5}}}
    assert _chat(body).complete(_request()).usage is None


@pytest.mark.parametrize("make, body", [
    (_claude, {**CLAUDE, "usage": {**CLAUDE["usage"], "cache_creation": {"ephemeral_1h_input_tokens": 4, "ephemeral_5m_input_tokens": 0}}}),
    (_claude, {**CLAUDE, "usage": {**CLAUDE["usage"], "service_tier": "priority"}}),
    (_claude, {**CLAUDE, "usage": {**CLAUDE["usage"], "speed": "fast"}}),
    (_chat, {**CHAT, "service_tier": "priority"}),
])
def test_a_call_that_is_not_at_the_standard_price_is_refused_with_unknown_usage(make, body):
    with pytest.raises(BackendError, match="price") as caught:
        make(body).complete(_request())
    assert caught.value.usage is None


def test_five_minute_cache_writes_are_fine():
    usage = {**CLAUDE["usage"], "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 4}}
    assert _claude({**CLAUDE, "usage": usage}).complete(_request()).usage.cache_write_tokens == 4


# Errors


@BOTH
@pytest.mark.parametrize("change", [
    {"model": None}, {"content": None, "choices": []}, {"content": [{"type": "tool_use", "id": "c1"}], "choices": None},
    {"content": ["x"], "choices": ["x"]},
    {"content": [{"type": "tool_use", "id": None, "name": "x", "input": {}}],
     "choices": [{"finish_reason": "stop", "message": {"tool_calls": [{"id": None, "function": {"name": "x", "arguments": "{}"}}]}}]},
])
def test_a_reply_of_another_shape_is_an_error_that_keeps_the_usage(make, good, change):
    with pytest.raises(BackendError, match="shape") as caught:
        make({**good, **change}).complete(_request())
    assert caught.value.usage.output_tokens == 7


@BOTH
@pytest.mark.parametrize("body", [b"<html>", b"\xff", b"[]"])
def test_a_body_that_is_not_a_json_object(make, good, body):
    with pytest.raises(BackendError, match="JSON") as caught:
        make(body).complete(_request())
    assert caught.value.usage is None


@BOTH
def test_an_api_error_gives_the_status_and_type_but_never_the_message(make, good):
    error = {"type": "error", "error": {"type": "invalid_request_error", "code": None, "param": "messages[0].content",
                                        "message": f"Incorrect API key provided: {KEY}"}}
    backend = make(error, status=400)
    with pytest.raises(BackendError) as caught:
        backend.complete(_request())
    assert "400" in str(caught.value) and "invalid_request_error" in str(caught.value)
    assert "messages[0].content" in str(caught.value) and "Incorrect" not in str(caught.value)
    assert len(backend._transport.sent) == 1  # no retry


@BOTH
@pytest.mark.parametrize("status, body", [
    (401, {"error": {"type": KEY, "code": "please read this sentence"}}), (500, {"error": "down " + KEY}),
    (529, b"<html>" + KEY.encode()), (302, b""), (201, [KEY]), (400, {"error": {"message": "sentence"}}),
])
def test_odd_error_bodies_leak_nothing(make, good, status, body):
    with pytest.raises(BackendError) as caught:
        make(body, status=status).complete(_request())
    assert str(status) in str(caught.value)
    assert KEY not in str(caught.value) and "sentence" not in str(caught.value)


@BOTH
def test_the_key_is_checked_and_never_shown(make, good, monkeypatch):
    backend = make()
    assert KEY not in repr(backend) and KEY not in str(vars(backend))
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, KEY + "\n")
    assert _sent(backend, _request())[1]["Authorization"] == f"Bearer {KEY}"
    for bad in ("", "  ", KEY + "\nX-Other: 1", KEY + "\u00e9"):
        for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match="_API_KEY") as caught:
            make()
        assert "sk-" not in str(caught.value)


def test_a_failed_call_reaches_the_ledger_with_its_usage():
    ledger = UsageLedger()
    with pytest.raises(BackendError):
        MeteredBackend(_claude({**CLAUDE, "content": None}), ledger).complete(_request())
    (entry,) = ledger.entries
    assert (entry["backend"], entry["model"], entry["ok"]) == ("anthropic", "claude-x", False)
    assert entry["usage"]["output_tokens"] == 7


@pytest.mark.parametrize("settings", [
    {"base_url": "http://example.com/v1", "name": "other"}, {"base_url": "ftp://localhost/v1", "name": "other"},
    {"base_url": "https://user:pw@example.com/v1", "name": "other"}, {"base_url": "https://example.com/v1?x=1", "name": "other"},
    {"base_url": "http://localhost.example.com/v1", "name": "other"},
    {"base_url": "https://example.com/v1"}, {"base_url": "https://example.com/v1", "name": "anthropic"},
    {"name": "other"}, {"timeout": 0}, {"timeout": None},
])
def test_bad_openai_settings_are_refused(settings):
    with pytest.raises(ValueError):
        _chat(**settings)


# The real transport, with the connection replaced


class _Handler(urllib.request.BaseHandler):
    """Answers https requests from a function, so nothing reaches a socket."""

    def __init__(self, answer):
        self.answer, self.requests = answer, []

    def https_open(self, request):
        self.requests.append((request, request.timeout))
        return self.answer(request)


def _response(status, body=b"{}", headers=()):
    message = http.client.HTTPMessage()
    for key, value in headers:
        message[key] = value
    response = urllib.request.addinfourl(io.BytesIO(body), message, "https://a.example/x", status)
    response.msg = "x"
    return response


def _use(monkeypatch, answer):
    handler = _Handler(answer)
    opener = urllib.request.OpenerDirector()
    for item in (handler, *adapters.HANDLERS, urllib.request.HTTPErrorProcessor(), urllib.request.HTTPDefaultErrorHandler()):
        opener.add_handler(item)
    monkeypatch.setattr(adapters, "_OPENER", opener)
    return handler


def test_post_json_sends_a_post_and_returns_status_and_body(monkeypatch):
    handler = _use(monkeypatch, lambda request: _response(200, b'{"a": 1}'))
    assert post_json("https://a.example/x", {"Authorization": "Bearer k"}, b"{}", 7) == (200, b'{"a": 1}')
    ((request, timeout),) = handler.requests
    assert (request.get_method(), request.data, timeout) == ("POST", b"{}", 7)
    assert request.get_header("Authorization") == "Bearer k"


def test_post_json_returns_error_statuses_and_does_not_follow_redirects(monkeypatch):
    for status in (400, 529):
        _use(monkeypatch, lambda request, status=status: _response(status, b"no"))
        assert post_json("https://a.example/x", {}, b"{}", 7) == (status, b"no")
    for status in (301, 302, 303, 307, 308):
        handler = _use(monkeypatch, lambda request, status=status: _response(status, b"", [("Location", "https://b.example/")]))
        assert post_json("https://a.example/x", {"Authorization": "Bearer k"}, b"{}", 7) == (status, b"")
        assert len(handler.requests) == 1


def test_the_opener_in_use_has_the_handlers_that_refuse_redirects():
    assert all(handler in adapters._OPENER.handlers for handler in adapters.HANDLERS)
    redirects = [h for h in adapters._OPENER.handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert redirects == list(adapters.HANDLERS)


@pytest.mark.parametrize("error", [
    socket.timeout("t " + KEY), ConnectionResetError(KEY), http.client.IncompleteRead(b"x"), urllib.error.URLError(KEY),
])
def test_a_broken_connection_is_a_backend_error_without_its_text(monkeypatch, error):
    def answer(request):
        raise error

    _use(monkeypatch, answer)
    with pytest.raises(BackendError, match="no reply") as caught:
        AnthropicBackend("claude-x").complete(_request())
    assert KEY not in str(caught.value) and caught.value.usage is None
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


@pytest.mark.parametrize("make", [AnthropicBackend, OpenAIBackend])
def test_the_default_transport_is_the_real_one_and_the_suite_blocks_it(make, monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(NetworkBlockedError):
        make("m").complete(_request())
