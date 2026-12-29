"""Tests for the backend interface, the scripted backend and the metered wrapper."""

import pytest

from agent_eval_harness.backends import (
    Backend,
    BackendError,
    MeteredBackend,
    ModelReply,
    ModelRequest,
    ScriptedBackend,
    ToolUse,
)
from agent_eval_harness.usage import Usage, UsageLedger

USER = {"role": "user", "text": "How much coal?"}
CALL = {"role": "assistant", "text": "", "tool_calls": [{"id": "c1", "name": "run_sql", "arguments": {"query": "x"}}],
        "replay": [{"type": "thinking"}]}
RESULT = {"role": "tool", "results": [{"id": "c1", "ok": True, "content": "3"}]}
ANSWER = {"role": "assistant", "text": "3", "tool_calls": [], "replay": None}
TOOL = {"name": "run_sql", "description": "d", "parameters": {}}


def _request(messages=(USER,), **more):
    return ModelRequest(role="agent", system="s", messages=messages, max_output_tokens=100, **more)


def _reply(text="ok", usage=Usage(input_tokens=5, output_tokens=2), **more):
    return ModelReply(text=text, stop_reason="end", usage=usage, served_model="m-1", **more)


class Clock:
    """Each reading is 2 seconds after the last."""

    now = 0.0

    def __call__(self):
        self.now += 2.0
        return self.now


# Requests and replies


def test_a_tool_loop_request_is_accepted_and_copied():
    messages = [dict(USER), CALL, RESULT]
    request = _request(messages, tools=[TOOL])
    messages[0]["text"] = "changed"
    assert request.messages[0]["text"] == "How much coal?"
    assert request.messages[1]["replay"] == [{"type": "thinking"}]
    assert request.tools == (TOOL,)


@pytest.mark.parametrize("messages, message", [
    ([], "at least one"),
    ([CALL, RESULT], "first message"),
    ([USER, CALL], "last message"),
    ([USER, USER], "message 1"),
    ([USER, RESULT], "message 1"),
    ([USER, CALL, USER], "message 2"),
    ([USER, CALL, {"role": "tool", "results": []}], "message 2"),
    ([USER, CALL, {"role": "tool", "results": [{"id": "c2", "ok": True, "content": "3"}]}], "message 2"),
    ([USER, CALL, {"role": "tool", "results": [{"id": "c1", "ok": True}]}], "message 2"),
    ([USER, ANSWER, ANSWER, USER], "message 2"),
    ([USER, ANSWER, {"role": "tool", "results": []}], "message 2"),
    ([{"role": "system", "text": "x"}], "role"),
    ([{"role": "user"}], "message 0"),
    ([{"role": "user", "text": "x", "extra": 1}], "message 0"),
    (["hello"], "message 0"),
    ([USER, {**CALL, "replay": object()}, RESULT], "JSON"),
])
def test_a_bad_message_list_is_refused_before_it_costs_anything(messages, message):
    with pytest.raises(ValueError, match=message):
        _request(messages)


def test_a_plain_answer_can_be_followed_by_a_user_message():
    assert len(_request([USER, ANSWER, USER]).messages) == 3


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, None])
def test_the_output_limit_must_be_a_whole_number(bad):
    with pytest.raises(ValueError, match="max_output_tokens"):
        ModelRequest(role="agent", system="s", messages=[USER], max_output_tokens=bad)


def test_tools_and_a_reply_schema_do_not_mix():
    with pytest.raises(ValueError, match="schema"):
        _request(tools=[TOOL], schema={"type": "object"})


@pytest.mark.parametrize("change, message", [
    ({"text": None}, "text"),
    ({"stop_reason": "done"}, "stop_reason"),
    ({"usage": {"input_tokens": 1}}, "usage"),
    ({"tool_calls": [{"id": "c1"}]}, "ToolUse"),
    ({"served_model": ""}, "served_model"),
])
def test_a_bad_reply_is_refused(change, message):
    good = {"text": "", "stop_reason": "end", "usage": None, "served_model": "m-1", "tool_calls": ()}
    ModelReply(**good)
    with pytest.raises(ValueError, match=message):
        ModelReply(**{**good, **change})


def test_a_reply_becomes_the_next_assistant_message():
    reply = ModelReply(text="", stop_reason="tool_calls", usage=None, served_model="m-1",
                       tool_calls=[ToolUse("c1", "run_sql", {"query": "x"})], replay=[{"type": "thinking"}])
    assert reply.message() == CALL
    _request([USER, reply.message(), RESULT])


# The scripted backend


def test_the_scripted_backend_plays_replies_in_order_and_keeps_requests():
    backend = ScriptedBackend([_reply("a"), _reply("b")])
    assert isinstance(backend, Backend)
    assert [backend.complete(_request()).text for _ in range(2)] == ["a", "b"]
    assert len(backend.requests) == 2
    with pytest.raises(RuntimeError, match="no reply left"):
        backend.complete(_request())


def test_the_scripted_backend_can_follow_a_rule_or_raise():
    assert ScriptedBackend(rule=lambda r: _reply(r.role)).complete(_request()).text == "agent"
    with pytest.raises(BackendError, match="overloaded"):
        ScriptedBackend([BackendError("overloaded")]).complete(_request())
    for bad in ({}, {"replies": [], "rule": len}):
        with pytest.raises(ValueError):
            ScriptedBackend(**bad)


# The metered wrapper


def _metered(replies):
    ledger = UsageLedger()
    return MeteredBackend(ScriptedBackend(replies), ledger, clock=Clock()), ledger


def test_every_call_is_recorded_with_its_role_model_usage_and_time():
    backend, ledger = _metered([_reply()])
    assert isinstance(backend, Backend) and (backend.name, backend.model) == ("scripted", "scripted")
    assert backend.complete(_request()).text == "ok"
    (entry,) = ledger.entries
    assert (entry["backend"], entry["model"], entry["served_model"]) == ("scripted", "scripted", "m-1")
    assert (entry["role"], entry["ok"], entry["error"], entry["duration_s"]) == ("agent", True, None, 2.0)
    assert entry["usage"] == Usage(input_tokens=5, output_tokens=2).to_dict()


def test_a_reply_without_usage_is_recorded_as_unknown_and_not_as_zero():
    backend, ledger = _metered([_reply(usage=None)])
    backend.complete(_request())
    assert ledger.entries[0]["ok"] is True and ledger.entries[0]["usage"] is None


@pytest.mark.parametrize("error, usage", [
    (BackendError("bad reply, sk-secret"), None),
    (BackendError("cut off", usage=Usage(input_tokens=7, output_tokens=1)), Usage(input_tokens=7, output_tokens=1)),
    (TimeoutError("sk-secret"), None),
    (KeyboardInterrupt(), None),
])
def test_a_failed_call_is_recorded_and_raised_again(error, usage):
    backend, ledger = _metered([error])
    with pytest.raises(type(error)):
        backend.complete(_request())
    (entry,) = ledger.entries
    assert entry["ok"] is False and entry["error"] == type(error).__name__
    assert entry["usage"] == (usage.to_dict() if usage else None)
    assert entry["served_model"] is None and entry["duration_s"] == 2.0
    assert "sk-secret" not in str(entry)


def test_something_that_is_not_a_reply_is_recorded_as_a_failure():
    backend, ledger = _metered(["hello"])
    with pytest.raises(TypeError, match="ModelReply"):
        backend.complete(_request())
    assert ledger.entries[0]["ok"] is False
