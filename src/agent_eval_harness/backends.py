"""The backend interface: one model call, the same shape for every vendor (slice 27).

A backend is any object with a `name` (which API), a `model` (the model asked
for) and `complete(request) -> ModelReply`. Nothing here opens a connection.
The adapters for real APIs are in `adapters.py`; the agent and the judge that
use a backend are in `model_agent.py`.

A `ModelRequest` holds a role for the ledger (such as `agent` or
`judge.relevance`), a system prompt, the messages, an output limit, and either
tools (the specs from `ToolBox.specs()`) or a JSON schema for the reply, not
both. Messages are plain dicts:

    {"role": "user", "text": str}
    {"role": "assistant", "text": str, "tool_calls": [{"id", "name", "arguments"}, ...], "replay": any JSON}
    {"role": "tool", "results": [{"id", "ok", "content"}, ...]}

The list starts with a user message and ends with a user or tool message. An
assistant message with tool calls is followed by a tool message with one
result per call, in the same order; one without is followed by a user message.
A list that breaks these rules is refused before it is sent and paid for.

A `ModelReply` holds the text, the tool calls, why the model stopped, the
`Usage` (None when the API gave none), the model that answered, and `replay`.
`replay` is vendor content the adapter needs back on the next turn, such as
thinking blocks; nobody else reads it. `reply.message()` is the assistant
message for the next request.

`arguments` is whatever the model sent. The `ToolBox` checks it.

`MeteredBackend` wraps a backend and puts every call in a `UsageLedger`, with
its wall time, also when the call fails. The error is raised again; only its
type is recorded. A `BackendError` can carry the usage of a call that was
billed and gave nothing usable. Any retry inside an adapter is hidden from the
ledger, so adapters must not retry on their own.

`ScriptedBackend` is for tests. It is not a model.
"""

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .usage import Usage

STOP_REASONS = ("end", "tool_calls", "max_tokens", "refusal", "other")
_MESSAGE_KEYS = {
    "user": {"role", "text"},
    "assistant": {"role", "text", "tool_calls", "replay"},
    "tool": {"role", "results"},
}


class BackendError(Exception):
    """A model call failed. `usage` is what the call used, when the API said so."""

    def __init__(self, message, usage=None):
        super().__init__(message)
        self.usage = usage


def _copy(value, what):
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be plain JSON") from None


def _are_items(value, keys):
    return isinstance(value, list) and all(isinstance(item, dict) and set(item) == keys for item in value)


def _message_problem(message, before):
    """A message if `message` cannot follow `before` (None at the start), else None."""
    role = message.get("role") if isinstance(message, dict) else None
    if role not in _MESSAGE_KEYS:
        return f"role must be one of {', '.join(_MESSAGE_KEYS)}"
    if set(message) != _MESSAGE_KEYS[role]:
        return f"a {role} message has the keys {', '.join(sorted(_MESSAGE_KEYS[role]))}"
    if role != "tool" and not isinstance(message["text"], str):
        return "text must be a string"
    if role == "assistant" and not _are_items(message["tool_calls"], {"id", "name", "arguments"}):
        return "tool_calls must be a list of id, name and arguments"
    if role == "tool" and not _are_items(message["results"], {"id", "ok", "content"}):
        return "results must be a list of id, ok and content"
    if before is None:
        return None if role == "user" else "the first message must be from the user"
    if before["role"] != "assistant":
        return None if role == "assistant" else f"a {role} message cannot follow a {before['role']} message"
    asked = [call["id"] for call in before["tool_calls"]]
    if asked:
        if role != "tool" or [result["id"] for result in message["results"]] != asked:
            return "tool calls must be followed by one result each, in order"
    elif role != "user":
        return "an answer with no tool calls must be followed by a user message"
    return None


@dataclass(frozen=True)
class ModelRequest:
    """One request to a model. Holds copies, so later changes by the caller do not reach it."""

    role: str
    system: str
    messages: Any
    max_output_tokens: int
    tools: Any = ()
    schema: Any = None

    def __post_init__(self):
        if isinstance(self.max_output_tokens, bool) or not isinstance(self.max_output_tokens, int) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a whole number, 1 or more")
        if self.tools and self.schema is not None:
            raise ValueError("a request has tools or a reply schema, not both")
        messages = _copy(list(self.messages), "messages")
        if not messages:
            raise ValueError("a request needs at least one message")
        before = None
        for index, message in enumerate(messages):
            problem = _message_problem(message, before)
            if problem:
                raise ValueError(f"message {index}: {problem}")
            before = message
        if before["role"] == "assistant":
            raise ValueError("the last message must be from the user or hold tool results")
        object.__setattr__(self, "messages", tuple(messages))
        object.__setattr__(self, "tools", tuple(_copy(list(self.tools), "tools")))
        object.__setattr__(self, "schema", _copy(self.schema, "schema"))


@dataclass(frozen=True)
class ToolUse:
    """One tool call the model asked for."""

    id: str
    name: str
    arguments: Any


@dataclass(frozen=True)
class ModelReply:
    """What came back from one call."""

    text: str
    stop_reason: str
    usage: Usage | None
    served_model: str
    tool_calls: Any = ()
    replay: Any = None

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if self.stop_reason not in STOP_REASONS:
            raise ValueError(f"stop_reason must be one of {', '.join(STOP_REASONS)}, got {self.stop_reason!r}")
        if self.usage is not None and not isinstance(self.usage, Usage):
            raise ValueError("usage must be a Usage or None")
        if not isinstance(self.served_model, str) or not self.served_model:
            raise ValueError("served_model must be non-empty text")
        if not all(isinstance(call, ToolUse) for call in self.tool_calls):
            raise ValueError("tool_calls must hold ToolUse items")
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))

    def message(self):
        """This reply as the assistant message of the next request."""
        calls = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in self.tool_calls]
        return _copy({"role": "assistant", "text": self.text, "tool_calls": calls, "replay": self.replay}, "the reply")


@runtime_checkable
class Backend(Protocol):
    """What a backend must have."""

    name: str
    model: str

    def complete(self, request: ModelRequest) -> ModelReply: ...


class ScriptedBackend:
    """A backend for tests: replies from a list, in order, or from `rule(request)`. Not a model.

    An exception in the list is raised. Every request is kept in `requests`.
    """

    name = "scripted"
    model = "scripted"

    def __init__(self, replies=None, rule=None):
        if (replies is None) == (rule is None):
            raise ValueError("give replies or a rule, not both and not neither")
        self._replies = None if replies is None else list(replies)
        self._rule = rule
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        if self._rule is not None:
            return self._rule(request)
        if not self._replies:
            raise RuntimeError("the scripted backend has no reply left")
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class MeteredBackend:
    """A backend that records every call of another backend in a ledger."""

    def __init__(self, backend, ledger, clock=time.perf_counter):
        self.name = backend.name
        self.model = backend.model
        self._backend = backend
        self._ledger = ledger
        self._clock = clock

    def _record(self, request, served_model, usage, start, error=None):
        self._ledger.record(self.name, self.model, served_model, request.role, usage, self._clock() - start, error)

    def complete(self, request):
        start = self._clock()
        try:
            reply = self._backend.complete(request)
            if not isinstance(reply, ModelReply):
                raise TypeError(f"the backend returned a {type(reply).__name__}, not a ModelReply")
        except BaseException as error:  # an interrupted call may be billed too
            usage = error.usage if isinstance(error, BackendError) else None
            self._record(request, None, usage, start, type(error).__name__)
            raise
        self._record(request, reply.served_model, reply.usage, start)
        return reply
