"""Backends for the Anthropic API and for an OpenAI-compatible endpoint (slice 27b).

`AnthropicBackend(model)` uses the Messages API, `OpenAIBackend(model)` the
Chat Completions API. Both send one POST per call with the standard library
and turn the answer into a `ModelReply`. The tests put a stub in place of the
network and never call either API.

The request and reply shapes were read on Dec 30, 2026 in the vendors' own
Python packages, anthropic 2.25.0 and openai 3.76.1 on PyPI. They have not
been tried against the live APIs yet.

One call
--------

- No retry, so the ledger sees every call. No redirect is followed, because
  the request carries the key.
- `timeout` (seconds) limits each wait on the connection. The reply is not
  streamed, so in practice that is the wait for the model.
- `effort` is passed on as it is; left out, the vendor's default holds. There
  is no temperature setting: Anthropic's package dropped it in version 2.
- A reply schema becomes the vendor's structured output setting.
- `replay` holds the vendor's own assistant content (thinking blocks with
  their signatures, tool arguments as written), sent back unchanged. A replay
  of the other vendor, or one with other tool call ids, is refused.
- Tool arguments that are not valid JSON are kept as text. The `ToolBox`
  refuses them.
- Tool calls can come with the stop reason `max_tokens`, cut off halfway. Run
  them only when the stop reason is `tool_calls`.

The key
-------

The key is read from an environment variable for each call and is not kept on
the object. An error names the status and the vendor's error type, never the
vendor's message, which can quote the key or the request.

Tokens and price
----------------

Anthropic's `input_tokens` leaves cached tokens out. OpenAI's `prompt_tokens`
holds them, so they are taken off here. Missing or broken counts give a usage
of None, never zero. `config/prices.yaml` holds standard prices only, so both
adapters ask for the standard tier, and a reply that reports another tier or
a one hour cache write is a `BackendError` with unknown usage. A regional
uplift is not detected.

Other endpoints
---------------

With its own `base_url`, `OpenAIBackend` needs its own `name`, so its calls
are never priced as OpenAI's. It then sends the older `system` role and
`max_tokens`, and no service tier. `key_env=None` sends no key. The address
must be https, or http on this machine.
"""

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import __version__
from .backends import BackendError, ModelReply, ToolUse
from .usage import Usage

ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2026-10-21"
OPENAI_URL = "https://api.openai.com/v1"
TIMEOUT = 300
_ANTHROPIC_STOPS = {"end_turn": "end", "tool_use": "tool_calls", "max_tokens": "max_tokens", "refusal": "refusal"}
_OPENAI_STOPS = {"stop": "end", "tool_calls": "tool_calls", "length": "max_tokens", "content_filter": "refusal"}
_PLAIN_NAME = re.compile(r"[a-z0-9_.\[\]]{1,60}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


HANDLERS = (_NoRedirect(),)
_OPENER = urllib.request.build_opener(*HANDLERS)


def post_json(url, headers, body, timeout):
    """Send one POST. Returns (status, body) for any answer; a connection that fails raises."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.read()


def _tool_schema(spec):
    """The JSON schema of a tool's arguments, from its spec."""
    parameters = spec["parameters"]
    return {
        "type": "object",
        "properties": {key: {"type": p["type"], "description": p["description"]} for key, p in parameters.items()},
        "required": [key for key, p in parameters.items() if p["required"]],
        "additionalProperties": False,
    }


def _error_names(data):
    """The type, code and parameter of an API error, where they are plain names. Never its message."""
    error = data.get("error") if isinstance(data, dict) else None
    values = [error.get(key) for key in ("type", "code", "param")] if isinstance(error, dict) else []
    names = [value for value in values if isinstance(value, str) and _PLAIN_NAME.fullmatch(value)]
    return f" ({', '.join(names)})" if names else ""


def _usage(count):
    """The `Usage` that `count()` gives, or None when the numbers are missing or make no sense."""
    try:
        return Usage(**count())
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _not_standard(what):
    return BackendError(f"the reply reports {what}, and the price file has standard prices only")


class _HttpBackend:
    """What the two adapters share. A subclass builds the body and reads the reply."""

    def __init__(self, name, model, url, key_env, effort, timeout, transport):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
            raise ValueError("timeout must be a number of seconds above 0")
        self.name = name
        self.model = model
        self._url = url
        self._key_env = key_env
        self._effort = effort
        self._timeout = timeout
        self._transport = transport
        self._key_header()  # a missing key shows up here, not in the middle of a run

    def _key_header(self):
        if self._key_env is None:
            return {}
        key = os.environ.get(self._key_env, "").strip()
        if not re.fullmatch(r"[!-~]+", key):
            raise ValueError(f"{self._key_env} is not set, or holds something that cannot be a key")
        return {"Authorization": f"Bearer {key}"}

    def _headers(self):
        return {"Content-Type": "application/json", "User-Agent": f"agent-eval-harness/{__version__}", **self._key_header()}

    def _replayed(self, message):
        """The vendor's own content of an assistant message, or None when there is none."""
        replay = message["replay"]
        if replay is None:
            return None
        if not isinstance(replay, dict) or set(replay) != {self._api}:
            raise ValueError(f"the replay of an assistant message is not from the {self._api} API")
        if self._call_ids(replay[self._api]) != [call["id"] for call in message["tool_calls"]]:
            raise ValueError("the replay of an assistant message has other tool calls than the message")
        return replay[self._api]

    def complete(self, request):
        body = json.dumps(self._body(request)).encode("utf-8")
        try:
            status, answer = self._transport(self._url, self._headers(), body, self._timeout)
        except (OSError, http.client.HTTPException) as error:
            raise BackendError(f"no reply from the {self.name} API: {type(error).__name__}") from None
        try:
            data = json.loads(answer)
        except ValueError:
            data = None
        if status != 200:
            raise BackendError(f"the {self.name} API answered with status {status}{_error_names(data)}")
        if not isinstance(data, dict):
            raise BackendError(f"the {self.name} API answered with something that is not a JSON object")
        usage = self._read_usage(data)
        try:
            return self._read_reply(data, usage)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise BackendError(f"the reply of the {self.name} API does not have the expected shape", usage) from None


def _tool_use(call_id, name, arguments):
    if not all(isinstance(value, str) and value for value in (call_id, name)):
        raise ValueError("a tool call needs an id and a name")
    return ToolUse(call_id, name, arguments)


class AnthropicBackend(_HttpBackend):
    """One model of the Anthropic Messages API."""

    _api = "messages"

    def __init__(self, model, effort=None, timeout=TIMEOUT, key_env="ANTHROPIC_API_KEY", transport=post_json):
        super().__init__("anthropic", model, f"{ANTHROPIC_URL}/v1/messages", key_env, effort, timeout, transport)

    def _headers(self):
        return {**super()._headers(), "anthropic-version": ANTHROPIC_VERSION}

    @staticmethod
    def _call_ids(content):
        return [block["id"] for block in content if block["type"] == "tool_use"]

    def _message(self, message):
        if message["role"] == "user":
            return {"role": "user", "content": message["text"]}
        if message["role"] == "tool":
            return {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"], "is_error": not r["ok"]}
                for r in message["results"]]}
        content = self._replayed(message)
        if content is None:
            content = [{"type": "text", "text": message["text"]}] if message["text"] else []
            content += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]}
                        for c in message["tool_calls"]]
        return {"role": "assistant", "content": content}

    def _body(self, request):
        body = {"model": self.model, "max_tokens": request.max_output_tokens, "service_tier": "standard_only",
                "messages": [self._message(message) for message in request.messages]}
        if request.system:
            body["system"] = request.system
        if request.tools:
            body["tools"] = [{"name": spec["name"], "description": spec["description"], "input_schema": _tool_schema(spec)}
                             for spec in request.tools]
        output = {"effort": self._effort} if self._effort is not None else {}
        if request.schema is not None:
            output["format"] = {"type": "json_schema", "schema": request.schema}
        if output:
            body["output_config"] = output
        return body

    def _read_usage(self, data):
        raw = data.get("usage")
        if isinstance(raw, dict):
            by_age = raw.get("cache_creation")
            if isinstance(by_age, dict) and by_age.get("ephemeral_1h_input_tokens"):
                raise _not_standard("a one hour cache write")
            if raw.get("service_tier") not in (None, "standard") or raw.get("speed") not in (None, "standard"):
                raise _not_standard("another service tier or speed")
        return _usage(lambda: {
            "input_tokens": raw["input_tokens"],
            "cache_write_tokens": raw.get("cache_creation_input_tokens") or 0,
            "cache_read_tokens": raw.get("cache_read_input_tokens") or 0,
            "output_tokens": raw["output_tokens"],
        })

    def _read_reply(self, data, usage):
        if data["stop_reason"] == "schema_enforcement_failed":
            raise BackendError("the reply did not follow the schema, and the vendor says to discard it", usage)
        content = data["content"]
        return ModelReply(
            text="".join(block["text"] for block in content if block["type"] == "text"),
            stop_reason=_ANTHROPIC_STOPS.get(data["stop_reason"], "other"),
            usage=usage,
            served_model=data["model"],
            tool_calls=[_tool_use(b["id"], b["name"], b["input"]) for b in content if b["type"] == "tool_use"],
            replay={self._api: content},
        )


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _arguments(text):
    """Tool arguments as data, or the text itself when it is not JSON."""
    try:
        return json.loads(text, parse_constant=_no_constant)
    except ValueError:
        return text


class OpenAIBackend(_HttpBackend):
    """One model of the OpenAI Chat Completions API, or of another endpoint that speaks it."""

    _api = "chat"

    def __init__(self, model, effort=None, timeout=TIMEOUT, key_env="OPENAI_API_KEY", transport=post_json,
                 base_url=OPENAI_URL, name="openai"):
        base_url = base_url.rstrip("/")
        self._is_openai = base_url == OPENAI_URL
        if self._is_openai != (name == "openai") or name == "anthropic":
            raise ValueError("another endpoint needs its own name, and only OpenAI's is called openai")
        parts = urlsplit(base_url)
        local = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
        if not (parts.scheme == "https" or local) or not parts.hostname or "@" in parts.netloc or parts.query or parts.fragment:
            raise ValueError("base_url must be a plain https address, or http on this machine")
        super().__init__(name, model, f"{base_url}/chat/completions", key_env, effort, timeout, transport)

    @staticmethod
    def _call_ids(message):
        return [call["id"] for call in message.get("tool_calls") or []]

    def _messages(self, message):
        if message["role"] == "user":
            return [{"role": "user", "content": message["text"]}]
        if message["role"] == "tool":  # there is no error flag; the content says it
            return [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in message["results"]]
        content = self._replayed(message)
        if content is None:
            content = {"content": message["text"]}
            if message["tool_calls"]:
                content["tool_calls"] = [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in message["tool_calls"]]
        return [{"role": "assistant", **content}]

    def _body(self, request):
        messages = [{"role": "developer" if self._is_openai else "system", "content": request.system}] if request.system else []
        for message in request.messages:
            messages += self._messages(message)
        body = {"model": self.model, "messages": messages}
        body["max_completion_tokens" if self._is_openai else "max_tokens"] = request.max_output_tokens
        if self._is_openai:
            body["service_tier"] = "default"
        if request.tools:
            body["tools"] = [{"type": "function", "function": {
                "name": spec["name"], "description": spec["description"], "parameters": _tool_schema(spec)}}
                for spec in request.tools]
        if request.schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "reply", "strict": True, "schema": request.schema}}
        if self._effort is not None:
            body["reasoning_effort"] = self._effort
        return body

    def _read_usage(self, data):
        if self._is_openai and data.get("service_tier") not in (None, "default"):
            raise _not_standard("another service tier")
        raw = data.get("usage")

        def count():
            details = raw.get("prompt_tokens_details") or {}
            written, read = details.get("cache_write_tokens") or 0, details.get("cached_tokens") or 0
            return {"input_tokens": raw["prompt_tokens"] - written - read, "cache_write_tokens": written,
                    "cache_read_tokens": read, "output_tokens": raw["completion_tokens"]}

        return _usage(count)

    def _read_reply(self, data, usage):
        choice = data["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        stop = _OPENAI_STOPS.get(choice["finish_reason"], "other")
        if stop == "end" and calls:
            stop = "tool_calls"
        if message.get("refusal"):
            stop = "refusal"
        kept = {key: message[key] for key in ("content", "refusal", "tool_calls") if message.get(key) is not None}
        return ModelReply(
            text=message.get("content") or message.get("refusal") or "",
            stop_reason=stop,
            usage=usage,
            served_model=data["model"],
            tool_calls=[_tool_use(c["id"], c["function"]["name"], _arguments(c["function"]["arguments"])) for c in calls],
            replay={self._api: {"content": None, **kept}},
        )
