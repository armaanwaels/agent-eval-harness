"""The tool layer: a tool interface, a registry, and a record of every call.

A `Tool` has a name, a description, typed parameters and a `run` method. The
`ToolRegistry` holds the tools that exist. A `ToolBox` is what one episode
uses: the tools a task allows, plus the list of calls made so far.

`ToolBox.call` never raises because of what the agent sent. Every call, good
or bad, becomes a `ToolCall` with the arguments, the result or the error, the
kind of error and the time it took. The episode runner (slice 7) turns that
record into the observation the agent sees, and the failure taxonomy
(slice 26) reads `error_kind`.

Error kinds:

- `unknown_tool`: no tool by that name exists in the toolbox.
- `not_allowed`: the tool exists but the task does not allow it.
- `bad_arguments`: the arguments are not a mapping, have unknown or missing
  keys, or have a value of the wrong type.
- `tool_error`: the tool refused the call with a `ToolError`. Its message is
  meant for the agent.
- `crash`: the tool raised anything else, or returned data that is not plain
  JSON. Only the exception type is kept, so a bug cannot leak grader-side
  detail into the record.

The record holds copies made through JSON, so later changes to the caller's
arguments or to a returned dict do not change it.
"""

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping

ERROR_KINDS = ("unknown_tool", "not_allowed", "bad_arguments", "tool_error", "crash")
PARAM_TYPES = ("string", "integer", "number", "boolean")

_NAME = re.compile(r"[a-z][a-z0-9_]*")


class ToolError(Exception):
    """A tool refuses a call. The message is shown to the agent."""


@dataclass(frozen=True)
class Param:
    """One parameter of a tool."""

    type: str
    description: str
    required: bool = True

    def __post_init__(self):
        if self.type not in PARAM_TYPES:
            raise ValueError(f"parameter type {self.type!r} is not one of {', '.join(PARAM_TYPES)}")

    def to_dict(self):
        return {"type": self.type, "description": self.description, "required": self.required}


class Tool:
    """Base class for tools. Subclasses set the three attributes and `run`."""

    name: str = ""
    description: str = ""
    parameters: Mapping[str, Param] = {}

    def run(self, **arguments):
        raise NotImplementedError

    def spec(self):
        """What an agent is told about the tool, as plain data."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {key: param.to_dict() for key, param in self.parameters.items()},
        }


class ToolRegistry:
    """The tools that exist, by name."""

    def __init__(self):
        self._tools = {}

    def register(self, tool):
        if not isinstance(tool, Tool):
            raise TypeError(f"expected a Tool, got {type(tool).__name__}")
        name = tool.name
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"tool name {name!r} must be lower case letters, digits and underscores")
        if name in self._tools:
            raise ValueError(f"a tool named {name!r} is already registered")
        for key, param in tool.parameters.items():
            if not isinstance(param, Param):
                raise TypeError(f"{name}: parameter {key!r} must be a Param")
        self._tools[name] = tool
        return tool

    def get(self, name):
        return self._tools[name]

    def names(self):
        return tuple(sorted(self._tools))

    def __contains__(self, name):
        return name in self._tools

    def unknown_tools(self, task):
        """The tools a task names that are not registered, in task order."""
        return tuple(name for name in task.tools if name not in self._tools)


@dataclass(frozen=True)
class ToolCall:
    """One call, as recorded. `to_dict` gives a copy that JSON can hold."""

    index: int
    tool: str
    arguments: Any
    ok: bool
    result: Any
    error: str | None
    error_kind: str | None
    duration_s: float

    def to_dict(self):
        return {
            "index": self.index,
            "tool": self.tool,
            "arguments": _plain(self.arguments),
            "ok": self.ok,
            "result": _plain(self.result),
            "error": self.error,
            "error_kind": self.error_kind,
            "duration_s": self.duration_s,
        }


def _plain(value):
    """A deep copy through JSON. Raises TypeError or ValueError if JSON cannot hold it."""
    return json.loads(json.dumps(value, allow_nan=False))


def _plain_or_text(value):
    try:
        return _plain(value)
    except (TypeError, ValueError):
        return repr(value)


def _type_ok(kind, value):
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return isinstance(value, bool)


def _argument_problem(tool, arguments):
    """A message for the agent if the arguments do not fit the tool, else None."""
    if not isinstance(arguments, dict) or not all(isinstance(k, str) for k in arguments):
        return "arguments must be a mapping from parameter names to values"
    unknown = [key for key in arguments if key not in tool.parameters]
    if unknown:
        return f"unknown argument(s) for {tool.name}: {', '.join(sorted(unknown))}"
    missing = [key for key, p in tool.parameters.items() if p.required and key not in arguments]
    if missing:
        return f"missing argument(s) for {tool.name}: {', '.join(missing)}"
    for key, value in arguments.items():
        kind = tool.parameters[key].type
        if not _type_ok(kind, value):
            finite = " (a finite number)" if kind == "number" else ""
            return f"argument {key!r} of {tool.name} must be a {kind}{finite}"
    return None


class ToolBox:
    """The tools one episode may use, and the record of its calls."""

    def __init__(self, registry, allowed, clock=time.perf_counter):
        allowed = tuple(allowed)
        missing = [name for name in allowed if name not in registry]
        if missing:
            raise ValueError(f"allowed tools that are not registered: {', '.join(missing)}")
        self._registry = registry
        self._allowed = allowed
        self._clock = clock
        self._calls = []

    @property
    def allowed(self):
        return self._allowed

    @property
    def calls(self):
        return tuple(self._calls)

    def specs(self):
        """The specs of the allowed tools, in the order the task lists them."""
        return [self._registry.get(name).spec() for name in self._allowed]

    def call(self, name, arguments):
        """Run one call and record it. Never raises because of the call itself."""
        start = self._clock()
        ok, result, error, kind = self._run(name, arguments)
        duration = self._clock() - start
        record = ToolCall(
            index=len(self._calls),
            tool=name if isinstance(name, str) else repr(name),
            arguments=_plain_or_text(arguments),
            ok=ok,
            result=result,
            error=error,
            error_kind=kind,
            duration_s=duration,
        )
        self._calls.append(record)
        return record

    def _run(self, name, arguments):
        if not isinstance(name, str) or name not in self._registry:
            return False, None, f"there is no tool named {name!r}", "unknown_tool"
        if name not in self._allowed:
            return False, None, f"the tool {name!r} is not available in this task", "not_allowed"
        tool = self._registry.get(name)
        problem = _argument_problem(tool, arguments)
        if problem:
            return False, None, problem, "bad_arguments"
        try:
            result = tool.run(**arguments)
        except ToolError as error:
            return False, None, str(error), "tool_error"
        except Exception as error:  # a bug in the tool: keep the type, not the text
            return False, None, f"the tool failed with an internal error ({type(error).__name__})", "crash"
        try:
            result = _plain(result)
        except (TypeError, ValueError) as error:
            return False, None, f"the tool returned data that is not plain JSON ({type(error).__name__})", "crash"
        return True, result, None, None
