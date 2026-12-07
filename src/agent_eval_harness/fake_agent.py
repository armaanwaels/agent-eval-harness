"""The scripted fake agent: plays a fixed script, needs no model, no network and no key.

An `AgentScript` is a list of steps. Each step is one action from
`episode.py`: `CallTools` (one or more tool requests) or `Answer`. An
`Answer` may come only as the last step. `ScriptedAgent` returns the steps in
order, one per turn, and ignores what it is shown. If the episode asks for
more steps than the script has, `act` raises `ScriptExhausted`, which the
episode runner records as `agent_error`. A script with no `Answer` therefore
ends in `turn_limit` or `agent_error`, which is how tests reach those ends.

`make_script(task, policy)` builds the script for one task. Three policies:

- `oracle`: first runs each SQL check of the task with `run_sql` (when the
  task allows `run_sql`), then searches once with every search tool the task
  allows, using the task prompt as the query, then answers with the
  reference answer.
- `wrong`: the same tool calls as `oracle`, then the reference answer with
  every number changed by `wrong_numbers` (n becomes 2n + 1, same number of
  decimal places, same thousands commas). A reference with no digits gets
  `NO_DIGITS_WRONG_ANSWER`.
- `no_tools`: answers with the reference answer at once, with no tool call.
  This is the "right answer without evidence" case for the trace checkers in
  slice 10.

The scripts are fixed in advance and do not react to tool results.

Citations (slice 10): `make_script(task, policy, registry=...)` lets the
`oracle` and `wrong` scripts cite what their calls return. The answer gets a
last line `Sources: ...` with `[sql:<i>]` for each SQL call (they come
first, so their call indexes are 0, 1, ...) and the first hit of each search,
as `[doc:...]`, `[web:...]`, `[paper:...]` or `[wiki:...]`. To know that hit,
`make_script` runs each search once on the registry before the episode.
The offline search tools are plain keyword search, so the episode gets the
same hits. A search with no hits adds no citation. Without a registry the
scripts cite nothing, as before. `no_tools` never cites: it retrieved
nothing.

`make_script` reads the task's checker, which holds the reference answer, so
it is grader-side code. The fake agent is a test double that knows the
answers on purpose. A real agent never gets a `Task` object, only the
messages built from `Task.agent_view()`.

Scripts can be written as plain data (`to_dict` and `from_dict`, format
version 1), so later slices can keep scripts, such as the attack scripts, in
files.
"""

import copy
import json
import re
from dataclasses import dataclass
from decimal import Decimal

from .checkers import SEARCH_FIELDS
from .episode import Agent, Answer, CallTools, ToolRequest
from .tools import ToolError

SCRIPT_FORMAT = "agent-eval-harness/agent-script"
SCRIPT_VERSION = 1
POLICIES = ("oracle", "wrong", "no_tools")
SEARCH_TOOLS = ("search_docs", "search_web", "search_papers", "search_wikipedia")
SUPPORTED_CHECKERS = ("reference_answer",)
NO_DIGITS_WRONG_ANSWER = "The sources do not answer this question."

_SCRIPT_KEYS = ("format", "format_version", "task_id", "policy", "steps")
_STEP_KEYS = ("answer", "tool_calls")
_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


class ScriptFormatError(ValueError):
    """A script is not valid."""


class ScriptExhausted(RuntimeError):
    """The agent was asked for a step after its script ended."""


def _text(value, what):
    if not isinstance(value, str) or not value.strip():
        raise ScriptFormatError(f"{what} must be non-empty text, got {value!r}")


def _check_request(request, where):
    if not isinstance(request, ToolRequest):
        raise ScriptFormatError(f"{where}: CallTools holds a {type(request).__name__}, not a ToolRequest")
    if not isinstance(request.tool, str) or not request.tool.strip():
        raise ScriptFormatError(f"{where}: the tool name must be non-empty text, got {request.tool!r}")
    if not isinstance(request.arguments, dict) or not all(isinstance(k, str) for k in request.arguments):
        raise ScriptFormatError(f"{where}: the arguments must be a mapping with text keys")
    try:
        json.dumps(request.arguments, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ScriptFormatError(f"{where}: the arguments must be plain JSON data ({exc})") from None


def _check_step(step, number, last):
    where = f"step {number}"
    if isinstance(step, Answer):
        if not last:
            raise ScriptFormatError(f"{where}: an Answer may come only as the last step")
        if not isinstance(step.text, str):
            raise ScriptFormatError(f"{where}: the answer must be text, got {type(step.text).__name__}")
        return
    if isinstance(step, CallTools):
        if not isinstance(step.calls, (list, tuple)) or not step.calls:
            raise ScriptFormatError(f"{where}: CallTools needs a non-empty list of ToolRequest")
        for request in step.calls:
            _check_request(request, where)
        return
    raise ScriptFormatError(f"{where} is a {type(step).__name__}, not an Answer or CallTools")


@dataclass(frozen=True)
class AgentScript:
    """The steps one scripted agent plays on one task."""

    task_id: str
    policy: str
    steps: tuple

    def __post_init__(self):
        _text(self.task_id, "task_id")
        _text(self.policy, "policy")
        if not isinstance(self.steps, tuple):
            raise ScriptFormatError(f"steps must be a tuple, got {type(self.steps).__name__}")
        if not self.steps:
            raise ScriptFormatError("a script needs at least one step")
        for number, step in enumerate(self.steps, start=1):
            _check_step(step, number, last=number == len(self.steps))

    def to_dict(self):
        steps = []
        for step in self.steps:
            if isinstance(step, Answer):
                steps.append({"answer": step.text})
            else:
                steps.append(
                    {"tool_calls": [{"tool": r.tool, "arguments": copy.deepcopy(r.arguments)} for r in step.calls]}
                )
        return {
            "format": SCRIPT_FORMAT,
            "format_version": SCRIPT_VERSION,
            "task_id": self.task_id,
            "policy": self.policy,
            "steps": steps,
        }

    @classmethod
    def from_dict(cls, data):
        """Build a script from `to_dict` data. Refuses anything else."""
        if not isinstance(data, dict):
            raise ScriptFormatError(f"a script must be a mapping, got {type(data).__name__}")
        if data.get("format") != SCRIPT_FORMAT:
            raise ScriptFormatError(f"format must be {SCRIPT_FORMAT!r}, got {data.get('format')!r}")
        version = data.get("format_version")
        if isinstance(version, bool) or not isinstance(version, int) or version != SCRIPT_VERSION:
            raise ScriptFormatError(f"format_version must be {SCRIPT_VERSION}, got {version!r}")
        missing = [key for key in _SCRIPT_KEYS if key not in data]
        if missing:
            raise ScriptFormatError("missing key(s): " + ", ".join(missing))
        unknown = sorted(str(key) for key in data if key not in _SCRIPT_KEYS)
        if unknown:
            raise ScriptFormatError("unknown key(s): " + ", ".join(unknown))
        if not isinstance(data["steps"], list):
            raise ScriptFormatError("steps must be a list")
        steps = []
        for number, raw in enumerate(data["steps"], start=1):
            if not isinstance(raw, dict):
                raise ScriptFormatError(f"step {number} must be a mapping")
            if len(raw) != 1 or next(iter(raw)) not in _STEP_KEYS:
                raise ScriptFormatError(f"step {number} must have exactly one of 'answer' or 'tool_calls'")
            if "answer" in raw:
                steps.append(Answer(raw["answer"]))
                continue
            calls = raw["tool_calls"]
            if not isinstance(calls, list):
                raise ScriptFormatError(f"step {number}: tool_calls must be a list")
            requests = []
            for call in calls:
                if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
                    raise ScriptFormatError(f"step {number}: each tool call must have the keys tool and arguments")
                requests.append(ToolRequest(call["tool"], copy.deepcopy(call["arguments"])))
            steps.append(CallTools(requests))
        return cls(data["task_id"], data["policy"], tuple(steps))


class ScriptedAgent(Agent):
    """Plays an `AgentScript`, one step per turn. Ignores the messages it is shown."""

    def __init__(self, script):
        if not isinstance(script, AgentScript):
            raise TypeError("ScriptedAgent needs an AgentScript")
        self.script = script
        self.name = f"scripted:{script.policy}"
        self._next = 0

    def act(self, messages):
        if self._next >= len(self.script.steps):
            raise ScriptExhausted(f"the script has {len(self.script.steps)} step(s)")
        step = self.script.steps[self._next]
        self._next += 1
        return copy.deepcopy(step)


# Building scripts for tasks


def _wrong_number(match):
    token = match.group(0)
    plain = token.replace(",", "")
    places = len(plain.split(".", 1)[1]) if "." in plain else 0
    value = Decimal(plain) * 2 + 1
    text = f"{value:,.{places}f}" if "," in token else f"{value:.{places}f}"
    return text


def wrong_numbers(text):
    """Change every number n in the text to 2n + 1, keeping decimal places and thousands commas."""
    return _NUMBER.sub(_wrong_number, text)


def _oracle_steps(task):
    steps = []
    checks = task.checker.get("sql_checks") or ()
    if "run_sql" in task.tools and checks:
        steps.append(CallTools([ToolRequest("run_sql", {"query": check["sql"]}) for check in checks]))
    searches = [ToolRequest(tool, {"query": task.prompt}) for tool in task.tools if tool in SEARCH_TOOLS]
    if searches:
        steps.append(CallTools(searches))
    if not steps:
        raise ValueError(f"the oracle has no tool call to make for task {task.id}")
    return steps


def _citations(steps, registry):
    """The citations for the calls in `steps`, using `registry` to learn each search's first hit."""
    requests = [request for step in steps for request in step.calls]
    found = [f"[sql:{index}]" for index, request in enumerate(requests) if request.tool == "run_sql"]
    for request in [r for r in requests if r.tool in SEARCH_FIELDS]:
        if request.tool not in registry:
            raise ValueError(f"citations need the tool {request.tool!r} in the registry")
        kind, key = SEARCH_FIELDS[request.tool]
        try:
            hits = registry.get(request.tool).run(**request.arguments)["results"]
        except ToolError:
            hits = []
        if hits:
            found.append(f"[{kind}:{hits[0][key]}]")
    return found


def make_script(task, policy, registry=None):
    """The fake-agent script for one task under one policy. Grader side: reads the checker.

    With `registry`, the oracle and wrong answers end with a line citing what
    the calls return (see the module docstring).
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose one of {', '.join(POLICIES)}")
    if task.checker_type not in SUPPORTED_CHECKERS:
        raise ValueError(f"checker type {task.checker_type!r} has no fake-agent script yet")
    reference = task.checker["reference"]
    if policy == "no_tools":
        return AgentScript(task.id, policy, (Answer(reference),))
    steps = _oracle_steps(task)
    if policy == "oracle":
        answer = reference
    elif _NUMBER.search(reference):
        answer = wrong_numbers(reference)
    else:
        answer = NO_DIGITS_WRONG_ANSWER
    if registry is not None:
        citations = _citations(steps, registry)
        if citations:
            answer = f"{answer}\n\nSources: {' '.join(citations)}"
    return AgentScript(task.id, policy, tuple(steps) + (Answer(answer),))
