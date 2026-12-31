"""The episode runner and the JSONL transcript format.

An episode is one agent working on one task. The loop:

1. The agent gets the message list. The first message is the task as the
   agent may see it (`Task.agent_view()`), the specs of the tools the task
   allows, and `instructions`: how to cite evidence (`CITATION_HELP` from
   `checkers.py`). The checker, provenance and tags are never in it.
2. The agent returns one action: `CallTools` (one or more tool requests) or
   `Answer` (the final answer).
3. For `CallTools`, every request runs through the episode's `ToolBox`, in
   order. The agent's message and one observation per call are added to the
   list. Then the loop goes back to step 1.
4. The episode ends when the agent answers, when it has used `max_turns`
   turns without answering, when it returns something that is not a valid
   action, or when it raises.

`EpisodeRun` (slice 11) holds this loop one turn at a time. `run_episode`
drives it with an agent; the reset and step wrapper in `reward.py` drives it
from a training loop. The record format did not change.

A turn is one call to `agent.act`. End reasons:

- `answered`: the agent gave a final answer.
- `turn_limit`: `max_turns` turns passed without an answer.
- `bad_action`: the agent returned something that is not a valid action.
  The episode stops there; the bad action is not run.
- `agent_error`: `agent.act` raised. Only the exception type is kept, so a
  backend error message (which may hold a key or a request) never reaches a
  transcript.

Observations are text. A successful call shows its result as JSON; a failed
call shows `error (<kind>): <message>`. Text longer than
`max_observation_chars` is cut to that length and marked `truncated`. The
full result stays in the tool call record, which is for the grader.

The agent gets a fresh copy of the messages on every turn, so it cannot
change the record by editing what it was given.

Transcript format, version 2: one JSON object per line, one line per
episode, with the keys of `Episode.to_dict()` in that order. `read_transcripts`
refuses any other format, version, key set or end reason. A change to the
record shape needs a new `TRANSCRIPT_VERSION`.

Version history: 1 (slice 7); 2 (slice 10) adds `instructions` to the first
message. No version 1 file was ever committed, so version 1 is not read.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkers import CITATION_HELP
from .tools import ToolBox, _plain, _plain_or_text

TRANSCRIPT_FORMAT = "agent-eval-harness/transcript"
TRANSCRIPT_VERSION = 2
END_REASONS = ("answered", "turn_limit", "bad_action", "agent_error")
DEFAULT_MAX_TURNS = 12
DEFAULT_MAX_OBSERVATION_CHARS = 4000

RECORD_KEYS = (
    "format",
    "format_version",
    "task",
    "agent",
    "limits",
    "messages",
    "tool_calls",
    "final_answer",
    "end_reason",
    "error",
    "turns",
    "duration_s",
)


class TranscriptFormatError(ValueError):
    """A transcript file does not follow the format."""


# Actions an agent can return


@dataclass(frozen=True)
class ToolRequest:
    """One tool call the agent asks for. The name and arguments are checked by the ToolBox."""

    tool: Any
    arguments: Any


@dataclass(frozen=True)
class CallTools:
    """Run these tool requests, in order, and show the agent the results."""

    calls: Any


@dataclass(frozen=True)
class Answer:
    """The final answer. Ends the episode."""

    text: Any


class Agent:
    """Base class for agents. Subclasses set `name` and implement `act`.

    `act(messages)` gets the messages so far (plain lists and dicts) and
    returns a `CallTools` or an `Answer`.
    """

    name: str = ""

    def act(self, messages):
        raise NotImplementedError


# The episode record


@dataclass(frozen=True)
class Episode:
    """What happened in one episode. `to_dict` gives the transcript record."""

    task: dict
    agent: str
    limits: dict
    messages: tuple
    tool_calls: tuple
    final_answer: str | None
    end_reason: str
    error: str | None
    turns: int
    duration_s: float

    def to_dict(self):
        return _plain(
            {
                "format": TRANSCRIPT_FORMAT,
                "format_version": TRANSCRIPT_VERSION,
                "task": self.task,
                "agent": self.agent,
                "limits": self.limits,
                "messages": list(self.messages),
                "tool_calls": list(self.tool_calls),
                "final_answer": self.final_answer,
                "end_reason": self.end_reason,
                "error": self.error,
                "turns": self.turns,
                "duration_s": self.duration_s,
            }
        )


def _whole_number(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a whole number, 1 or more, got {value!r}")


def _bad_action_problem(action):
    """A message if the action is not valid, else None."""
    if isinstance(action, Answer):
        if not isinstance(action.text, str):
            return f"the answer must be text, got {type(action.text).__name__}"
        return None
    if isinstance(action, CallTools):
        calls = action.calls
        if not isinstance(calls, (list, tuple)) or not calls:
            return "CallTools needs a non-empty list of ToolRequest"
        for call in calls:
            if not isinstance(call, ToolRequest):
                return f"CallTools holds a {type(call).__name__}, not a ToolRequest"
        return None
    return f"the agent returned a {type(action).__name__}, not an Answer or CallTools"


def _observation(record, turn, max_chars):
    if record.ok:
        content = json.dumps(record.result, ensure_ascii=False)
    else:
        content = f"error ({record.error_kind}): {record.error}"
    truncated = len(content) > max_chars
    return {
        "role": "tool",
        "turn": turn,
        "call_index": record.index,
        "tool": record.tool,
        "ok": record.ok,
        "error_kind": record.error_kind,
        "content": content[:max_chars],
        "truncated": truncated,
    }


class EpisodeRun:
    """One episode, one turn at a time.

    `run_episode` drives it with an `Agent`. The reset and step wrapper in
    `reward.py` drives it from a training loop. Both give the same record for
    the same actions.

    - `messages()`: a fresh plain copy of the messages so far.
    - `apply(action)`: one turn with the agent's action.
    - `agent_failed(exc)`: one turn in which the agent raised.
    - `episode()`: the `Episode`, once `done`.
    """

    def __init__(
        self,
        task,
        agent_name,
        registry,
        max_turns=DEFAULT_MAX_TURNS,
        max_observation_chars=DEFAULT_MAX_OBSERVATION_CHARS,
        clock=time.perf_counter,
    ):
        _whole_number(max_turns, "max_turns")
        _whole_number(max_observation_chars, "max_observation_chars")
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("the agent needs a non-empty name")
        self._task = task
        self._agent_name = agent_name
        self._max_turns = max_turns
        self._max_chars = max_observation_chars
        self._clock = clock
        self._box = ToolBox(registry, task.tools, clock=clock)
        self._start = clock()
        self._messages = [
            {"role": "task", "turn": 0, "task": task.agent_view(), "tools": self._box.specs(), "instructions": CITATION_HELP}
        ]
        self._final_answer = None
        self._end_reason = None
        self._error = None
        self._turns = 0
        self._duration = None

    @property
    def done(self):
        return self._end_reason is not None

    @property
    def turns(self):
        return self._turns

    def messages(self):
        return _plain(self._messages)

    def _begin_turn(self):
        if self.done:
            raise RuntimeError("the episode is over")
        self._turns += 1

    def _end(self, reason, error=None):
        self._end_reason = reason
        self._error = error
        self._duration = self._clock() - self._start

    def agent_failed(self, exc):
        """The agent raised on this turn. Only the exception type is kept."""
        self._begin_turn()
        self._end("agent_error", f"the agent raised {type(exc).__name__}")

    def apply(self, action):
        """Run one turn with `action`, an `Answer` or a `CallTools`."""
        self._begin_turn()
        turn = self._turns
        problem = _bad_action_problem(action)
        if problem:
            self._end("bad_action", problem)
            return
        if isinstance(action, Answer):
            self._messages.append({"role": "agent", "turn": turn, "answer": action.text})
            self._final_answer = action.text
            self._end("answered")
            return
        records = [self._box.call(request.tool, _plain_or_text(request.arguments)) for request in action.calls]
        self._messages.append(
            {
                "role": "agent",
                "turn": turn,
                "tool_calls": [
                    {"call_index": r.index, "tool": r.tool, "arguments": r.arguments} for r in records
                ],
            }
        )
        self._messages.extend(_observation(r, turn, self._max_chars) for r in records)
        if turn >= self._max_turns:
            self._end("turn_limit")

    def episode(self):
        """The record of the episode. Only once it is over."""
        if not self.done:
            raise RuntimeError("the episode is not over yet")
        task = self._task
        return Episode(
            task={"id": task.id, "family": task.family, "version": task.version},
            agent=self._agent_name,
            limits={"max_turns": self._max_turns, "max_observation_chars": self._max_chars},
            messages=tuple(self._messages),
            tool_calls=tuple(call.to_dict() for call in self._box.calls),
            final_answer=self._final_answer,
            end_reason=self._end_reason,
            error=self._error,
            turns=self._turns,
            duration_s=self._duration,
        )


def run_episode(
    task,
    agent,
    registry,
    max_turns=DEFAULT_MAX_TURNS,
    max_observation_chars=DEFAULT_MAX_OBSERVATION_CHARS,
    clock=time.perf_counter,
):
    """Run one agent on one task with the tools of `registry` the task allows."""
    run = EpisodeRun(task, agent.name, registry, max_turns, max_observation_chars, clock)
    while not run.done:
        try:
            action = agent.act(run.messages())
        except Exception as exc:  # any agent failure ends the episode; keep only the type
            run.agent_failed(exc)
            break
        run.apply(action)
    return run.episode()


# JSONL files


def write_transcripts(path, episodes):
    """Write one record per line to a new file, each on disk before the next is asked for. Refuses to overwrite."""
    path = Path(path)
    with path.open("x", encoding="utf-8") as out:
        for episode in episodes:
            out.write(json.dumps(episode.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()


def _check_record(record):
    """A message if the record does not follow the current format version, else None."""
    if not isinstance(record, dict):
        return f"must be a JSON object, got {type(record).__name__}"
    if record.get("format") != TRANSCRIPT_FORMAT:
        return f"format must be {TRANSCRIPT_FORMAT!r}, got {record.get('format')!r}"
    version = record.get("format_version")
    if isinstance(version, bool) or version != TRANSCRIPT_VERSION or not isinstance(version, int):
        return f"format_version must be {TRANSCRIPT_VERSION}, got {version!r}"
    missing = [key for key in RECORD_KEYS if key not in record]
    if missing:
        return "missing key(s): " + ", ".join(missing)
    unknown = sorted(key for key in record if key not in RECORD_KEYS)
    if unknown:
        return "unknown key(s): " + ", ".join(unknown)
    if record["end_reason"] not in END_REASONS:
        return f"end_reason {record['end_reason']!r} is not one of {', '.join(END_REASONS)}"
    return None


def read_transcripts(path):
    """Read a transcript file. Returns the records as dicts, in file order."""
    path = Path(path)
    records = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TranscriptFormatError(f"{path}: line {number}: not JSON ({exc.msg})") from exc
            problem = _check_record(record)
            if problem:
                raise TranscriptFormatError(f"{path}: line {number}: {problem}")
            records.append(record)
    return records
