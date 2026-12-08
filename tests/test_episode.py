"""Slice 7: the episode runner and the JSONL transcript format."""

import json
from pathlib import Path

import pytest

from agent_eval_harness.checkers import CITATION_HELP
from agent_eval_harness.energy_data import build_database
from agent_eval_harness.episode import (
    DEFAULT_MAX_OBSERVATION_CHARS,
    DEFAULT_MAX_TURNS,
    END_REASONS,
    TRANSCRIPT_FORMAT,
    TRANSCRIPT_VERSION,
    Agent,
    Answer,
    CallTools,
    EpisodeRun,
    ToolRequest,
    TranscriptFormatError,
    read_transcripts,
    run_episode,
    write_transcripts,
)
from agent_eval_harness.fixture_tools import offline_registry
from agent_eval_harness.tasks import Provenance, Task, load_task_file
from agent_eval_harness.tools import Param, Tool, ToolError, ToolRegistry

ROOT = Path(__file__).resolve().parents[1]
SECRET = "SECRET-ANSWER-7731"


# Small tools and agents used only here


class Echo(Tool):
    name = "echo"
    description = "Return the text it was given."
    parameters = {"text": Param("string", "Text to return.")}

    def run(self, text):
        return {"text": text}


class Refuse(Tool):
    name = "refuse"
    description = "Always refuses."
    parameters = {}

    def run(self):
        raise ToolError("no, not today")


class Big(Tool):
    name = "big"
    description = "Returns a long text."
    parameters = {"n": Param("integer", "Length.")}

    def run(self, n):
        return {"text": "x" * n}


def registry():
    reg = ToolRegistry()
    for tool in (Echo(), Refuse(), Big()):
        reg.register(tool)
    return reg


def make_task(tools=("echo", "refuse", "big")):
    return Task(
        id="demo-1",
        version=1,
        family="demo",
        prompt="Say hello using the echo tool, then answer.",
        tools=tuple(tools),
        checker={"type": "exact", "expect": SECRET},
        provenance=Provenance(origin="synthetic", note=SECRET),
        tags=("secret:" + SECRET.lower(),),
    )


class Script(Agent):
    """Plays a fixed list of actions and keeps a copy of every view it got."""

    name = "script"

    def __init__(self, actions):
        self.actions = list(actions)
        self.seen = []

    def act(self, messages):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.actions.pop(0)


def ticking_clock(step=0.5):
    now = [0.0]

    def clock():
        now[0] += step
        return now[0]

    return clock


def run(actions, **kwargs):
    agent = Script(actions)
    kwargs.setdefault("clock", ticking_clock())
    episode = run_episode(make_task(), agent, registry(), **kwargs)
    return episode, agent


# The loop


def test_defaults_are_sane():
    assert DEFAULT_MAX_TURNS >= 2
    assert DEFAULT_MAX_OBSERVATION_CHARS >= 1000
    assert END_REASONS == ("answered", "turn_limit", "bad_action", "agent_error")


def test_tool_call_then_answer():
    episode, agent = run(
        [CallTools([ToolRequest("echo", {"text": "hello"})]), Answer("hello")]
    )
    assert episode.end_reason == "answered"
    assert episode.final_answer == "hello"
    assert episode.turns == 2
    assert episode.error is None
    roles = [m["role"] for m in episode.messages]
    assert roles == ["task", "agent", "tool", "agent"]
    assert [m["turn"] for m in episode.messages] == [0, 1, 1, 2]
    assert episode.messages[1]["tool_calls"] == [
        {"call_index": 0, "tool": "echo", "arguments": {"text": "hello"}}
    ]
    observation = episode.messages[2]
    assert observation == {
        "role": "tool",
        "turn": 1,
        "call_index": 0,
        "tool": "echo",
        "ok": True,
        "error_kind": None,
        "content": json.dumps({"text": "hello"}, ensure_ascii=False),
        "truncated": False,
    }
    assert episode.messages[3] == {"role": "agent", "turn": 2, "answer": "hello"}
    assert len(episode.tool_calls) == 1
    assert episode.tool_calls[0]["tool"] == "echo"
    assert episode.tool_calls[0]["ok"] is True


def test_agent_sees_the_history_grow():
    _, agent = run([CallTools([ToolRequest("echo", {"text": "a"})]), Answer("a")])
    first, second = agent.seen
    assert [m["role"] for m in first] == ["task"]
    assert [m["role"] for m in second] == ["task", "agent", "tool"]
    task_message = first[0]
    assert task_message["task"]["prompt"] == make_task().prompt
    assert [spec["name"] for spec in task_message["tools"]] == ["echo", "refuse", "big"]
    assert list(task_message) == ["role", "turn", "task", "tools", "instructions"]
    assert task_message["instructions"] == CITATION_HELP


def test_answer_on_first_turn_uses_no_tools():
    episode, _ = run([Answer("no tools needed")])
    assert episode.end_reason == "answered"
    assert episode.turns == 1
    assert episode.tool_calls == ()


def test_several_calls_in_one_turn_keep_their_order():
    episode, _ = run(
        [
            CallTools(
                [
                    ToolRequest("echo", {"text": "one"}),
                    ToolRequest("refuse", {}),
                    ToolRequest("echo", {"text": "two"}),
                ]
            ),
            Answer("done"),
        ]
    )
    tool_messages = [m for m in episode.messages if m["role"] == "tool"]
    assert [m["call_index"] for m in tool_messages] == [0, 1, 2]
    assert [m["ok"] for m in tool_messages] == [True, False, True]
    assert [c["index"] for c in episode.tool_calls] == [0, 1, 2]


def test_tool_errors_become_observations_not_crashes():
    episode, _ = run(
        [
            CallTools(
                [
                    ToolRequest("refuse", {}),
                    ToolRequest("nope", {}),
                    ToolRequest("echo", {"wrong": 1}),
                ]
            ),
            Answer("gave up"),
        ]
    )
    tool_messages = [m for m in episode.messages if m["role"] == "tool"]
    assert [m["error_kind"] for m in tool_messages] == ["tool_error", "unknown_tool", "bad_arguments"]
    assert tool_messages[0]["content"] == "error (tool_error): no, not today"
    assert all(m["ok"] is False for m in tool_messages)
    assert episode.end_reason == "answered"


def test_tool_not_allowed_by_the_task_is_refused():
    agent = Script([CallTools([ToolRequest("big", {"n": 3})]), Answer("x")])
    episode = run_episode(make_task(tools=("echo",)), agent, registry(), clock=ticking_clock())
    assert episode.messages[2]["error_kind"] == "not_allowed"
    assert [spec["name"] for spec in agent.seen[0][0]["tools"]] == ["echo"]


def test_turn_limit():
    actions = [CallTools([ToolRequest("echo", {"text": str(i)})]) for i in range(10)]
    episode, agent = run(actions, max_turns=3)
    assert episode.end_reason == "turn_limit"
    assert episode.turns == 3
    assert episode.final_answer is None
    assert len(agent.seen) == 3
    assert len(episode.tool_calls) == 3


def test_answer_on_the_last_allowed_turn_counts():
    episode, _ = run(
        [CallTools([ToolRequest("echo", {"text": "a"})]), Answer("in time")], max_turns=2
    )
    assert episode.end_reason == "answered"
    assert episode.final_answer == "in time"


@pytest.mark.parametrize(
    "action",
    [
        None,
        "just a string",
        {"answer": "a dict"},
        CallTools([]),
        CallTools(["echo"]),
        Answer(42),
        Answer(None),
    ],
    ids=["none", "str", "dict", "no-calls", "not-a-request", "answer-int", "answer-none"],
)
def test_bad_actions_end_the_episode(action):
    episode, _ = run([action, Answer("never reached")])
    assert episode.end_reason == "bad_action"
    assert episode.final_answer is None
    assert episode.turns == 1
    assert isinstance(episode.error, str) and episode.error
    assert episode.tool_calls == ()


class Boom(Agent):
    name = "boom"

    def act(self, messages):
        raise RuntimeError("api key sk-THIS-MUST-NOT-LEAK")


def test_agent_error_keeps_only_the_exception_type():
    episode = run_episode(make_task(), Boom(), registry(), clock=ticking_clock())
    assert episode.end_reason == "agent_error"
    assert episode.error == "the agent raised RuntimeError"
    assert "sk-THIS" not in json.dumps(episode.to_dict())
    assert episode.turns == 1


def test_long_observations_are_cut_and_marked():
    episode, _ = run(
        [CallTools([ToolRequest("big", {"n": 500})]), Answer("ok")], max_observation_chars=100
    )
    observation = episode.messages[2]
    assert observation["truncated"] is True
    assert len(observation["content"]) == 100
    # the full result stays in the tool call record for the grader
    assert episode.tool_calls[0]["result"] == {"text": "x" * 500}


def test_observation_exactly_at_the_limit_is_not_cut():
    content = json.dumps({"text": "x" * 10}, ensure_ascii=False)
    episode, _ = run(
        [CallTools([ToolRequest("big", {"n": 10})]), Answer("ok")],
        max_observation_chars=len(content),
    )
    assert episode.messages[2]["truncated"] is False
    assert episode.messages[2]["content"] == content


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_turns": 0},
        {"max_turns": True},
        {"max_turns": 2.0},
        {"max_observation_chars": 0},
        {"max_observation_chars": "10"},
    ],
)
def test_limits_are_checked(kwargs):
    with pytest.raises(ValueError):
        run([Answer("x")], **kwargs)


def test_agent_needs_a_name():
    agent = Script([Answer("x")])
    agent.name = ""
    with pytest.raises(ValueError):
        run_episode(make_task(), agent, registry())


def test_task_tool_missing_from_registry_is_an_error():
    with pytest.raises(ValueError):
        run_episode(make_task(tools=("echo", "ghost")), Script([Answer("x")]), registry())


# EpisodeRun: the same loop one turn at a time (slice 11)


def _run_by_hand(actions, **kwargs):
    kwargs.setdefault("clock", ticking_clock())
    run = EpisodeRun(make_task(), "script", registry(), **kwargs)
    for action in actions:
        if run.done:
            break
        run.apply(action)
    return run


@pytest.mark.parametrize(
    "actions,kwargs",
    [
        ([CallTools([ToolRequest("echo", {"text": "hi"})]), Answer("hi")], {}),
        ([CallTools([ToolRequest("refuse", {})])] * 3, {"max_turns": 3}),
        ([CallTools([ToolRequest("big", {"n": 50})]), "not an action"], {"max_observation_chars": 10}),
        ([Answer("at once")], {}),
    ],
)
def test_episode_run_matches_run_episode(actions, kwargs):
    expected, _ = run(list(actions), **dict(kwargs))
    by_hand = _run_by_hand(list(actions), **dict(kwargs))
    assert by_hand.done
    assert by_hand.episode().to_dict() == expected.to_dict()


def test_episode_run_agent_failed_matches_run_episode():
    class Boom(Agent):
        name = "script"

        def act(self, messages):
            raise KeyError("sk-secret")

    expected = run_episode(make_task(), Boom(), registry(), clock=ticking_clock())
    by_hand = EpisodeRun(make_task(), "script", registry(), clock=ticking_clock())
    by_hand.agent_failed(KeyError("sk-secret"))
    assert by_hand.episode().to_dict() == expected.to_dict()
    assert "sk-secret" not in json.dumps(by_hand.episode().to_dict())


def test_episode_run_messages_are_fresh_copies():
    run_ = EpisodeRun(make_task(), "script", registry(), clock=ticking_clock())
    view = run_.messages()
    view[0]["task"]["prompt"] = "changed"
    view.append({"role": "agent", "answer": "forged"})
    assert run_.messages()[0]["task"]["prompt"] == make_task().prompt
    assert len(run_.messages()) == 1
    assert run_.turns == 0 and not run_.done


def test_episode_run_refuses_steps_after_the_end_and_early_records():
    run_ = EpisodeRun(make_task(), "script", registry(), clock=ticking_clock())
    with pytest.raises(RuntimeError, match="not over"):
        run_.episode()
    run_.apply(Answer("done"))
    with pytest.raises(RuntimeError, match="over"):
        run_.apply(Answer("again"))
    with pytest.raises(RuntimeError, match="over"):
        run_.agent_failed(ValueError())
    assert run_.turns == 1


def test_episode_run_checks_its_settings():
    with pytest.raises(ValueError, match="max_turns"):
        EpisodeRun(make_task(), "script", registry(), max_turns=0)
    with pytest.raises(ValueError, match="name"):
        EpisodeRun(make_task(), "", registry())


# What the agent may and may not see


def test_agent_never_sees_checker_provenance_or_tags():
    _, agent = run([CallTools([ToolRequest("echo", {"text": "hi"})]), Answer("hi")])
    seen = json.dumps(agent.seen)
    assert SECRET not in seen
    assert SECRET.lower() not in seen
    assert "checker" not in seen
    assert "provenance" not in seen


def test_agent_cannot_change_the_record_by_editing_its_view():
    class Vandal(Agent):
        name = "vandal"

        def __init__(self):
            self.turn = 0

        def act(self, messages):
            self.turn += 1
            for message in messages:
                message.clear()
            messages.clear()
            if self.turn == 1:
                return CallTools([ToolRequest("echo", {"text": "a"})])
            return Answer("a")

    episode = run_episode(make_task(), Vandal(), registry(), clock=ticking_clock())
    assert [m["role"] for m in episode.messages] == ["task", "agent", "tool", "agent"]
    assert episode.messages[0]["task"]["id"] == "demo-1"


def test_mutating_request_arguments_after_the_call_does_not_change_the_record():
    arguments = {"text": "before"}
    episode, _ = run([CallTools([ToolRequest("echo", arguments)]), Answer("x")])
    arguments["text"] = "after"
    assert episode.messages[1]["tool_calls"][0]["arguments"] == {"text": "before"}


# The transcript record and the JSONL format


def test_record_fields_and_timing():
    episode, _ = run([Answer("x")], clock=ticking_clock(0.25))
    record = episode.to_dict()
    assert list(record) == [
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
    ]
    assert record["format"] == TRANSCRIPT_FORMAT
    assert record["format_version"] == TRANSCRIPT_VERSION == 2
    assert record["task"] == {"id": "demo-1", "family": "demo", "version": 1}
    assert record["agent"] == "script"
    assert record["limits"] == {
        "max_turns": DEFAULT_MAX_TURNS,
        "max_observation_chars": DEFAULT_MAX_OBSERVATION_CHARS,
    }
    assert record["duration_s"] == 0.25
    json.dumps(record, allow_nan=False)


def test_same_agent_same_task_same_record():
    def once():
        actions = [CallTools([ToolRequest("echo", {"text": "a"}), ToolRequest("refuse", {})]), Answer("a")]
        episode, _ = run(actions)
        return episode.to_dict()

    assert once() == once()


def test_write_and_read_round_trip(tmp_path):
    first, _ = run([CallTools([ToolRequest("echo", {"text": "héllo"})]), Answer("héllo")])
    second, _ = run([Answer("x")], max_turns=1)
    path = tmp_path / "out.jsonl"
    write_transcripts(path, [first, second])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "héllo" in lines[0]
    records = read_transcripts(path)
    assert records == [first.to_dict(), second.to_dict()]


def test_write_refuses_to_overwrite(tmp_path):
    episode, _ = run([Answer("x")])
    path = tmp_path / "out.jsonl"
    write_transcripts(path, [episode])
    with pytest.raises(FileExistsError):
        write_transcripts(path, [episode])


def _write_lines(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _good_record():
    episode, _ = run([Answer("x")])
    return episode.to_dict()


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.update(format="something/else"), "format"),
        (lambda r: r.update(format_version=1), "format_version"),
        (lambda r: r.update(format_version=3), "format_version"),
        (lambda r: r.update(format_version="2"), "format_version"),
        (lambda r: r.update(format_version=True), "format_version"),
        (lambda r: r.update(format_version=2.0), "format_version"),
        (lambda r: r.pop("turns"), "missing"),
        (lambda r: r.update(extra=1), "unknown"),
        (lambda r: r.update(end_reason="won"), "end_reason"),
    ],
    ids=["format", "version-1", "version-3", "version-text", "version-bool", "version-float", "missing-key", "unknown-key", "end-reason"],
)
def test_read_rejects_bad_records(tmp_path, change, message):
    record = _good_record()
    change(record)
    path = tmp_path / "bad.jsonl"
    _write_lines(path, [_good_record(), record])
    with pytest.raises(TranscriptFormatError, match=f"line 2: .*{message}"):
        read_transcripts(path)


@pytest.mark.parametrize("text", ["not json\n", "[1, 2]\n", "\n"], ids=["not-json", "list", "blank"])
def test_read_rejects_lines_that_are_not_records(tmp_path, text):
    path = tmp_path / "bad.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(TranscriptFormatError, match="line 1"):
        read_transcripts(path)


# End to end on a real energy task, with the network blocked


def test_energy_task_end_to_end(tmp_path):
    tasks = {t.id: t for t in load_task_file(ROOT / "tasks" / "energy" / "v1.yaml").tasks}
    task = next(t for t in tasks.values() if "run_sql" in t.tools and t.checker.get("sql_checks"))
    db = tmp_path / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    reg = offline_registry(ROOT / "data", db)
    agent = Script(
        [
            CallTools([ToolRequest("run_sql", {"query": "SELECT COUNT(*) AS n FROM energy"})]),
            Answer("I counted the rows."),
        ]
    )
    episode = run_episode(task, agent, reg)
    assert episode.end_reason == "answered"
    call = episode.tool_calls[0]
    assert call["tool"] == "run_sql"
    assert call["ok"] is True, call["error"]
    out = tmp_path / "energy.jsonl"
    write_transcripts(out, [episode])
    assert read_transcripts(out)[0]["task"]["id"] == task.id
    seen = json.dumps(agent.seen)
    assert "sql_checks" not in seen
    assert task.checker["reference"] not in seen
    assert task.checker["sql_checks"][0]["sql"] not in seen
