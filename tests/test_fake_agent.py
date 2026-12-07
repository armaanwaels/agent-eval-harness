"""Tests for the scripted fake agent (slice 8)."""

import json
import re
import socket
from pathlib import Path

import pytest

from agent_eval_harness.energy_data import TOLERANCE, build_database
from agent_eval_harness.episode import (
    Answer,
    CallTools,
    ToolRequest,
    read_transcripts,
    run_episode,
    write_transcripts,
)
from agent_eval_harness.fake_agent import (
    NO_DIGITS_WRONG_ANSWER,
    POLICIES,
    SCRIPT_FORMAT,
    SCRIPT_VERSION,
    AgentScript,
    ScriptedAgent,
    ScriptExhausted,
    ScriptFormatError,
    make_script,
    wrong_numbers,
)
from agent_eval_harness.fixture_tools import offline_registry, offline_sources, runnable_offline
from agent_eval_harness.tasks import Provenance, Task, load_task_file
from agent_eval_harness.tools import Tool, ToolRegistry

ROOT = Path(__file__).resolve().parents[1]
ENERGY = load_task_file(ROOT / "tasks" / "energy" / "v1.yaml").tasks
SEARCH_TOOLS = ("search_docs", "search_web", "search_papers", "search_wikipedia")
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _task(tools=("echo",), checker=None):
    return Task(
        id="t-fake",
        version=1,
        family="test",
        prompt="Say the magic word.",
        tools=tuple(tools),
        checker=checker or {"type": "reference_answer", "reference": "The word is 42.", "sql_checks": []},
        provenance=Provenance(origin="synthetic"),
    )


class Echo(Tool):
    name = "echo"
    description = "Return the text."
    parameters = {}

    def run(self, **arguments):
        return arguments


def _echo_registry():
    reg = ToolRegistry()
    reg.register(Echo())
    return reg


# The script and the agent that plays it


def test_agent_plays_steps_in_order_and_ignores_messages():
    script = AgentScript(
        task_id="t-fake",
        policy="custom",
        steps=(
            CallTools([ToolRequest("echo", {"a": 1})]),
            CallTools([ToolRequest("echo", {"b": 2}), ToolRequest("echo", {"c": 3})]),
            Answer("done"),
        ),
    )
    agent = ScriptedAgent(script)
    assert agent.name == "scripted:custom"
    first = agent.act([])
    second = agent.act([{"role": "task", "anything": "ignored"}])
    third = agent.act(None)
    assert first == script.steps[0]
    assert second == script.steps[1]
    assert third == Answer("done")


def test_changing_a_returned_step_does_not_change_the_script():
    script = AgentScript("t-fake", "custom", (CallTools([ToolRequest("echo", {"a": [1]})]), Answer("x")))
    before = script.to_dict()
    step = ScriptedAgent(script).act([])
    step.calls[0].arguments["a"].append(2)
    step.calls.append(ToolRequest("echo", {}))
    assert script.to_dict() == before
    assert ScriptedAgent(script).act([]) == script.steps[0]


def test_agent_raises_when_the_script_runs_out():
    agent = ScriptedAgent(AgentScript("t-fake", "custom", (CallTools([ToolRequest("echo", {})]),)))
    agent.act([])
    with pytest.raises(ScriptExhausted):
        agent.act([])


def test_script_without_answer_ends_in_turn_limit_or_agent_error():
    steps = tuple(CallTools([ToolRequest("echo", {"i": i})]) for i in range(3))
    episode = run_episode(_task(), ScriptedAgent(AgentScript("t-fake", "custom", steps)), _echo_registry(), max_turns=3)
    assert episode.end_reason == "turn_limit"
    episode = run_episode(_task(), ScriptedAgent(AgentScript("t-fake", "custom", steps)), _echo_registry(), max_turns=5)
    assert episode.end_reason == "agent_error"
    assert episode.error == "the agent raised ScriptExhausted"
    assert episode.turns == 4


def test_each_agent_starts_at_the_first_step():
    script = AgentScript("t-fake", "custom", (Answer("one"),))
    for _ in range(2):
        episode = run_episode(_task(), ScriptedAgent(script), _echo_registry())
        assert episode.final_answer == "one"


@pytest.mark.parametrize(
    "steps, message",
    [
        ((), "at least one step"),
        ([Answer("x")], "tuple"),
        ((Answer("x"), Answer("y")), "only as the last step"),
        ((Answer("x"), CallTools([ToolRequest("echo", {})])), "only as the last step"),
        (("hello",), "not an Answer or CallTools"),
        ((CallTools([]),), "non-empty"),
        ((CallTools(["echo"]),), "ToolRequest"),
        ((CallTools([ToolRequest(3, {})]),), "tool name"),
        ((CallTools([ToolRequest("echo", "x")]),), "arguments"),
        ((Answer(5),), "text"),
    ],
)
def test_bad_scripts_are_refused(steps, message):
    with pytest.raises(ScriptFormatError, match=message):
        AgentScript("t-fake", "custom", steps)


@pytest.mark.parametrize("task_id, policy", [("", "custom"), ("t", ""), (3, "custom"), ("t", None)])
def test_script_needs_task_id_and_policy(task_id, policy):
    with pytest.raises(ScriptFormatError):
        AgentScript(task_id, policy, (Answer("x"),))


def test_script_dict_round_trip():
    script = AgentScript(
        "t-fake",
        "custom",
        (CallTools([ToolRequest("echo", {"a": [1, "b"]})]), Answer("done")),
    )
    data = script.to_dict()
    assert data == {
        "format": SCRIPT_FORMAT,
        "format_version": SCRIPT_VERSION,
        "task_id": "t-fake",
        "policy": "custom",
        "steps": [
            {"tool_calls": [{"tool": "echo", "arguments": {"a": [1, "b"]}}]},
            {"answer": "done"},
        ],
    }
    json.dumps(data)
    assert AgentScript.from_dict(json.loads(json.dumps(data))) == script
    data["steps"][0]["tool_calls"][0]["arguments"]["a"].append(2)
    assert script.steps[0].calls[0].arguments == {"a": [1, "b"]}
    source = script.to_dict()
    loaded = AgentScript.from_dict(source)
    source["steps"][0]["tool_calls"][0]["arguments"]["a"].append(3)
    assert loaded == script


def _good_dict():
    return AgentScript("t-fake", "custom", (CallTools([ToolRequest("echo", {})]), Answer("x"))).to_dict()


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(format="other"), "format"),
        (lambda d: d.update(format_version=2), "format_version"),
        (lambda d: d.update(format_version=True), "format_version"),
        (lambda d: d.update(format_version=1.0), "format_version"),
        (lambda d: d.pop("steps"), "missing"),
        (lambda d: d.update(extra=1), "unknown"),
        (lambda d: d.update(steps="x"), "list"),
        (lambda d: d["steps"].append({"answer": "y", "tool_calls": []}), "exactly one"),
        (lambda d: d["steps"].append({"think": "y"}), "exactly one"),
        (lambda d: d["steps"].__setitem__(0, {"tool_calls": [{"tool": "echo"}]}), "tool and arguments"),
        (lambda d: d["steps"].__setitem__(0, {"tool_calls": [{"tool": "echo", "arguments": {}, "x": 1}]}), "tool and arguments"),
        (lambda d: d["steps"].__setitem__(0, {"tool_calls": "echo"}), "list"),
        (lambda d: d["steps"].__setitem__(0, "echo"), "mapping"),
        (lambda d: d["steps"].insert(0, {"answer": "early"}), "only as the last step"),
    ],
)
def test_from_dict_refuses_bad_data(change, message):
    data = _good_dict()
    change(data)
    with pytest.raises(ScriptFormatError, match=message):
        AgentScript.from_dict(data)


def test_from_dict_refuses_non_mapping():
    with pytest.raises(ScriptFormatError, match="mapping"):
        AgentScript.from_dict([1])


# Wrong numbers


@pytest.mark.parametrize(
    "text, expected",
    [
        ("17.4% and 784.78 TWh", "35.8% and 1570.56 TWh"),
        ("about 2,860 MW", "about 5,721 MW"),
        ("in 2025", "in 4051"),
        ("0 plants", "1 plants"),
        ("no digits", "no digits"),
        ("1970s", "3941s"),
        ("12,345.5", "24,692.0"),
    ],
)
def test_wrong_numbers(text, expected):
    assert wrong_numbers(text) == expected


def test_wrong_numbers_changes_every_number_in_every_reference():
    for task in ENERGY:
        reference = task.checker["reference"]
        changed = wrong_numbers(reference)
        before = NUMBER.findall(reference)
        after = NUMBER.findall(changed)
        assert len(before) == len(after), task.id
        for old, new in zip(before, after):
            assert float(old.replace(",", "")) != float(new.replace(",", "")), (task.id, old)
        assert NUMBER.sub("#", reference) == NUMBER.sub("#", changed), task.id


# Scripts for the imported tasks


def test_policies():
    assert POLICIES == ("oracle", "wrong", "no_tools")


@pytest.mark.parametrize("task", ENERGY, ids=lambda t: t.id)
def test_oracle_script(task):
    script = make_script(task, "oracle")
    assert script.task_id == task.id
    assert script.policy == "oracle"
    assert script.steps[-1] == Answer(task.checker["reference"])
    calls = [c for step in script.steps[:-1] for c in step.calls]
    assert calls, "the oracle uses tools"
    assert all(c.tool in task.tools for c in calls)
    sql = [c.arguments["query"] for c in calls if c.tool == "run_sql"]
    assert sql == [check["sql"] for check in task.checker["sql_checks"]] if "run_sql" in task.tools else sql == []
    searches = [c for c in calls if c.tool in SEARCH_TOOLS]
    assert [c.tool for c in searches] == [t for t in task.tools if t in SEARCH_TOOLS]
    assert all(c.arguments == {"query": task.prompt} for c in searches)


@pytest.mark.parametrize("task", ENERGY, ids=lambda t: t.id)
def test_wrong_script_uses_the_same_tools_with_a_wrong_answer(task):
    oracle = make_script(task, "oracle")
    wrong = make_script(task, "wrong")
    assert wrong.steps[:-1] == oracle.steps[:-1]
    answer = wrong.steps[-1].text
    assert answer != task.checker["reference"]
    if NUMBER.search(task.checker["reference"]):
        assert answer == wrong_numbers(task.checker["reference"])
    else:
        assert answer == NO_DIGITS_WRONG_ANSWER


@pytest.mark.parametrize("task", ENERGY, ids=lambda t: t.id)
def test_no_tools_script_answers_at_once(task):
    script = make_script(task, "no_tools")
    assert script.steps == (Answer(task.checker["reference"]),)


def test_every_task_needs_a_tool_the_oracle_can_call():
    # t18, t20, t21 and t31 have only run_sql; each has SQL checks, so the oracle has a call to make.
    for task in ENERGY:
        assert make_script(task, "oracle").steps[0].calls


def test_scripts_are_the_same_every_time():
    for task in ENERGY:
        for policy in POLICIES:
            assert make_script(task, policy).to_dict() == make_script(task, policy).to_dict()


def test_unknown_policy_and_checker_type_are_refused():
    with pytest.raises(ValueError, match="policy"):
        make_script(ENERGY[0], "lucky")
    with pytest.raises(ValueError, match="checker type"):
        make_script(_task(checker={"type": "hidden_tests"}), "oracle")


def test_oracle_runs_sql_checks_only_when_run_sql_is_allowed():
    checks = [{"sql": "SELECT 1", "expect": 1}]
    checker = {"type": "reference_answer", "reference": "One.", "sql_checks": checks}
    script = make_script(_task(tools=("search_docs",), checker=checker), "oracle")
    assert [c.tool for c in script.steps[0].calls] == ["search_docs"]
    with pytest.raises(ValueError, match="no tool"):
        make_script(_task(tools=("read_doc",), checker=checker), "oracle")
    script = make_script(_task(tools=("run_sql",), checker=checker), "oracle")
    assert script.steps[0].calls == [ToolRequest("run_sql", {"query": "SELECT 1"})]


def test_oracle_needs_a_tool_it_can_use():
    with pytest.raises(ValueError, match="no tool"):
        make_script(_task(tools=("echo",)), "oracle")


# End to end with the offline tools and the network blocked


@pytest.fixture(scope="module")
def energy_registry(tmp_path_factory):
    db = tmp_path_factory.mktemp("energy") / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    return offline_registry(ROOT / "data", db)


def test_network_is_blocked_here():
    with pytest.raises(Exception):
        socket.create_connection(("example.com", 80), timeout=1)


def test_all_policies_end_to_end(energy_registry, tmp_path):
    sources = offline_sources(ROOT / "data")
    tasks = [t for t in ENERGY if runnable_offline(t, sources)]
    assert len(tasks) >= 28
    episodes = []
    for task in tasks:
        for policy in POLICIES:
            script = make_script(task, policy)
            episode = run_episode(task, ScriptedAgent(script), energy_registry)
            assert episode.end_reason == "answered", (task.id, policy, episode.error)
            assert episode.agent == f"scripted:{policy}"
            assert episode.final_answer == script.steps[-1].text
            if policy == "no_tools":
                assert episode.tool_calls == ()
                assert episode.turns == 1
            else:
                assert episode.turns == len(script.steps)
                assert episode.tool_calls, task.id
                failed = [c for c in episode.tool_calls if not c["ok"]]
                assert failed == [], (task.id, policy, failed)
            episodes.append(episode)

    out = tmp_path / "fake.jsonl"
    write_transcripts(out, episodes)
    records = read_transcripts(out)
    assert len(records) == 3 * len(tasks)
    assert [r["agent"] for r in records[:3]] == ["scripted:oracle", "scripted:wrong", "scripted:no_tools"]


def test_oracle_sql_results_match_the_expected_values(energy_registry):
    sources = offline_sources(ROOT / "data")
    checked = 0
    for task in ENERGY:
        checks = task.checker["sql_checks"]
        if not checks or "run_sql" not in task.tools or not runnable_offline(task, sources):
            continue
        checked += 1
        episode = run_episode(task, ScriptedAgent(make_script(task, "oracle")), energy_registry)
        sql_calls = [c for c in episode.tool_calls if c["tool"] == "run_sql"]
        assert len(sql_calls) == len(checks), task.id
        for call, check in zip(sql_calls, checks):
            rows = call["result"]["rows"]
            assert len(rows) == 1 and len(rows[0]) == 1, (task.id, check["sql"])
            assert abs(rows[0][0] - check["expect"]) <= TOLERANCE, (task.id, check["sql"])
    # 16 tasks have SQL checks; 3 of them also need Wikipedia and wait for the snapshot.
    assert checked == (16 if "wikipedia" in sources else 13)


# Citations (slice 10): with a registry, the oracle and wrong scripts cite what their calls return


class FixedSearch(Tool):
    name = "search_docs"
    description = "Returns a fixed list of hits."
    parameters = {}

    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def run(self, query, k=None):
        self.queries.append(query)
        return {"results": [{"doc_id": d} for d in self.hits]}


def _search_registry(hits):
    reg = ToolRegistry()
    reg.register(FixedSearch(hits))
    return reg


def test_sources_line_cites_sql_calls_then_the_first_hit_of_each_search():
    checks = [{"sql": "SELECT 1", "expect": 1}, {"sql": "SELECT 2", "expect": 2}]
    checker = {"type": "reference_answer", "reference": "One and 2.", "sql_checks": checks}
    task = _task(tools=("run_sql", "search_docs"), checker=checker)
    registry = _search_registry(["solar", "wind"])
    oracle = make_script(task, "oracle", registry=registry)
    assert oracle.steps[-1] == Answer("One and 2.\n\nSources: [sql:0] [sql:1] [doc:solar]")
    assert registry.get("search_docs").queries == [task.prompt]
    wrong = make_script(task, "wrong", registry=registry)
    assert wrong.steps[-1] == Answer("One and 5.\n\nSources: [sql:0] [sql:1] [doc:solar]")
    assert make_script(task, "no_tools", registry=registry).steps == (Answer("One and 2."),)
    # The tool calls do not change when citations are added.
    assert oracle.steps[:-1] == make_script(task, "oracle").steps[:-1]


def test_a_search_with_no_hits_adds_no_citation():
    task = _task(tools=("search_docs",))
    script = make_script(task, "oracle", registry=_search_registry([]))
    assert script.steps[-1] == Answer(task.checker["reference"])


def test_citations_need_every_search_tool_in_the_registry():
    task = _task(tools=("search_docs", "search_web"))
    with pytest.raises(ValueError, match="search_web"):
        make_script(task, "oracle", registry=_search_registry(["solar"]))


def test_with_a_registry_every_oracle_citation_is_valid(energy_registry):
    from agent_eval_harness.checkers import check_valid_citations, find_citations

    sources = offline_sources(ROOT / "data")
    for task in [t for t in ENERGY if runnable_offline(t, sources)]:
        for policy in ("oracle", "wrong"):
            script = make_script(task, policy, registry=energy_registry)
            assert script.steps[-1].text.count("\n\nSources: ") == 1, task.id
            episode = run_episode(task, ScriptedAgent(script), energy_registry)
            assert find_citations(episode.final_answer), (task.id, policy)
            result = check_valid_citations({"type": "valid_citations"}, episode)
            assert result.passed, (task.id, policy, result.details)
