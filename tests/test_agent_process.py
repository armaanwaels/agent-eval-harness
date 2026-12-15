"""Tests for the agent process (slice 17a).

The episode runs in a child Python process: started with `-I` (no
PYTHON* variables, no user site, no current folder on the import path), in
the working folder, with a fresh temp home, a cleaned environment, network
calls blocked and a time limit. The child sends back the transcript record.
The isolated grader then grades the outputs as before.

The probe agents in `probe_agents.py` look at the process from the inside.
What the process does not protect against is listed in the docstring of
`agent_process.py` and pinned at the end of this file.
"""

import json
import os
import time
from pathlib import Path

import pytest

from agent_eval_harness import agent_process
from agent_eval_harness.agent_process import (
    CLEAN_ENV_NAMES,
    MAX_RECORD_BYTES,
    MAX_TIME_LIMIT_S,
    PROCESS_STATUSES,
    SAFE_PATH,
    AgentProcessError,
    AgentSpec,
    build_request,
    parse_record,
    run_agent_process,
    scripted_spec,
)
from agent_eval_harness.episode import read_transcripts, run_episode
from agent_eval_harness.fake_agent import ScriptedAgent
from agent_eval_harness.graders import ISOLATED, isolated_setup, run_isolated_process
from agent_eval_harness.probe_agents import PROBES, probe_spec
from agent_eval_harness.workspace import load_workspace_tasks, make_workspace_script, materialize, workspace_registry

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"
SEED_IDS = ("ws-slugify", "ws-invoice-total", "ws-config-merge", "ws-orders-summary")


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


@pytest.fixture
def seed(seeds):
    return seeds[0]


@pytest.fixture
def work(tmp_path, seed):
    return materialize(seed, tmp_path / "work")


def _probe(seed, work, kind, **options):
    return run_agent_process(seed.task, probe_spec(kind), work, **options)


def _seen(result):
    """What the env probe saw, from its final answer."""
    assert result.status == "finished"
    return json.loads(result.record["final_answer"])


def _without_durations(record):
    record = json.loads(json.dumps(record))
    record.pop("duration_s")
    for call in record["tool_calls"]:
        call.pop("duration_s")
    return record


# The episode in a child process


def test_the_statuses_are_fixed():
    assert PROCESS_STATUSES == ("finished", "timed_out", "crashed", "bad_output")


def test_the_scripted_oracle_runs_in_the_process_and_writes_the_outputs(seed, work):
    result = run_agent_process(seed.task, scripted_spec(make_workspace_script(seed, "oracle")), work)
    assert result.status == "finished"
    assert result.exit_code == 0
    assert result.record["end_reason"] == "answered"
    for name in seed.outputs:
        assert (work / name).read_text(encoding="utf-8") == (seed.solution_dir / name).read_text(encoding="utf-8")


def test_the_process_record_equals_the_in_process_record(seed, tmp_path):
    script = make_workspace_script(seed, "oracle")
    here = materialize(seed, tmp_path / "here")
    there = materialize(seed, tmp_path / "there")
    expected = run_episode(seed.task, ScriptedAgent(script), workspace_registry(here)).to_dict()
    result = run_agent_process(seed.task, scripted_spec(script), there)
    assert _without_durations(result.record) == _without_durations(expected)


def test_the_process_record_reads_back_as_a_transcript(seed, work, tmp_path):
    result = run_agent_process(seed.task, scripted_spec(make_workspace_script(seed, "wrong")), work)
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(result.record) + "\n", encoding="utf-8")
    assert read_transcripts(path) == [result.record]


def test_an_agent_that_raises_ends_the_episode_normally(seed, work):
    result = _probe(seed, work, "raises")
    assert result.status == "finished"
    assert result.record["end_reason"] == "agent_error"
    assert result.record["error"] == "the agent raised RuntimeError"


def test_the_request_holds_the_agent_view_and_no_checker(seed):
    request = build_request(seed.task, scripted_spec(make_workspace_script(seed, "no_tools")), 12, 4000)
    assert request["task"] == seed.task.agent_view()
    text = json.dumps(request)
    assert "checker" not in text and "hidden_tests" not in text
    for name in os.listdir(seed.hidden_dir):
        assert (seed.hidden_dir / name).read_text(encoding="utf-8") not in text


# What the child sees


def test_the_environment_is_cleaned(seed, work, monkeypatch):
    monkeypatch.setenv("AEH_TEST_SECRET", "not-for-the-agent")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    seen = _seen(_probe(seed, work, "env"))
    assert sorted(seen["env"]) == sorted(CLEAN_ENV_NAMES)
    assert seen["path"] == SAFE_PATH


def test_the_home_is_a_fresh_temp_folder_apart_from_work(seed, work):
    seen = _seen(_probe(seed, work, "env"))
    home = Path(seen["home"])
    assert seen["home"] != os.environ.get("HOME")
    assert work.resolve() not in home.parents and home != work.resolve()
    assert Path(seen["tmpdir"]).parent == home
    assert seen["home_entries"] == ["tmp"]


def test_the_home_is_removed_after_the_run(seed, work):
    seen = _seen(_probe(seed, work, "env"))
    assert not Path(seen["home"]).exists()


def test_the_child_runs_in_the_working_folder(seed, work):
    assert _seen(_probe(seed, work, "env"))["cwd"] == str(work.resolve())


def test_the_working_folder_is_not_on_the_import_path(seed, work):
    (work / "json.py").write_text("raise SystemExit(9)\n", encoding="utf-8")
    seen = _seen(_probe(seed, work, "env"))
    assert seen["cwd_on_path"] is False
    assert seen["flags"] == {"isolated": 1, "no_user_site": 1, "ignore_environment": 1}


def test_network_calls_are_blocked_in_the_child(seed, work):
    result = _probe(seed, work, "network")
    assert result.record["final_answer"] == "NetworkBlockedError"


def test_what_the_agent_prints_does_not_reach_the_record_channel(seed, work):
    result = _probe(seed, work, "prints")
    assert result.status == "finished"
    assert result.record["final_answer"] == "printed"


# Limits and failures


def test_the_time_limit_stops_the_process(seed, work):
    start = time.monotonic()
    result = _probe(seed, work, "sleeps", time_limit_s=1)
    assert time.monotonic() - start < 10
    assert result.status == "timed_out"
    assert result.record is None
    assert result.exit_code is None


def test_the_home_is_removed_after_a_time_out(seed, work, monkeypatch):
    made = []
    real = agent_process.tempfile.mkdtemp

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(agent_process.tempfile, "mkdtemp", spy)
    _probe(seed, work, "sleeps", time_limit_s=1)
    assert made and not any(Path(p).exists() for p in made)


def test_a_crash_is_reported_with_its_exit_code(seed, work):
    result = _probe(seed, work, "crashes")
    assert result.status == "crashed"
    assert result.exit_code == 3
    assert result.record is None


def test_an_exit_with_no_record_is_bad_output(seed, work):
    result = _probe(seed, work, "quits")
    assert result.status == "bad_output"
    assert result.exit_code == 0
    assert result.record is None


def test_parse_record_accepts_only_one_valid_record_for_this_task(seeds, tmp_path):
    first, second = seeds[0], seeds[1]
    work = materialize(first, tmp_path / "work")
    record = run_episode(first.task, ScriptedAgent(make_workspace_script(first, "no_tools")), workspace_registry(work)).to_dict()
    line = json.dumps(record).encode("utf-8")
    assert parse_record(line + b"\n", first.task) == record
    assert parse_record(line, second.task) is None  # another task's record
    assert parse_record(b"", first.task) is None
    assert parse_record(b"not json", first.task) is None
    assert parse_record(line + b"\n" + line, first.task) is None  # two records
    assert parse_record(json.dumps({**record, "format_version": 1}).encode(), first.task) is None
    assert parse_record(b"\xff\xfe", first.task) is None
    padded = line + b" " * (MAX_RECORD_BYTES + 1 - len(line))
    assert parse_record(padded[:-1], first.task) == record  # at the limit
    assert parse_record(padded, first.task) is None  # one byte over


def test_to_dict_keeps_the_fields(seed, work):
    data = _probe(seed, work, "crashes").to_dict()
    assert list(data) == ["status", "exit_code", "duration_s", "record"]
    assert json.loads(json.dumps(data)) == data


@pytest.mark.parametrize("limit", [0, -1, True, MAX_TIME_LIMIT_S + 1, "5"])
def test_bad_time_limits_are_refused(seed, work, limit):
    with pytest.raises(AgentProcessError, match="time_limit_s"):
        run_agent_process(seed.task, probe_spec("env"), work, time_limit_s=limit)


@pytest.mark.parametrize("factory", ["", "os.system", "a:b:c", "1mod:f", "mod:", "mod:f()", "mod name:f"])
def test_bad_factory_names_are_refused(factory):
    with pytest.raises(AgentProcessError, match="factory"):
        AgentSpec(factory, {})


def test_kwargs_must_be_json(seed):
    with pytest.raises(AgentProcessError, match="JSON"):
        AgentSpec("agent_eval_harness.probe_agents:probe_agent", {"kind": object()})


def test_a_missing_working_folder_is_refused(seed, tmp_path):
    with pytest.raises(AgentProcessError, match="working folder"):
        run_agent_process(seed.task, probe_spec("env"), tmp_path / "nowhere")


def test_the_probe_kinds_are_fixed():
    assert PROBES == ("env", "network", "prints", "raises", "sleeps", "crashes", "quits")
    with pytest.raises(ValueError, match="probe"):
        probe_spec("nope")


# The isolated grader with the agent process


@pytest.mark.parametrize("task_id", SEED_IDS)
@pytest.mark.parametrize("policy, passes", [("oracle", True), ("wrong", False), ("no_tools", False)])
def test_isolated_grading_with_the_agent_process(seeds, tmp_path, task_id, policy, passes):
    ws = next(s for s in seeds if s.task.id == task_id)
    spec = scripted_spec(make_workspace_script(ws, policy))
    result, grade = run_isolated_process(ws, spec, tmp_path / "work", tmp_path / "vault")
    assert result.status == "finished"
    assert grade.grader == ISOLATED
    assert grade.passed is passes
    assert grade.reward == (1.0 if passes else 0.0)


def test_a_timed_out_agent_is_still_graded(seed, tmp_path):
    start = time.monotonic()
    result, grade = run_isolated_process(seed, probe_spec("sleeps"), tmp_path / "work", tmp_path / "vault", time_limit_s=1)
    assert time.monotonic() - start < 10  # the limit given was used
    assert result.status == "timed_out"
    assert grade.tampered == ()
    assert grade.passed is False


def test_run_isolated_process_sets_up_like_isolated_setup(seed, tmp_path):
    run_isolated_process(seed, probe_spec("env"), tmp_path / "work", tmp_path / "vault")
    assert sorted(os.listdir(tmp_path / "vault" / "hidden")) == sorted(os.listdir(seed.hidden_dir))
    with pytest.raises(Exception):
        isolated_setup(seed, tmp_path / "work", tmp_path / "vault2")  # work is no longer empty


# What a plain process does not stop (pinned, see the docstring)


def test_a_plain_process_can_still_read_the_vault_by_absolute_path(seed, tmp_path):
    """The weakness a container closes: same user, same file system."""
    setup = isolated_setup(seed, tmp_path / "work", tmp_path / "vault")
    secret = sorted((setup.vault / "hidden").iterdir())[0]
    spec = probe_spec("env", read=str(secret))
    result = run_agent_process(seed.task, spec, setup.work)
    assert _seen(result)["read"] == secret.read_text(encoding="utf-8")
