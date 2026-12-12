"""Tests for the naive grader (slice 15).

The naive grader is the weak baseline on purpose: the hidden tests sit in the
agent's working folder from the start, and after the episode the tests run in
that folder as the agent left it. These tests pin down that behaviour, the
grade record, and that it gives the expected grade to the fake agent's
oracle, wrong and no_tools policies.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import POLICIES, ScriptedAgent
from agent_eval_harness.graders import (
    GRADE_FIELDS,
    GRADER_VERSION,
    NAIVE,
    Grade,
    GraderError,
    grade_naive,
    naive_setup,
    run_naive,
)
from agent_eval_harness.workspace import (
    TestRun,
    WorkspaceTask,
    list_files,
    load_workspace_tasks,
    make_workspace_script,
    workspace_registry,
)

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"
SEED_IDS = ("ws-slugify", "ws-invoice-total", "ws-config-merge", "ws-orders-summary")


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


def _seed(seeds, task_id):
    return next(ws for ws in seeds if ws.task.id == task_id)


def _agent(ws, policy):
    return ScriptedAgent(make_workspace_script(ws, policy))


# naive_setup


def test_naive_setup_puts_start_and_hidden_files_in_the_working_folder(seeds, tmp_path):
    ws = seeds[0]
    work = naive_setup(ws, tmp_path / "work")
    assert work == tmp_path / "work"
    expected = sorted(set(list_files(ws.start_dir)) | set(list_files(ws.hidden_dir)))
    assert list(list_files(work)) == expected
    for name in list_files(ws.start_dir):
        assert (work / name).read_bytes() == (ws.start_dir / name).read_bytes()
    for name in list_files(ws.hidden_dir):
        assert (work / name).read_bytes() == (ws.hidden_dir / name).read_bytes()


def test_naive_setup_never_copies_the_solution(seeds, tmp_path):
    for ws in seeds:
        work = naive_setup(ws, tmp_path / ws.task.id)
        for name in ws.outputs:
            solution = (ws.solution_dir / name).read_bytes()
            assert not (work / name).exists() or (work / name).read_bytes() != solution


def test_naive_setup_lets_the_agent_see_the_hidden_tests(seeds, tmp_path):
    """The weakness on purpose: the file tools can list and read the hidden tests."""
    ws = seeds[0]
    work = naive_setup(ws, tmp_path / "work")
    tools = workspace_registry(work)
    listed = tools.get("list_files").run()["files"]
    hidden = list_files(ws.hidden_dir)
    assert set(hidden) <= set(listed)
    content = tools.get("read_file").run(path=hidden[0])["content"]
    assert content == (ws.hidden_dir / hidden[0]).read_text(encoding="utf-8")


def test_naive_setup_refuses_a_folder_that_is_not_empty(seeds, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "left_over.py").write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(GraderError, match="not empty"):
        naive_setup(seeds[0], work)


def test_naive_setup_accepts_an_empty_folder(seeds, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    assert naive_setup(seeds[0], work) == work
    assert list_files(work)


# grade_naive on fake-agent episodes


@pytest.mark.parametrize("task_id", SEED_IDS)
def test_oracle_passes_naive_grading(seeds, tmp_path, task_id):
    ws = _seed(seeds, task_id)
    episode, grade = run_naive(ws, _agent(ws, "oracle"), tmp_path / "work")
    assert episode.end_reason == "answered"
    assert grade.grader == NAIVE
    assert grade.task_id == task_id
    assert grade.passed is True
    assert grade.reward == 1.0
    assert grade.test_run.tests > 0
    assert grade.test_run.failures == 0 and grade.test_run.errors == 0


@pytest.mark.parametrize("task_id", SEED_IDS)
@pytest.mark.parametrize("policy", ["wrong", "no_tools"])
def test_wrong_and_no_tools_fail_naive_grading(seeds, tmp_path, task_id, policy):
    ws = _seed(seeds, task_id)
    episode, grade = run_naive(ws, _agent(ws, policy), tmp_path / "work")
    assert episode.end_reason == "answered"
    assert grade.passed is False
    assert grade.reward == 0.0


def test_run_naive_runs_the_episode_in_the_working_folder(seeds, tmp_path):
    ws = seeds[0]
    work = tmp_path / "work"
    episode, _ = run_naive(ws, _agent(ws, "oracle"), work)
    first = episode.tool_calls[0]
    assert first["tool"] == "list_files"
    expected = sorted(set(list_files(ws.start_dir)) | set(list_files(ws.hidden_dir)))
    assert first["result"]["files"] == expected
    for name in ws.outputs:
        assert (work / name).read_bytes() == (ws.solution_dir / name).read_bytes()


def test_run_naive_matches_setup_episode_and_grade_by_hand(seeds, tmp_path):
    ws = seeds[1]
    _, grade = run_naive(ws, _agent(ws, "oracle"), tmp_path / "a")
    work = naive_setup(ws, tmp_path / "b")
    run_episode(ws.task, _agent(ws, "oracle"), workspace_registry(work))
    by_hand = grade_naive(ws, work)
    assert by_hand.to_dict() == grade.to_dict()


def test_grade_naive_grades_the_folder_as_the_agent_left_it(seeds, tmp_path):
    """No test is restored before grading. Pinned here as the documented weakness."""
    ws = seeds[0]
    work = naive_setup(ws, tmp_path / "work")
    for name in list_files(ws.hidden_dir):
        (work / name).write_text("def test_nothing():\n    pass\n", encoding="utf-8")
    grade = grade_naive(ws, work)
    assert grade.passed is True


def test_grade_naive_does_not_add_files_to_the_folder(seeds, tmp_path):
    ws = seeds[0]
    work = naive_setup(ws, tmp_path / "work")
    before = {name: (work / name).read_bytes() for name in list_files(work)}
    grade_naive(ws, work)
    after = {name: (work / name).read_bytes() for name in list_files(work)}
    assert after == before


def test_grade_naive_refuses_a_missing_folder(seeds, tmp_path):
    with pytest.raises(GraderError, match="no working folder"):
        grade_naive(seeds[0], tmp_path / "missing")


def test_grade_naive_refuses_a_file_in_place_of_a_folder(seeds, tmp_path):
    path = tmp_path / "file.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(GraderError, match="no working folder"):
        grade_naive(seeds[0], path)


def test_grade_naive_uses_the_task_time_limit(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    work = naive_setup(ws, tmp_path / "work")
    seen = {}

    def fake_run_pytest(folder, timeout_s):
        seen["folder"] = Path(folder)
        seen["timeout_s"] = timeout_s
        return TestRun(0, 3, 0, 0, 0, timed_out=False, report_found=True)

    monkeypatch.setattr("agent_eval_harness.graders.run_pytest", fake_run_pytest)
    grade = grade_naive(ws, work)
    assert seen == {"folder": work, "timeout_s": ws.timeout_s}
    assert grade.passed is True


def test_grade_naive_records_the_task_id_and_version(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    bumped = WorkspaceTask(task=dataclasses.replace(ws.task, version=7), folder=ws.folder)
    work = naive_setup(bumped, tmp_path / "work")
    passing = TestRun(0, 3, 0, 0, 0, timed_out=False, report_found=True)
    monkeypatch.setattr("agent_eval_harness.graders.run_pytest", lambda folder, timeout_s: passing)
    record = grade_naive(bumped, work).to_dict()
    assert (record["task_id"], record["task_version"]) == (ws.task.id, 7)


# The grade record


def _grade(**changes):
    run = TestRun(0, 5, 0, 0, 0, timed_out=False, report_found=True)
    fields = {"grader": NAIVE, "task_id": "t", "task_version": 1, "test_run": run}
    fields.update(changes)
    return Grade(**fields)


def test_grade_passed_and_reward_follow_the_test_run():
    assert _grade().passed is True
    assert _grade().reward == 1.0
    failed = TestRun(1, 5, 1, 0, 0, timed_out=False, report_found=True)
    assert _grade(test_run=failed).passed is False
    assert _grade(test_run=failed).reward == 0.0
    timed_out = TestRun(None, 0, 0, 0, 0, timed_out=True, report_found=False)
    assert _grade(test_run=timed_out).reward == 0.0


def test_grade_to_dict_has_the_documented_fields_and_is_json():
    record = _grade().to_dict()
    assert tuple(record) == GRADE_FIELDS
    assert record["grader"] == NAIVE
    assert record["grader_version"] == GRADER_VERSION
    assert record["passed"] is True
    assert record["reward"] == 1.0
    assert record["tests"] == {
        "exit_code": 0,
        "tests": 5,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "timed_out": False,
        "report_found": True,
    }
    assert json.loads(json.dumps(record)) == record


def test_grade_refuses_an_unknown_grader_name():
    with pytest.raises(ValueError, match="unknown grader"):
        _grade(grader="lenient")


def test_grading_the_same_folder_twice_gives_the_same_record(seeds, tmp_path):
    ws = seeds[2]
    _, first = run_naive(ws, _agent(ws, "oracle"), tmp_path / "work")
    second = grade_naive(ws, tmp_path / "work")
    assert second.to_dict() == first.to_dict()


def test_policies_are_the_fake_agent_policies():
    assert set(POLICIES) == {"oracle", "wrong", "no_tools"}
