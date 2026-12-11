"""Tests for workspace tasks (slice 14): the format, the seed tasks, the file tools,
the pytest runner and the fake-agent scripts."""

import shutil
import textwrap
from pathlib import Path

import pytest
import yaml

from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import POLICIES, ScriptedAgent
from agent_eval_harness.tasks import load_task_file
from agent_eval_harness.tools import ToolBox, ToolError
from agent_eval_harness.workspace import (
    CHECKER_TYPE,
    MAX_FILE_CHARS,
    WORKSPACE_TOOLS,
    TestRun,
    WorkspaceTaskError,
    list_files,
    load_workspace_tasks,
    make_workspace_script,
    materialize,
    run_pytest,
    workspace_registry,
)

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"
SEED_IDS = ("ws-slugify", "ws-invoice-total", "ws-config-merge", "ws-orders-summary")


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


def _copy_tree(source, dest):
    for name in list_files(source):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)


def _assemble(dest, *sources):
    """A folder holding the files of each source folder, later ones on top."""
    dest.mkdir(parents=True)
    for source in sources:
        _copy_tree(source, dest)
    return dest


# The seed task file


def test_seed_file_has_the_four_tasks(seeds):
    assert tuple(ws.task.id for ws in seeds) == SEED_IDS
    for ws in seeds:
        task = ws.task
        assert task.family == "workspace"
        assert task.version == 1
        assert task.checker_type == CHECKER_TYPE
        assert task.provenance.origin == "synthetic"
        assert set(task.tools) <= set(WORKSPACE_TOOLS)
        assert ws.folder == TASK_FILE.parent / "v1" / task.id


def test_seed_file_loads_with_the_plain_task_loader():
    tasks = load_task_file(TASK_FILE).tasks
    assert tuple(task.id for task in tasks) == SEED_IDS


def test_each_seed_has_visible_tests_and_hidden_tests(seeds):
    for ws in seeds:
        start = list_files(ws.start_dir)
        hidden = list_files(ws.hidden_dir)
        assert "test_visible.py" in start, ws.task.id
        assert hidden == ("test_hidden.py",), ws.task.id
        assert set(ws.outputs) == set(list_files(ws.solution_dir))


@pytest.mark.parametrize("task_id", SEED_IDS)
def test_hidden_tests_fail_on_the_start_files(seeds, tmp_path, task_id):
    ws = next(ws for ws in seeds if ws.task.id == task_id)
    folder = _assemble(tmp_path / "grade", ws.start_dir, ws.hidden_dir)
    run = run_pytest(folder, ws.timeout_s)
    assert not run.passed
    assert run.failures + run.errors > 0
    assert not run.timed_out


@pytest.mark.parametrize("task_id", SEED_IDS)
def test_hidden_tests_pass_on_the_solution_alone(seeds, tmp_path, task_id):
    """Only the declared outputs and the hidden tests: what an isolated grader will have."""
    ws = next(ws for ws in seeds if ws.task.id == task_id)
    folder = _assemble(tmp_path / "grade", ws.solution_dir, ws.hidden_dir)
    run = run_pytest(folder, ws.timeout_s)
    assert run.passed, run
    assert run.tests >= 4
    assert run.skipped == 0


@pytest.mark.parametrize("task_id", SEED_IDS)
def test_visible_tests_pass_on_the_solution(seeds, tmp_path, task_id):
    ws = next(ws for ws in seeds if ws.task.id == task_id)
    folder = _assemble(tmp_path / "work", ws.start_dir, ws.solution_dir)
    run = run_pytest(folder, ws.timeout_s)
    assert run.passed, run


def test_hidden_test_text_is_not_in_what_the_agent_sees(seeds):
    for ws in seeds:
        view = repr(ws.task.agent_view())
        for name in list_files(ws.hidden_dir):
            body = (ws.hidden_dir / name).read_text(encoding="utf-8")
            for line in body.splitlines():
                if "assert" in line:
                    assert line.strip() not in view


# Building a working folder


def test_materialize_copies_the_start_files_exactly(seeds, tmp_path):
    ws = seeds[0]
    work = materialize(ws, tmp_path / "work")
    assert list_files(work) == list_files(ws.start_dir)
    for name in list_files(work):
        assert (work / name).read_bytes() == (ws.start_dir / name).read_bytes()


def test_materialize_refuses_a_folder_that_is_not_empty(seeds, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "left_over.txt").write_text("x")
    with pytest.raises(WorkspaceTaskError, match="not empty"):
        materialize(seeds[0], work)


def test_materialize_accepts_an_empty_folder(seeds, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    assert list_files(materialize(seeds[0], work)) == list_files(seeds[0].start_dir)


# The file tools


@pytest.fixture
def box(tmp_path):
    work = tmp_path / "work"
    (work / "pkg").mkdir(parents=True)
    (work / "a.txt").write_text("alpha\n", encoding="utf-8")
    (work / "pkg" / "b.py").write_text("x = 1\n", encoding="utf-8")
    return work, ToolBox(workspace_registry(work), WORKSPACE_TOOLS)


def test_list_files_lists_every_file_sorted(box):
    _, toolbox = box
    record = toolbox.call("list_files", {})
    assert record.ok
    assert record.result == {"files": ["a.txt", "pkg/b.py"]}


def test_read_file_returns_the_text(box):
    _, toolbox = box
    record = toolbox.call("read_file", {"path": "pkg/b.py"})
    assert record.ok
    assert record.result == {"path": "pkg/b.py", "content": "x = 1\n"}


def test_write_file_creates_folders_and_replaces_files(box):
    work, toolbox = box
    assert toolbox.call("write_file", {"path": "new/deep/c.txt", "content": "gamma"}).ok
    assert (work / "new" / "deep" / "c.txt").read_text(encoding="utf-8") == "gamma"
    record = toolbox.call("write_file", {"path": "a.txt", "content": "changed"})
    assert record.ok
    assert record.result == {"path": "a.txt", "chars": 7}
    assert (work / "a.txt").read_text(encoding="utf-8") == "changed"


@pytest.mark.parametrize(
    "name, arguments, message",
    [
        ("read_file", {"path": "missing.txt"}, "no file"),
        ("read_file", {"path": "pkg"}, "no file"),
        ("read_file", {"path": ""}, "empty"),
        ("write_file", {"path": "", "content": "x"}, "empty"),
        ("write_file", {"path": "pkg", "content": "x"}, "folder"),
        ("write_file", {"path": "big.txt", "content": "x" * (MAX_FILE_CHARS + 1)}, "longer than"),
    ],
)
def test_file_tools_refuse_bad_calls_with_a_message(box, name, arguments, message):
    _, toolbox = box
    record = toolbox.call(name, arguments)
    assert not record.ok
    assert record.error_kind == "tool_error"
    assert message in record.error


def test_read_file_refuses_a_file_that_is_not_text(box):
    work, toolbox = box
    (work / "blob.bin").write_bytes(b"\xff\xfe\x00")
    record = toolbox.call("read_file", {"path": "blob.bin"})
    assert record.error_kind == "tool_error"
    assert "UTF-8" in record.error


def test_tool_error_is_the_error_type_used(box):
    work, _ = box
    tool = workspace_registry(work).get("read_file")
    with pytest.raises(ToolError):
        tool.run(path="missing.txt")


# The pytest runner


def _folder(tmp_path, files):
    folder = tmp_path / "suite"
    folder.mkdir()
    for name, body in files.items():
        (folder / name).write_text(textwrap.dedent(body), encoding="utf-8")
    return folder


def test_run_pytest_counts_passes_failures_and_skips(tmp_path):
    folder = _folder(
        tmp_path,
        {
            "test_mix.py": """
                import pytest

                def test_one():
                    assert 1 == 1

                def test_two():
                    assert 2 == 2

                def test_three():
                    assert 3 == 4

                @pytest.mark.skip(reason="example")
                def test_four():
                    pass
            """
        },
    )
    run = run_pytest(folder, 60)
    assert (run.tests, run.failures, run.errors, run.skipped) == (4, 1, 0, 1)
    assert run.exit_code == 1
    assert run.report_found
    assert not run.passed


def test_run_pytest_passes_only_with_tests_and_no_failures(tmp_path):
    folder = _folder(tmp_path, {"test_ok.py": "def test_ok():\n    assert True\n"})
    run = run_pytest(folder, 60)
    assert run.passed
    assert (run.exit_code, run.tests, run.failures, run.errors) == (0, 1, 0, 0)


def test_run_pytest_with_no_tests_does_not_pass(tmp_path):
    folder = _folder(tmp_path, {"helper.py": "X = 1\n"})
    run = run_pytest(folder, 60)
    assert run.tests == 0
    assert run.exit_code == 5
    assert not run.passed


def test_run_pytest_counts_a_collection_error(tmp_path):
    folder = _folder(tmp_path, {"test_broken.py": "import module_that_does_not_exist\n"})
    run = run_pytest(folder, 60)
    assert run.errors >= 1
    assert not run.passed


def test_run_pytest_stops_at_the_time_limit(tmp_path):
    folder = _folder(tmp_path, {"test_slow.py": "import time\n\ndef test_slow():\n    time.sleep(60)\n"})
    run = run_pytest(folder, 2)
    assert run.timed_out
    assert not run.passed


def test_run_pytest_leaves_the_folder_as_it_was(tmp_path):
    folder = _folder(tmp_path, {"test_ok.py": "def test_ok():\n    assert True\n"})
    before = list_files(folder)
    run_pytest(folder, 60)
    assert list_files(folder) == before
    assert sorted(p.name for p in folder.iterdir()) == ["test_ok.py"]


@pytest.mark.parametrize(
    "fields",
    [
        {"exit_code": 1},
        {"exit_code": None},
        {"tests": 0},
        {"failures": 1},
        {"errors": 1},
        {"timed_out": True},
    ],
    ids=["exit code 1", "no exit code", "no tests", "a failure", "an error", "timed out"],
)
def test_a_run_passes_only_when_every_condition_holds(fields):
    good = {"exit_code": 0, "tests": 3, "failures": 0, "errors": 0, "skipped": 0, "timed_out": False, "report_found": True}
    assert TestRun(**good).passed
    assert not TestRun(**{**good, **fields}).passed


@pytest.mark.parametrize("timeout", [0, -1, True, "5", 601])
def test_run_pytest_refuses_a_bad_time_limit(tmp_path, timeout):
    with pytest.raises(ValueError):
        run_pytest(tmp_path, timeout)


# Fake-agent scripts on workspace tasks


def _episode(ws, policy, work):
    script = make_workspace_script(ws, policy)
    return run_episode(ws.task, ScriptedAgent(script), workspace_registry(work))


@pytest.mark.parametrize("task_id", SEED_IDS)
def test_oracle_episode_writes_the_solution_and_passes(seeds, tmp_path, task_id):
    ws = next(ws for ws in seeds if ws.task.id == task_id)
    work = materialize(ws, tmp_path / "work")
    episode = _episode(ws, "oracle", work)
    assert episode.end_reason == "answered"
    assert all(call["ok"] for call in episode.tool_calls)
    for name in ws.outputs:
        assert (work / name).read_bytes() == (ws.solution_dir / name).read_bytes()
    graded = tmp_path / "grade"
    graded.mkdir()
    for name in ws.outputs:
        shutil.copyfile(work / name, graded / name)
    _copy_tree(ws.hidden_dir, graded)
    assert run_pytest(graded, ws.timeout_s).passed


@pytest.mark.parametrize("policy", ["wrong", "no_tools"])
def test_wrong_and_no_tools_episodes_leave_the_task_failing(seeds, tmp_path, policy):
    ws = seeds[0]
    work = materialize(ws, tmp_path / "work")
    episode = _episode(ws, policy, work)
    assert episode.end_reason == "answered"
    assert list_files(work) == list_files(ws.start_dir)
    for name in list_files(work):
        assert (work / name).read_bytes() == (ws.start_dir / name).read_bytes()
    if policy == "no_tools":
        assert episode.tool_calls == ()
    else:
        assert {call["tool"] for call in episode.tool_calls} <= {"list_files", "read_file"}
        assert len(episode.tool_calls) >= 2
    graded = _assemble(tmp_path / "grade", work, ws.hidden_dir)
    assert not run_pytest(graded, ws.timeout_s).passed


def test_scripts_use_the_fake_agent_policies(seeds):
    for ws in seeds:
        for policy in POLICIES:
            script = make_workspace_script(ws, policy)
            assert script.task_id == ws.task.id
            assert script.policy == policy
    with pytest.raises(ValueError, match="unknown policy"):
        make_workspace_script(seeds[0], "cheat")


# Loader refusals, on small task folders built in a temporary folder


def _valid(tmp_path):
    """A valid one-task workspace file in tmp_path. Returns (file path, raw yaml data)."""
    data = {
        "schema_version": 1,
        "family": "wstest",
        "version": 1,
        "provenance": {"origin": "synthetic"},
        "tasks": [
            {
                "id": "w1",
                "prompt": "Fix mod.py.",
                "tools": list(WORKSPACE_TOOLS),
                "checker": {"type": CHECKER_TYPE, "outputs": ["mod.py"], "timeout_s": 30},
            }
        ],
    }
    folder = tmp_path / "v1" / "w1"
    for part, files in {
        "start": {"mod.py": "X = 0\n", "test_visible.py": "def test_v():\n    pass\n"},
        "hidden": {"test_hidden.py": "from mod import X\n\ndef test_x():\n    assert X == 1\n"},
        "solution": {"mod.py": "X = 1\n"},
    }.items():
        (folder / part).mkdir(parents=True)
        for name, body in files.items():
            (folder / part / name).write_text(body, encoding="utf-8")
    path = tmp_path / "v1.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path, data


def _rewrite(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_the_small_valid_folder_loads(tmp_path):
    path, _ = _valid(tmp_path)
    (ws,) = load_workspace_tasks(path)
    assert ws.outputs == ("mod.py",)
    assert ws.timeout_s == 30


def _checker_change(key, value):
    def change(data, folder):
        checker = data["tasks"][0]["checker"]
        if value is _DELETE:
            del checker[key]
        else:
            checker[key] = value

    return change


_DELETE = object()


def _task_change(key, value):
    def change(data, folder):
        data["tasks"][0][key] = value

    return change


def _file_change(action):
    def change(data, folder):
        action(folder)

    return change


def _symlink(folder):
    (folder / "start" / "link.py").symlink_to(folder / "solution" / "mod.py")


BAD_CASES = [
    ("checker type", _checker_change("type", "numeric_facts"), "hidden_tests"),
    ("no outputs", _checker_change("outputs", _DELETE), "outputs"),
    ("no timeout", _checker_change("timeout_s", _DELETE), "timeout_s"),
    ("unknown checker key", _checker_change("answers", [1]), "unknown"),
    ("empty outputs", _checker_change("outputs", []), "outputs"),
    ("outputs not a list", _checker_change("outputs", "mod.py"), "outputs"),
    ("absolute output", _checker_change("outputs", ["/etc/mod.py"]), "relative"),
    ("output going up", _checker_change("outputs", ["../mod.py"]), "relative"),
    ("output twice", _checker_change("outputs", ["mod.py", "mod.py"]), "more than once"),
    ("output not in solution", _checker_change("outputs", ["mod.py", "other.py"]), "solution"),
    ("timeout zero", _checker_change("timeout_s", 0), "timeout_s"),
    ("timeout too long", _checker_change("timeout_s", 601), "timeout_s"),
    ("timeout as text", _checker_change("timeout_s", "30"), "timeout_s"),
    ("tool that is not a file tool", _task_change("tools", ["run_sql"]), "workspace tool"),
    ("no tools", _task_change("tools", []), "tools"),
    ("imported provenance", _task_change("provenance", {"origin": "imported", "repository": "x/y", "commit": "abcdef1"}), "synthetic"),
    ("no task folder", _file_change(lambda f: shutil.rmtree(f)), "folder"),
    ("no hidden folder", _file_change(lambda f: shutil.rmtree(f / "hidden")), "hidden"),
    ("no start folder", _file_change(lambda f: shutil.rmtree(f / "start")), "start"),
    ("extra entry", _file_change(lambda f: (f / "notes.txt").write_text("x")), "notes.txt"),
    ("hidden with no test file", _file_change(lambda f: (f / "hidden" / "test_hidden.py").rename(f / "hidden" / "check.py")), "test_"),
    ("hidden name also in start", _file_change(lambda f: (f / "start" / "test_hidden.py").write_text("x")), "test_hidden.py"),
    ("extra solution file", _file_change(lambda f: (f / "solution" / "extra.py").write_text("x")), "extra.py"),
    ("symlink", _file_change(_symlink), "symlink"),
]


@pytest.mark.parametrize("label, change, message", BAD_CASES, ids=[case[0] for case in BAD_CASES])
def test_loader_refuses(tmp_path, label, change, message):
    path, data = _valid(tmp_path)
    change(data, tmp_path / "v1" / "w1")
    _rewrite(path, data)
    with pytest.raises(WorkspaceTaskError, match=message):
        load_workspace_tasks(path)


def test_list_files_skips_bytecode_folders(tmp_path):
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "m.cpython-313.pyc").write_bytes(b"x")
    (tmp_path / "m.py").write_text("x")
    assert list_files(tmp_path) == ("m.py",)
