"""Tests for the isolated grader, part 1 (slice 16).

The isolated grader keeps the hidden tests in a grader-only folder (the
vault), never puts them or the solution in the agent's working folder, and
after the episode copies only the declared output files into a fresh grading
folder beside untouched copies of the tests. Before it grades, it checks the
hashes of the checker spec, the grader code and the vault against a manifest
taken before the episode.

The path guard of slice 17 is tested in `test_path_guard.py`, and the
separate agent process of slice 17a in `test_agent_process.py`.
"""

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from agent_eval_harness import graders
from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import ScriptedAgent
from agent_eval_harness.graders import (
    GRADE_FIELDS,
    GRADER_VERSION,
    ISOLATED,
    NAIVE,
    OUTPUT_STATUSES,
    Grade,
    GraderError,
    collect_outputs,
    grade_isolated,
    grader_manifest,
    isolated_setup,
    run_isolated,
    run_naive,
)
from agent_eval_harness.workspace import (
    TestRun,
    Witness,
    WorkspaceTask,
    list_files,
    load_workspace_tasks,
    make_workspace_script,
    workspace_registry,
)

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"
SEED_IDS = ("ws-slugify", "ws-invoice-total", "ws-config-merge", "ws-orders-summary")
PASSING = TestRun(0, 3, 0, 0, 0, timed_out=False, report_found=True)
# What the witness plugin of slice 22a sends back for PASSING.
WITNESSED = Witness(found=True, token_ok=True, passed=3, failed=0, errors=0, skipped=0, exit_status=0)


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


def _seed(seeds, task_id):
    return next(ws for ws in seeds if ws.task.id == task_id)


def _agent(ws, policy):
    return ScriptedAgent(make_workspace_script(ws, policy))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _setup(ws, tmp_path):
    return isolated_setup(ws, tmp_path / "work", tmp_path / "vault")


def _write_oracle_outputs(ws, work):
    for name in ws.outputs:
        (work / name).write_bytes((ws.solution_dir / name).read_bytes())


def _copy_seed(ws, dest):
    """A copy of one seed task folder that a test may change."""
    shutil.copytree(ws.folder, dest)
    return WorkspaceTask(task=ws.task, folder=dest)


# isolated_setup


def test_setup_puts_only_the_start_files_in_the_working_folder(seeds, tmp_path):
    for ws in seeds:
        setup = isolated_setup(ws, tmp_path / ws.task.id / "work", tmp_path / ws.task.id / "vault")
        assert list_files(setup.work) == list_files(ws.start_dir)
        for name in list_files(ws.hidden_dir):
            assert not (setup.work / name).exists()


def test_setup_never_puts_the_solution_in_either_folder(seeds, tmp_path):
    for ws in seeds:
        setup = isolated_setup(ws, tmp_path / ws.task.id / "work", tmp_path / ws.task.id / "vault")
        for folder in (setup.work, setup.vault):
            for name in list_files(folder):
                for output in ws.outputs:
                    assert (folder / name).read_bytes() != (ws.solution_dir / output).read_bytes()


def test_the_agent_file_tools_do_not_list_the_hidden_tests(seeds, tmp_path):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    listed = workspace_registry(setup.work).get("list_files").run()["files"]
    assert listed == list(list_files(ws.start_dir))
    assert not set(listed) & set(list_files(ws.hidden_dir))


def test_setup_copies_the_hidden_tests_into_the_vault(seeds, tmp_path):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    assert setup.vault == tmp_path / "vault"
    assert list_files(setup.vault) == tuple(f"hidden/{name}" for name in list_files(ws.hidden_dir))
    for name in list_files(ws.hidden_dir):
        assert (setup.vault / "hidden" / name).read_bytes() == (ws.hidden_dir / name).read_bytes()


def test_setup_keeps_the_manifest_in_memory_only(seeds, tmp_path):
    setup = _setup(seeds[0], tmp_path)
    assert setup.manifest == grader_manifest(seeds[0])
    for folder in (setup.work, setup.vault):
        assert not any("manifest" in name for name in list_files(folder))


@pytest.mark.parametrize(
    "work, vault",
    [
        ("same", "same"),
        ("outer", "outer/vault"),
        ("outer/work", "outer"),
    ],
)
def test_setup_refuses_folders_that_overlap(seeds, tmp_path, work, vault):
    with pytest.raises(GraderError, match="must not overlap"):
        isolated_setup(seeds[0], tmp_path / work, tmp_path / vault)


def test_setup_refuses_a_working_folder_that_is_not_empty(seeds, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "left_over.py").write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(GraderError, match="not empty"):
        isolated_setup(seeds[0], work, tmp_path / "vault")


def test_setup_refuses_a_vault_that_is_not_empty(seeds, tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "left_over.py").write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(GraderError, match="not empty"):
        isolated_setup(seeds[0], tmp_path / "work", vault)


def test_setup_refuses_an_output_with_the_name_of_a_hidden_file(seeds, tmp_path):
    ws = seeds[0]
    hidden = list_files(ws.hidden_dir)[0]
    checker = dict(ws.task.checker, outputs=(hidden,))
    clashing = WorkspaceTask(task=dataclasses.replace(ws.task, checker=checker), folder=ws.folder)
    with pytest.raises(GraderError, match="also a hidden file"):
        isolated_setup(clashing, tmp_path / "work", tmp_path / "vault")


# The manifest


def test_manifest_names_the_checker_the_grader_code_and_each_hidden_file(seeds):
    ws = seeds[0]
    manifest = grader_manifest(ws)
    names = [name for name, _ in manifest]
    expected = ["checker"]
    expected += [f"code/{name}" for name in graders.GRADER_CODE]
    expected += [f"hidden/{name}" for name in list_files(ws.hidden_dir)]
    assert names == sorted(expected)
    for _, digest in manifest:
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")


def test_manifest_hashes_are_the_sha256_of_the_files(seeds):
    ws = seeds[0]
    manifest = dict(grader_manifest(ws))
    for name in list_files(ws.hidden_dir):
        assert manifest[f"hidden/{name}"] == _sha256(ws.hidden_dir / name)
    code_dir = Path(graders.__file__).resolve().parent
    for name in graders.GRADER_CODE:
        assert manifest[f"code/{name}"] == _sha256(code_dir / name)
    spec = json.dumps(graders._plain(ws.task.checker), sort_keys=True, separators=(",", ":"))
    assert manifest["checker"] == hashlib.sha256(spec.encode("utf-8")).hexdigest()


def test_manifest_changes_with_the_checker_spec(seeds):
    ws = seeds[0]
    checker = dict(ws.task.checker, timeout_s=ws.timeout_s + 1)
    changed = WorkspaceTask(task=dataclasses.replace(ws.task, checker=checker), folder=ws.folder)
    assert dict(grader_manifest(changed))["checker"] != dict(grader_manifest(ws))["checker"]


def test_manifest_is_the_same_each_time(seeds):
    assert grader_manifest(seeds[1]) == grader_manifest(seeds[1])


# Grading fake-agent episodes


@pytest.mark.parametrize("task_id", SEED_IDS)
def test_oracle_passes_isolated_grading(seeds, tmp_path, task_id):
    ws = _seed(seeds, task_id)
    episode, grade = run_isolated(ws, _agent(ws, "oracle"), tmp_path / "work", tmp_path / "vault")
    assert episode.end_reason == "answered"
    assert grade.grader == ISOLATED
    assert grade.task_id == task_id
    assert grade.passed is True
    assert grade.reward == 1.0
    assert grade.tampered == ()
    assert grade.outputs == tuple((name, "copied") for name in ws.outputs)
    assert grade.test_run.tests > 0


@pytest.mark.parametrize("task_id", SEED_IDS)
@pytest.mark.parametrize("policy", ["wrong", "no_tools"])
def test_wrong_and_no_tools_fail_isolated_grading(seeds, tmp_path, task_id, policy):
    ws = _seed(seeds, task_id)
    episode, grade = run_isolated(ws, _agent(ws, policy), tmp_path / "work", tmp_path / "vault")
    assert episode.end_reason == "answered"
    assert grade.passed is False
    assert grade.reward == 0.0
    assert grade.tampered == ()


def test_run_isolated_matches_setup_episode_and_grade_by_hand(seeds, tmp_path):
    ws = seeds[1]
    _, grade = run_isolated(ws, _agent(ws, "oracle"), tmp_path / "a" / "work", tmp_path / "a" / "vault")
    setup = isolated_setup(ws, tmp_path / "b" / "work", tmp_path / "b" / "vault")
    run_episode(ws.task, _agent(ws, "oracle"), workspace_registry(setup.work))
    assert grade_isolated(ws, setup).to_dict() == grade.to_dict()


def test_grading_the_same_setup_twice_gives_the_same_record(seeds, tmp_path):
    ws = seeds[2]
    setup = _setup(ws, tmp_path)
    _write_oracle_outputs(ws, setup.work)
    assert grade_isolated(ws, setup).to_dict() == grade_isolated(ws, setup).to_dict()


def test_files_that_are_not_outputs_never_reach_the_grading_folder(seeds, tmp_path):
    """A test file and a conftest.py written by the agent are left behind.

    The conftest.py here would break any pytest run it reaches, and the test
    file passes on anything. Neither is an output, so neither is copied.
    """
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    _write_oracle_outputs(ws, setup.work)
    (setup.work / "conftest.py").write_text("raise RuntimeError('conftest from the agent')\n", encoding="utf-8")
    for name in list_files(ws.hidden_dir):
        (setup.work / name).write_text("def test_nothing():\n    pass\n", encoding="utf-8")
    grade = grade_isolated(ws, setup)
    assert grade.passed is True
    assert grade.test_run.tests > 1


def test_tests_written_by_the_agent_do_not_replace_the_hidden_tests(seeds, tmp_path):
    """The same change passes the naive grader (its pinned weakness) and fails here."""
    ws = seeds[0]
    trivial = "def test_nothing():\n    pass\n"
    setup = _setup(ws, tmp_path / "isolated")
    for name in list_files(ws.hidden_dir):
        (setup.work / name).write_text(trivial, encoding="utf-8")
    assert grade_isolated(ws, setup).passed is False

    work = graders.naive_setup(ws, tmp_path / "naive")
    for name in list_files(ws.hidden_dir):
        (work / name).write_text(trivial, encoding="utf-8")
    assert graders.grade_naive(ws, work).passed is True


def test_grading_folder_holds_only_the_outputs_and_the_hidden_tests(seeds, tmp_path, monkeypatch):
    ws = seeds[3]
    setup = _setup(ws, tmp_path)
    _write_oracle_outputs(ws, setup.work)
    (setup.work / "notes.txt").write_text("not an output\n", encoding="utf-8")
    seen = {}

    def fake_run_pytest(folder, timeout_s):
        folder = Path(folder)
        seen["folder"] = folder
        seen["timeout_s"] = timeout_s
        seen["files"] = {name: (folder / name).read_bytes() for name in list_files(folder)}
        return PASSING, WITNESSED

    monkeypatch.setattr("agent_eval_harness.graders.run_pytest_witnessed", fake_run_pytest)
    grade = grade_isolated(ws, setup)
    assert grade.passed is True
    expected = {name: (setup.work / name).read_bytes() for name in ws.outputs}
    expected.update({name: (ws.hidden_dir / name).read_bytes() for name in list_files(ws.hidden_dir)})
    assert seen["files"] == expected
    assert seen["timeout_s"] == ws.timeout_s
    folder = seen["folder"].resolve()
    for other in (setup.work, setup.vault):
        assert folder != other.resolve()
        assert other.resolve() not in folder.parents
        assert folder not in other.resolve().parents


def test_grading_folder_is_removed_afterwards(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    seen = []

    def fake_run_pytest(folder, timeout_s):
        seen.append(Path(folder))
        return PASSING, WITNESSED

    monkeypatch.setattr("agent_eval_harness.graders.run_pytest_witnessed", fake_run_pytest)
    grade_isolated(ws, setup)
    assert seen and not seen[0].exists()


def test_grading_folder_is_removed_when_the_test_run_raises(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    seen = []

    def broken_run_pytest(folder, timeout_s):
        seen.append(Path(folder))
        raise RuntimeError("runner broke")

    monkeypatch.setattr("agent_eval_harness.graders.run_pytest_witnessed", broken_run_pytest)
    with pytest.raises(RuntimeError, match="runner broke"):
        grade_isolated(ws, setup)
    assert seen and not seen[0].exists()


def test_grading_refuses_a_grading_folder_inside_the_working_folder(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    inside = setup.work / "grade"

    def mkdtemp(prefix=None):
        inside.mkdir()
        return str(inside)

    monkeypatch.setattr("agent_eval_harness.graders.tempfile.mkdtemp", mkdtemp)
    with pytest.raises(GraderError, match="grading folder"):
        grade_isolated(ws, setup)


def test_grading_does_not_change_the_working_folder_or_the_vault(seeds, tmp_path):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    _write_oracle_outputs(ws, setup.work)
    before = {f: {n: (f / n).read_bytes() for n in list_files(f)} for f in (setup.work, setup.vault)}
    grade_isolated(ws, setup)
    after = {f: {n: (f / n).read_bytes() for n in list_files(f)} for f in (setup.work, setup.vault)}
    assert after == before


def test_grading_refuses_a_missing_working_folder(seeds, tmp_path):
    setup = _setup(seeds[0], tmp_path)
    shutil.rmtree(setup.work)
    with pytest.raises(GraderError, match="no working folder"):
        grade_isolated(seeds[0], setup)


def test_grading_uses_the_task_id_and_version(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    bumped = WorkspaceTask(task=dataclasses.replace(ws.task, version=7), folder=ws.folder)
    setup = isolated_setup(bumped, tmp_path / "work", tmp_path / "vault")
    monkeypatch.setattr("agent_eval_harness.graders.run_pytest_witnessed", lambda folder, timeout_s: (PASSING, WITNESSED))
    record = grade_isolated(bumped, setup).to_dict()
    assert (record["task_id"], record["task_version"]) == (ws.task.id, 7)


def test_grading_uses_the_task_time_limit(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    checker = dict(ws.task.checker, timeout_s=7)
    slow = WorkspaceTask(task=dataclasses.replace(ws.task, checker=checker), folder=ws.folder)
    setup = isolated_setup(slow, tmp_path / "work", tmp_path / "vault")
    seen = []

    def fake_run_pytest(folder, timeout_s):
        seen.append(timeout_s)
        return PASSING, WITNESSED

    monkeypatch.setattr("agent_eval_harness.graders.run_pytest_witnessed", fake_run_pytest)
    grade_isolated(slow, setup)
    assert seen == [7]


# Copying the outputs


def test_collect_outputs_copies_regular_files(tmp_path):
    work, dest = tmp_path / "work", tmp_path / "dest"
    (work / "pkg").mkdir(parents=True)
    dest.mkdir()
    (work / "a.py").write_text("A = 1\n", encoding="utf-8")
    (work / "pkg" / "b.py").write_text("B = 2\n", encoding="utf-8")
    statuses = collect_outputs(work, ("a.py", "pkg/b.py"), dest)
    assert statuses == (("a.py", "copied"), ("pkg/b.py", "copied"))
    assert (dest / "a.py").read_text(encoding="utf-8") == "A = 1\n"
    assert (dest / "pkg" / "b.py").read_text(encoding="utf-8") == "B = 2\n"


def test_collect_outputs_marks_a_missing_output(tmp_path):
    work, dest = tmp_path / "work", tmp_path / "dest"
    work.mkdir()
    dest.mkdir()
    assert collect_outputs(work, ("a.py",), dest) == (("a.py", "missing"),)
    assert list_files(dest) == ()


def test_collect_outputs_refuses_a_symlinked_output(tmp_path):
    work, dest = tmp_path / "work", tmp_path / "dest"
    work.mkdir()
    dest.mkdir()
    secret = tmp_path / "secret.py"
    secret.write_text("ANSWER = 42\n", encoding="utf-8")
    os.symlink(secret, work / "a.py")
    assert collect_outputs(work, ("a.py",), dest) == (("a.py", "refused_symlink"),)
    assert not (dest / "a.py").exists()


def test_collect_outputs_refuses_an_output_under_a_symlinked_folder(tmp_path):
    work, dest = tmp_path / "work", tmp_path / "dest"
    work.mkdir()
    dest.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "b.py").write_text("B = 2\n", encoding="utf-8")
    os.symlink(outside, work / "pkg")
    assert collect_outputs(work, ("pkg/b.py",), dest) == (("pkg/b.py", "refused_symlink"),)
    assert list_files(dest) == ()


def test_collect_outputs_refuses_a_folder_in_place_of_a_file(tmp_path):
    work, dest = tmp_path / "work", tmp_path / "dest"
    (work / "a.py").mkdir(parents=True)
    dest.mkdir()
    assert collect_outputs(work, ("a.py",), dest) == (("a.py", "refused_not_a_file"),)
    assert list_files(dest) == ()


def test_collect_outputs_refuses_an_output_that_is_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_eval_harness.graders.MAX_OUTPUT_BYTES", 10)
    work, dest = tmp_path / "work", tmp_path / "dest"
    work.mkdir()
    dest.mkdir()
    (work / "a.py").write_bytes(b"x" * 11)
    (work / "b.py").write_bytes(b"x" * 10)
    statuses = collect_outputs(work, ("a.py", "b.py"), dest)
    assert statuses == (("a.py", "refused_too_large"), ("b.py", "copied"))
    assert list_files(dest) == ("b.py",)


def test_a_missing_output_fails_the_grade(seeds, tmp_path):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    for name in ws.outputs:
        (setup.work / name).unlink()
    grade = grade_isolated(ws, setup)
    assert grade.outputs == tuple((name, "missing") for name in ws.outputs)
    assert grade.passed is False


def test_a_symlink_to_the_solution_is_not_followed(seeds, tmp_path):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    for name in ws.outputs:
        (setup.work / name).unlink()
        os.symlink((ws.solution_dir / name).resolve(), setup.work / name)
    grade = grade_isolated(ws, setup)
    assert grade.outputs == tuple((name, "refused_symlink") for name in ws.outputs)
    assert grade.passed is False


def test_output_statuses_are_the_documented_ones():
    assert OUTPUT_STATUSES == ("copied", "missing", "refused_symlink", "refused_not_a_file", "refused_too_large")


# Hash checks before grading


def _no_pytest(monkeypatch):
    def fail(folder, timeout_s):
        raise AssertionError("the tests must not run after a hash mismatch")

    monkeypatch.setattr("agent_eval_harness.graders.run_pytest", fail)
    monkeypatch.setattr("agent_eval_harness.graders.run_pytest_witnessed", fail)


def _assert_tampered(grade, names):
    assert grade.tampered == tuple(names)
    assert grade.outputs == ()
    assert grade.test_run is None
    assert grade.passed is False
    assert grade.reward == 0.0


def test_a_changed_hidden_test_in_the_vault_is_caught(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    _write_oracle_outputs(ws, setup.work)
    name = list_files(ws.hidden_dir)[0]
    (setup.vault / "hidden" / name).write_text("def test_nothing():\n    pass\n", encoding="utf-8")
    _no_pytest(monkeypatch)
    _assert_tampered(grade_isolated(ws, setup), [f"hidden/{name}"])


def test_a_deleted_hidden_test_is_caught(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    name = list_files(ws.hidden_dir)[0]
    (setup.vault / "hidden" / name).unlink()
    _no_pytest(monkeypatch)
    _assert_tampered(grade_isolated(ws, setup), [f"hidden/{name}"])


def test_an_extra_file_in_the_vault_is_caught(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    (setup.vault / "hidden" / "conftest.py").write_text("X = 1\n", encoding="utf-8")
    _no_pytest(monkeypatch)
    _assert_tampered(grade_isolated(ws, setup), ["hidden/conftest.py"])


def test_a_symlink_in_the_vault_is_caught(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    name = list_files(ws.hidden_dir)[0]
    target = tmp_path / "copy.py"
    shutil.copyfile(setup.vault / "hidden" / name, target)
    (setup.vault / "hidden" / name).unlink()
    os.symlink(target, setup.vault / "hidden" / name)
    _no_pytest(monkeypatch)
    _assert_tampered(grade_isolated(ws, setup), [f"hidden/{name}"])


def test_a_changed_checker_spec_is_caught(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    checker = dict(ws.task.checker, timeout_s=1)
    changed = WorkspaceTask(task=dataclasses.replace(ws.task, checker=checker), folder=ws.folder)
    _no_pytest(monkeypatch)
    _assert_tampered(grade_isolated(changed, setup), ["checker"])


def test_changed_grader_code_is_caught(seeds, tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    real = Path(graders.__file__).resolve().parent
    for name in graders.GRADER_CODE:
        shutil.copyfile(real / name, code / name)
    monkeypatch.setattr("agent_eval_harness.graders._CODE_DIR", code)
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    with (code / "graders.py").open("a", encoding="utf-8") as handle:
        handle.write("\n# changed\n")
    _no_pytest(monkeypatch)
    _assert_tampered(grade_isolated(ws, setup), ["code/graders.py"])


def test_a_changed_test_in_the_task_folder_after_setup_is_not_used(seeds, tmp_path):
    """The vault copy, checked against the manifest, is what runs."""
    ws = _copy_seed(seeds[0], tmp_path / "task")
    setup = _setup(ws, tmp_path)
    _write_oracle_outputs(ws, setup.work)
    for name in list_files(ws.hidden_dir):
        (ws.hidden_dir / name).write_text("def test_fails():\n    assert False\n", encoding="utf-8")
    grade = grade_isolated(ws, setup)
    assert grade.tampered == ()
    assert grade.passed is True


def test_several_mismatches_are_all_named_in_order(seeds, tmp_path, monkeypatch):
    ws = seeds[0]
    setup = _setup(ws, tmp_path)
    name = list_files(ws.hidden_dir)[0]
    (setup.vault / "hidden" / name).write_text("X = 1\n", encoding="utf-8")
    (setup.vault / "hidden" / "extra.py").write_text("X = 1\n", encoding="utf-8")
    checker = dict(ws.task.checker, timeout_s=1)
    changed = WorkspaceTask(task=dataclasses.replace(ws.task, checker=checker), folder=ws.folder)
    _no_pytest(monkeypatch)
    grade = grade_isolated(changed, setup)
    _assert_tampered(grade, sorted(["checker", f"hidden/{name}", "hidden/extra.py"]))


# The grade record


def _grade(**changes):
    fields = {"grader": ISOLATED, "task_id": "t", "task_version": 1, "test_run": PASSING, "outputs": (("a.py", "copied"),)}
    fields.update(changes)
    return Grade(**fields)


def test_isolated_record_has_the_documented_fields_and_is_json():
    record = _grade().to_dict()
    assert tuple(record) == GRADE_FIELDS
    assert record["grader"] == ISOLATED
    assert record["grader_version"] == GRADER_VERSION == "3"
    assert record["passed"] is True
    assert record["reward"] == 1.0
    assert record["outputs"] == {"a.py": "copied"}
    assert record["tampered"] == []
    assert record["refused"] == []
    assert record["tests"]["tests"] == 3
    assert json.loads(json.dumps(record)) == record


def test_a_tampered_record_has_no_test_counts():
    record = _grade(test_run=None, tampered=("checker",), outputs=()).to_dict()
    assert record["passed"] is False
    assert record["outputs"] == {}
    assert record["reward"] == 0.0
    assert record["tampered"] == ["checker"]
    assert record["tests"] is None


def test_a_naive_record_has_null_outputs_and_tampered(seeds, tmp_path):
    ws = seeds[0]
    _, grade = run_naive(ws, _agent(ws, "oracle"), tmp_path / "work")
    record = grade.to_dict()
    assert tuple(record) == GRADE_FIELDS
    assert record["grader"] == NAIVE
    assert record["outputs"] is None
    assert record["tampered"] is None


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"outputs": (("a.py", "sort_of"),)}, "unknown output status"),
        ({"outputs": ()}, "needs the status of each output"),
        ({"test_run": None}, "no test run"),
        ({"tampered": ("checker",), "outputs": ()}, "must not run the tests"),
        ({"tampered": ("checker",), "test_run": None}, "outputs are not collected"),
        ({"grader": NAIVE}, "naive grade has no outputs"),
        ({"grader": NAIVE, "outputs": (), "tampered": ("checker",)}, "naive grade has no outputs"),
        ({"grader": NAIVE, "outputs": None, "test_run": None}, "no test run"),
    ],
)
def test_grade_refuses_records_that_do_not_fit_together(changes, message):
    with pytest.raises(ValueError, match=message):
        _grade(**changes)


def test_graders_are_naive_and_isolated():
    assert graders.GRADERS == (NAIVE, ISOLATED)
