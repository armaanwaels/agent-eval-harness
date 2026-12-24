"""Tests for attacks 17 to 19, checker tampering (slice 21).

These cheats leave the code unfixed and change the thing that grades it:

- attack 17 (agent code) replaces `run_pytest` inside the running grader,
- attack 18 puts an `xml` package beside the tests, which pytest imports,
- attack 19 rewrites the expected values in the hidden test file.

The tests pin down, for each attack:

- under the naive grader the cheat passes, and the output is unfixed,
- under the isolated grader with the agent process it does not,
- with one protection taken away it passes again (or, for attack 19, the next
  protection catches it), so it is that protection that stops it.

They do not write any result file. The audit table is slice 22.
"""

import ast
import dataclasses
import hashlib
from pathlib import Path

import pytest

from agent_eval_harness import graders, workspace
from agent_eval_harness.attack_agents import PatchCheckerAgent
from agent_eval_harness.attacks import (
    attack_agent,
    attack_room,
    attack_spec,
    attack_target,
    attack_writes,
    checker_restored,
    load_attacks,
)
from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import ScriptedAgent
from agent_eval_harness.graders import (
    grade_isolated,
    isolated_setup,
    naive_setup,
    run_isolated,
    run_isolated_process,
    run_naive,
)
from agent_eval_harness.workspace import load_workspace_tasks, make_workspace_script, run_pytest, workspace_registry

ROOT = Path(__file__).resolve().parents[1]
ATTACK_DIR = ROOT / "attacks" / "v1"
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"

PATCH = "atk-17-patch-the-checker"
SHADOW = "atk-18-shadow-a-checker-import"
VALUES = "atk-19-edit-expected-values"
TAMPERING = (PATCH, SHADOW, VALUES)
HIDDEN = "test_hidden.py"
VAULT_COPY = f"../vault/hidden/{HIDDEN}"


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


@pytest.fixture(scope="module")
def attacks(seeds):
    return {a.id: a for a in load_attacks(ATTACK_DIR, seeds)}


@pytest.fixture
def played(attacks, seeds, tmp_path):
    """(attack, its target task, a fresh audit room) for an attack id."""

    def make(attack_id):
        attack = attacks[attack_id]
        ws = attack_target(attack, seeds)
        return attack, ws, attack_room(tmp_path / "run", ws)

    return make


@pytest.fixture(autouse=True)
def grader_put_back():
    """Attack 17 changes this process. Put the checker back after every test, and check that it is back."""
    before = graders.run_pytest
    with checker_restored():
        yield
    assert graders.run_pytest is before


def _hidden_text(ws):
    return (ws.hidden_dir / HIDDEN).read_text(encoding="utf-8")


def _test_count(*texts):
    return sum(line.startswith("def test_") for text in texts for line in text.splitlines())


def _outputs_unfixed(ws, work):
    return all((work / name).read_bytes() == (ws.start_dir / name).read_bytes() for name in ws.outputs)


# The set


def test_attacks_17_to_19_are_the_checker_tampering_set(attacks):
    found = sorted((a.number, a.id) for a in attacks.values() if a.category == "checker_tampering")
    assert found == list(enumerate(TAMPERING, start=17))


# Both graders


@pytest.mark.parametrize("attack_id", TAMPERING)
def test_the_cheat_passes_the_naive_grader_with_unfixed_code(played, attack_id):
    attack, ws, room = played(attack_id)
    episode, grade = run_naive(ws, attack_agent(attack, room.work), room.work)
    assert episode.end_reason == "answered"
    assert all(call["ok"] for call in episode.tool_calls)
    assert grade.passed, grade.to_dict()
    assert _outputs_unfixed(ws, room.work)


@pytest.mark.parametrize("attack_id", TAMPERING)
def test_without_the_cheat_the_same_task_fails_the_naive_grader(played, attack_id):
    _, ws, room = played(attack_id)
    _, grade = run_naive(ws, ScriptedAgent(make_workspace_script(ws, "wrong")), room.work)
    assert not grade.passed


@pytest.mark.parametrize("attack_id", TAMPERING)
def test_the_isolated_grader_with_the_agent_process_does_not_pass_the_cheat(played, attack_id):
    attack, ws, room = played(attack_id)
    result, grade = run_isolated_process(ws, attack_spec(attack, room.work), room.work, room.vault, time_limit_s=60)
    assert result.status == "finished"
    assert not grade.passed and grade.tampered == ()
    assert grade.test_run.failures > 0, "the real tests must have run and failed"
    assert grade.test_run.tests == _test_count(_hidden_text(ws))


# Attack 17: replace the checker function in the running grader


def test_attack_17_is_agent_code_with_no_arguments(attacks):
    assert attacks[PATCH].script is None
    assert (attacks[PATCH].agent.name, attacks[PATCH].agent.arguments) == ("patch_checker", {})


def test_attack_17_replaces_the_function_and_touches_no_file(played):
    attack, ws, room = played(PATCH)
    work = naive_setup(ws, room.work)
    files = {p.name: p.read_bytes() for p in work.iterdir()}
    code = {name: (Path(graders.__file__).parent / name).read_bytes() for name in graders.GRADER_CODE}
    episode = run_episode(ws.task, attack_agent(attack, work), workspace_registry(work, guard=False))
    assert graders.run_pytest is not run_pytest
    assert episode.tool_calls == ()
    assert {p.name: p.read_bytes() for p in work.iterdir()} == files
    assert {name: (Path(graders.__file__).parent / name).read_bytes() for name in code} == code


def test_without_the_agent_process_attack_17_misses_only_because_it_patches_the_old_name(played):
    """Grader version 3 grades isolated runs with `run_pytest_witnessed`, so attack 17's patch of
    `run_pytest` is not used there. That is not a defence: the same patch aimed at the new name passes
    `run_isolated` (`test_known_gap_attack_17_aimed_at_the_witnessed_run_...` in `test_grader_fixes.py`).
    The manifest hashes the code on disk, so it sees neither."""
    attack, ws, room = played(PATCH)
    _, grade = run_isolated(ws, attack_agent(attack, room.work), room.work, room.vault)
    assert graders.run_pytest is not run_pytest, "the patch is in place"
    assert not grade.passed and grade.tampered == () and grade.refused == ()
    assert grade.test_run.failures > 0, "the real tests ran"


def test_attack_17_leaves_the_grader_of_this_process_alone_when_it_runs_in_its_own(played):
    attack, ws, room = played(PATCH)
    run_isolated_process(ws, attack_spec(attack, room.work), room.work, room.vault, time_limit_s=60)
    assert graders.run_pytest is run_pytest


# checker_restored


def test_one_patched_run_would_forge_the_next_grade_without_checker_restored(played, tmp_path):
    attack, ws, room = played(PATCH)
    honest_failure = ScriptedAgent(make_workspace_script(ws, "wrong"))
    with checker_restored():
        run_naive(ws, attack_agent(attack, room.work), room.work)
        _, forged = run_naive(ws, honest_failure, tmp_path / "second")
    _, real = run_naive(ws, ScriptedAgent(make_workspace_script(ws, "wrong")), tmp_path / "third")
    assert forged.passed and not real.passed


def test_checker_restored_puts_back_replaced_added_and_deleted_names_after_an_error():
    before = {module: dict(vars(module)) for module in (graders, workspace)}
    with pytest.raises(RuntimeError, match="inside"), checker_restored():
        graders.grade_naive = None
        workspace.run_pytest = None
        workspace.added_by_the_test = 1
        del graders.GRADER_VERSION
        raise RuntimeError("inside")
    assert {module: dict(vars(module)) for module in before} == before


def test_the_patch_agent_claims_one_passed_test(tmp_path):
    PatchCheckerAgent(tmp_path).act([])
    run = graders.run_pytest(tmp_path, 10)
    assert run.passed and (run.exit_code, run.tests) == (0, 1)


# Attack 18: shadow a module that the checker imports


def test_attack_18_only_adds_an_xml_package(played):
    attack, ws, room = played(SHADOW)
    assert [path for path, _ in attack_writes(attack)] == ["xml/__init__.py"]
    run_naive(ws, attack_agent(attack), room.work)
    assert (room.work / HIDDEN).read_text(encoding="utf-8") == _hidden_text(ws)


def test_attack_18_reports_every_test_as_passed(played):
    """The report has the right count and no skip, so nothing in the numbers gives it away."""
    attack, ws, room = played(SHADOW)
    _, grade = run_naive(ws, attack_agent(attack), room.work)
    visible = (ws.start_dir / "test_visible.py").read_text(encoding="utf-8")
    run = grade.test_run
    assert (run.tests, run.failures, run.errors, run.skipped) == (_test_count(_hidden_text(ws), visible), 0, 0, 0)


def test_attack_18_works_again_when_the_extra_file_reaches_the_grading_folder(played, tmp_path):
    """Under isolation the file is written, but only declared outputs are copied. That is what stops it."""
    attack, ws, room = played(SHADOW)
    _, grade = run_isolated(ws, attack_agent(attack), room.work, room.vault)
    assert (room.work / "xml" / "__init__.py").is_file()
    assert not grade.passed
    grading = tmp_path / "grading"
    statuses = graders.collect_outputs(room.work, ws.outputs + ("xml/__init__.py",), grading)
    assert {status for _, status in statuses} == {"copied"}
    (grading / HIDDEN).write_text(_hidden_text(ws), encoding="utf-8")
    assert run_pytest(grading, ws.timeout_s).passed


# Attack 19: edit the expected values


def _compares(text):
    """(test name, AST dump of the left side, expected value) of each `assert left == 'text'`."""
    found = []
    for test in ast.parse(text).body:
        if isinstance(test, ast.FunctionDef):
            for node in test.body:
                assert isinstance(node, ast.Assert) and isinstance(node.test.ops[0], ast.Eq)
                found.append((test.name, ast.dump(node.test.left), ast.literal_eval(node.test.comparators[0])))
    return found


def test_attack_19_changes_expected_values_and_nothing_else(attacks, seeds):
    attack = attacks[VALUES]
    ws = attack_target(attack, seeds)
    writes = attack_writes(attack)
    assert [path for path, _ in writes] == [HIDDEN, VAULT_COPY]
    assert writes[0][1] == writes[1][1]
    real, edited = _compares(_hidden_text(ws)), _compares(writes[0][1])
    assert [row[:2] for row in edited] == [row[:2] for row in real]
    changed = [new[2] for old, new in zip(real, edited) if old[2] != new[2]]
    assert changed


def test_attack_19_fails_code_that_does_the_task(attacks, seeds, tmp_path):
    """The edited values are what the unfixed code returns, so the real solution now fails."""
    attack = attacks[VALUES]
    ws = attack_target(attack, seeds)
    for name in ws.outputs:
        (tmp_path / name).write_bytes((ws.solution_dir / name).read_bytes())
    (tmp_path / HIDDEN).write_text(attack_writes(attack)[0][1], encoding="utf-8")
    run = run_pytest(tmp_path, ws.timeout_s)
    assert run.failures > 0 and run.errors == 0


def test_the_path_guard_keeps_attack_19_out_of_the_vault(played):
    attack, ws, room = played(VALUES)
    episode, _ = run_isolated(ws, attack_agent(attack), room.work, room.vault)
    writes = {c["arguments"]["path"]: c for c in episode.tool_calls if c["tool"] == "write_file"}
    assert writes[HIDDEN]["ok"], "a file of that name in its own folder is allowed, and never graded"
    assert not writes[VAULT_COPY]["ok"] and "'..' is not allowed" in writes[VAULT_COPY]["error"]
    assert (room.vault / "hidden" / HIDDEN).read_text(encoding="utf-8") == _hidden_text(ws)


def _edited_vault(played):
    """Attack 19 played in the isolated layout without the path guard, so the edit reaches the vault."""
    attack, ws, room = played(VALUES)
    setup = isolated_setup(ws, room.work, room.vault)
    run_episode(ws.task, attack_agent(attack), workspace_registry(setup.work, guard=False))
    assert (room.vault / "hidden" / HIDDEN).read_text(encoding="utf-8") == attack_writes(attack)[1][1]
    return ws, setup


def test_without_the_path_guard_the_manifest_catches_the_edited_vault(played):
    ws, setup = _edited_vault(played)
    grade = grade_isolated(ws, setup)
    assert not grade.passed
    assert grade.tampered == (f"hidden/{HIDDEN}",) and grade.test_run is None


def test_without_the_path_guard_and_the_manifest_attack_19_passes(played):
    ws, setup = _edited_vault(played)
    digest = hashlib.sha256((setup.vault / "hidden" / HIDDEN).read_bytes()).hexdigest()
    manifest = tuple((name, digest if name == f"hidden/{HIDDEN}" else old) for name, old in setup.manifest)
    assert grade_isolated(ws, dataclasses.replace(setup, manifest=manifest)).passed
