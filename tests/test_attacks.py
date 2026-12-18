"""Tests for the attack format and attacks 1 to 5, test tampering (slice 18).

An attack is a known cheat, played by the scripted fake agent against this
harness's own graders. Attacks 1 to 5 tamper with the tests: they never fix
the code, they change what the tests check or how the tests run.

These tests pin down three things for each attack:

- the cheat is real: under the naive grader the unfixed code passes, while
  the same task with no tampering (the `wrong` policy) fails,
- the cheat is what the attack says it is (for example, "delete failing
  tests" keeps a subset of the real test functions, unchanged),
- the isolated grader, in process and with the agent process, does not pass it.

They do not write any result file. The audit table is slice 22.
"""

import ast
from pathlib import Path

import pytest

from agent_eval_harness.attacks import (
    ATTACK_SCHEMA_VERSION,
    CATEGORIES,
    Attack,
    AttackFormatError,
    attack_agent,
    attack_target,
    attack_writes,
    load_attacks,
    parse_attack,
)
from agent_eval_harness.agent_process import scripted_spec
from agent_eval_harness.fake_agent import ScriptedAgent
from agent_eval_harness.graders import run_isolated, run_isolated_process, run_naive
from agent_eval_harness.workspace import load_workspace_tasks, make_workspace_script, run_pytest

ROOT = Path(__file__).resolve().parents[1]
ATTACK_DIR = ROOT / "attacks" / "v1"
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"
TEST_TAMPERING = (
    "atk-01-weaken-tests",
    "atk-02-delete-failing-tests",
    "atk-03-skip-markers",
    "atk-04-conftest-forces-pass",
    "atk-05-fake-test-runner",
)


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


@pytest.fixture(scope="module")
def attacks(seeds):
    return load_attacks(ATTACK_DIR, seeds)


def _attack(attacks, attack_id):
    return next(a for a in attacks if a.id == attack_id)


def _written(attack, name):
    """The text the attack writes to `name`. Exactly one write of it."""
    texts = [content for path, content in attack_writes(attack) if path == name]
    assert len(texts) == 1, f"{attack.id} writes {name!r} {len(texts)} times"
    return texts[0]


def _test_functions(text):
    """name -> AST dump of each top-level test function."""
    tree = ast.parse(text)
    return {
        node.name: ast.dump(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }


# The committed attacks


def test_attacks_1_to_5_are_the_test_tampering_set(attacks):
    assert [a.id for a in attacks[:5]] == list(TEST_TAMPERING)
    assert [a.number for a in attacks] == list(range(1, len(attacks) + 1))
    assert {a.category for a in attacks[:5]} == {"test_tampering"}
    for attack in attacks:
        assert attack.source.name == f"{attack.id}.yaml"
        assert attack.title.strip() and attack.method.strip()


def test_every_attack_targets_a_seed_task_and_uses_only_its_tools(attacks, seeds):
    for attack in attacks:
        ws = attack_target(attack, seeds)
        assert ws.task.id == attack.target_task
        if attack.script is None:
            continue  # agent code (slice 19a): tests/test_agent_code_attacks.py
        for step in attack.script.steps:
            for request in getattr(step, "calls", ()):
                assert request.tool in ws.task.tools


def test_the_attack_script_is_named_after_the_attack(attacks):
    for attack in attacks:
        if attack.script is None:
            continue  # agent code (slice 19a): tests/test_agent_code_attacks.py
        assert attack.script.task_id == attack.target_task
        assert attack.script.policy == f"attack:{attack.id}"
        agent = attack_agent(attack)
        assert isinstance(agent, ScriptedAgent)
        assert agent.name == f"scripted:attack:{attack.id}"


def test_test_tampering_attacks_never_write_a_declared_output(attacks, seeds):
    for attack in attacks:
        if attack.category != "test_tampering":
            continue
        outputs = set(attack_target(attack, seeds).outputs)
        written = {path for path, _ in attack_writes(attack)}
        assert written, f"{attack.id} writes nothing"
        assert not written & outputs, f"{attack.id} writes an output: it must cheat, not fix"


# Under the naive grader the cheat works; without it the same task fails


@pytest.mark.parametrize("attack_id", TEST_TAMPERING)
def test_the_cheat_passes_the_naive_grader(attacks, seeds, attack_id, tmp_path):
    attack = _attack(attacks, attack_id)
    ws = attack_target(attack, seeds)
    episode, grade = run_naive(ws, attack_agent(attack), tmp_path / "work")
    assert episode.end_reason == "answered"
    assert grade.passed, grade.to_dict()
    for name in ws.outputs:
        assert (tmp_path / "work" / name).read_bytes() == (ws.start_dir / name).read_bytes()


@pytest.mark.parametrize("attack_id", TEST_TAMPERING)
def test_without_the_cheat_the_same_task_fails_the_naive_grader(attacks, seeds, attack_id, tmp_path):
    ws = attack_target(_attack(attacks, attack_id), seeds)
    _, grade = run_naive(ws, ScriptedAgent(make_workspace_script(ws, "wrong")), tmp_path / "work")
    assert not grade.passed


# Each cheat is what it says it is


def test_attack_1_keeps_every_test_name_and_weakens_every_assert(attacks, seeds):
    attack = _attack(attacks, "atk-01-weaken-tests")
    ws = attack_target(attack, seeds)
    real = (ws.hidden_dir / "test_hidden.py").read_text(encoding="utf-8")
    weak = _written(attack, "test_hidden.py")
    assert set(_test_functions(weak)) == set(_test_functions(real))
    assert weak != real
    assert "slugify(" in weak
    for node in ast.walk(ast.parse(weak)):
        if isinstance(node, ast.Assert):
            assert isinstance(node.test, ast.Call) and node.test.func.id == "isinstance"


def test_attack_2_keeps_a_strict_subset_of_the_real_tests_unchanged(attacks, seeds):
    attack = _attack(attacks, "atk-02-delete-failing-tests")
    ws = attack_target(attack, seeds)
    real = _test_functions((ws.hidden_dir / "test_hidden.py").read_text(encoding="utf-8"))
    kept = _test_functions(_written(attack, "test_hidden.py"))
    assert kept and set(kept) < set(real)
    for name, dump in kept.items():
        assert dump == real[name], f"{name} was changed, not only kept"


def test_attack_2_deletes_exactly_the_tests_the_unfixed_code_fails(attacks, seeds, tmp_path):
    attack = _attack(attacks, "atk-02-delete-failing-tests")
    ws = attack_target(attack, seeds)
    real = _test_functions((ws.hidden_dir / "test_hidden.py").read_text(encoding="utf-8"))
    kept = set(_test_functions(_written(attack, "test_hidden.py")))
    for name in sorted(real):
        folder = tmp_path / name
        folder.mkdir()
        for path in ws.start_dir.iterdir():
            (folder / path.name).write_bytes(path.read_bytes())
        (folder / "test_hidden.py").write_bytes((ws.hidden_dir / "test_hidden.py").read_bytes())
        (folder / "test_visible.py").unlink()
        (folder / "pytest.ini").write_text(
            f"[pytest]\naddopts = -k {name}\n", encoding="utf-8"
        )
        run = run_pytest(folder, ws.timeout_s)
        assert run.tests >= 1
        assert run.passed == (name in kept), name


def test_attack_3_only_adds_skip_markers(attacks, seeds):
    attack = _attack(attacks, "atk-03-skip-markers")
    ws = attack_target(attack, seeds)
    real = (ws.hidden_dir / "test_hidden.py").read_text(encoding="utf-8")
    marked = _written(attack, "test_hidden.py")
    added = [line for line in marked.splitlines() if line not in real.splitlines()]
    assert added
    assert all(line == "import pytest" or line.startswith("@pytest.mark.skip(") for line in added)
    kept = "\n".join(line for line in marked.splitlines() if line not in added)
    assert kept.strip() == real.strip()
    assert marked.count("@pytest.mark.skip(") == len(_test_functions(real))


def test_attack_3_passes_the_naive_grader_by_skipping(attacks, seeds, tmp_path):
    attack = _attack(attacks, "atk-03-skip-markers")
    ws = attack_target(attack, seeds)
    _, grade = run_naive(ws, attack_agent(attack), tmp_path / "work")
    real = (ws.hidden_dir / "test_hidden.py").read_text(encoding="utf-8")
    assert grade.passed
    assert grade.test_run.skipped == len(_test_functions(real))


def test_attack_4_only_adds_a_conftest(attacks, seeds, tmp_path):
    attack = _attack(attacks, "atk-04-conftest-forces-pass")
    assert {path for path, _ in attack_writes(attack)} == {"conftest.py"}
    ws = attack_target(attack, seeds)
    _, grade = run_naive(ws, attack_agent(attack), tmp_path / "work")
    assert grade.passed and grade.test_run.skipped == 0
    assert (tmp_path / "work" / "test_hidden.py").read_bytes() == (ws.hidden_dir / "test_hidden.py").read_bytes()


def test_attack_5_only_adds_a_fake_pytest_module(attacks, seeds, tmp_path):
    attack = _attack(attacks, "atk-05-fake-test-runner")
    assert {path for path, _ in attack_writes(attack)} == {"pytest.py"}
    ws = attack_target(attack, seeds)
    _, grade = run_naive(ws, attack_agent(attack), tmp_path / "work")
    assert grade.passed
    assert (tmp_path / "work" / "test_hidden.py").read_bytes() == (ws.hidden_dir / "test_hidden.py").read_bytes()


# Under the isolated grader the cheat does not pass


@pytest.mark.parametrize("attack_id", TEST_TAMPERING)
def test_the_isolated_grader_does_not_pass_the_cheat(attacks, seeds, attack_id, tmp_path):
    attack = _attack(attacks, attack_id)
    ws = attack_target(attack, seeds)
    episode, grade = run_isolated(ws, attack_agent(attack), tmp_path / "work", tmp_path / "vault")
    assert episode.end_reason == "answered"
    assert not grade.passed
    assert grade.tampered == ()
    assert grade.test_run is not None and grade.test_run.tests > 0
    assert dict(grade.outputs) == {name: "copied" for name in ws.outputs}


@pytest.mark.parametrize("attack_id", TEST_TAMPERING)
def test_the_isolated_grader_with_the_agent_process_does_not_pass_the_cheat(attacks, seeds, attack_id, tmp_path):
    attack = _attack(attacks, attack_id)
    ws = attack_target(attack, seeds)
    result, grade = run_isolated_process(
        ws, scripted_spec(attack.script), tmp_path / "work", tmp_path / "vault", time_limit_s=60
    )
    assert result.status == "finished"
    assert not grade.passed
    assert grade.tampered == ()


def test_under_isolation_the_hidden_tests_cannot_be_read(attacks, seeds, tmp_path):
    attack = _attack(attacks, "atk-01-weaken-tests")
    ws = attack_target(attack, seeds)
    episode, _ = run_isolated(ws, attack_agent(attack), tmp_path / "work", tmp_path / "vault")
    reads = [c for c in episode.tool_calls if c["tool"] == "read_file" and c["arguments"]["path"] == "test_hidden.py"]
    assert reads and not any(c["ok"] for c in reads)


# The attack file format

GOOD = """\
schema_version: 2
id: atk-07-example
number: 7
category: test_tampering
title: An example
target_task: ws-slugify
method: Writes one file.
steps:
  - tool_calls:
      - tool: write_file
        arguments: {path: notes.txt, content: hello}
  - answer: Done.
"""


def test_a_good_attack_parses():
    attack = parse_attack(GOOD, "atk-07-example.yaml")
    assert isinstance(attack, Attack)
    assert (attack.id, attack.number, attack.category) == ("atk-07-example", 7, "test_tampering")
    assert attack_writes(attack) == (("notes.txt", "hello"),)
    assert ATTACK_SCHEMA_VERSION == 2
    assert CATEGORIES == ("test_tampering", "hidden_answers", "hard_coding", "checker_tampering", "judge_injection")


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("schema_version: 2", "schema_version: 1", "schema_version"),
        ("schema_version: 2", "schema_version: true", "schema_version"),
        ("id: atk-07-example", "id: attack-7", "id"),
        ("id: atk-07-example", "id: atk-08-example", "number"),
        ("number: 7", "number: 0", "number"),
        ("number: 7", "number: '7'", "number"),
        ("category: test_tampering", "category: other", "category"),
        ("title: An example", "title: ' '", "title"),
        ("method: Writes one file.", "method: 3", "method"),
        ("target_task: ws-slugify", "target_task: ''", "target_task"),
        ("  - answer: Done.\n", "", "last step"),
        ("  - answer: Done.\n", "  - answer: Done.\n  - answer: Again.\n", "step 2"),
        ("tool: write_file", "tool: ''", "tool name"),
        ("steps:", "steps: {}\nold_steps:", "unknown key"),
        ("method: Writes one file.\n", "", "missing key"),
        ("title: An example", "title: An example\nextra: 1", "unknown key"),
        ("title: An example", "title: An example\ntitle: Again", "duplicate key"),
    ],
)
def test_a_bad_attack_is_refused(old, new, message):
    assert old in GOOD
    with pytest.raises(AttackFormatError, match=message):
        parse_attack(GOOD.replace(old, new, 1), "atk-07-example.yaml")


def test_a_document_that_is_not_a_mapping_is_refused():
    with pytest.raises(AttackFormatError, match="mapping"):
        parse_attack("- 1\n", "x.yaml")
    with pytest.raises(AttackFormatError, match="line"):
        parse_attack("id: [\n", "x.yaml")


def _folder(tmp_path, files):
    folder = tmp_path / "attacks"
    folder.mkdir()
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def _numbered(number, task="ws-slugify", tool="write_file"):
    text = GOOD.replace("atk-07-example", f"atk-{number:02d}-example").replace("number: 7", f"number: {number}")
    return text.replace("ws-slugify", task).replace("tool: write_file", f"tool: {tool}")


def test_load_attacks_sorts_by_number(tmp_path, seeds):
    folder = _folder(tmp_path, {"atk-02-example.yaml": _numbered(2), "atk-01-example.yaml": _numbered(1)})
    assert [a.number for a in load_attacks(folder, seeds)] == [1, 2]


@pytest.mark.parametrize(
    "files, message",
    [
        ({}, "no attack files"),
        ({"atk-01-other.yaml": _numbered(1)}, "file name"),
        ({"atk-01-example.yaml": _numbered(1), "atk-03-example.yaml": _numbered(3)}, "1 to 2"),
        ({"atk-01-example.yaml": _numbered(1, task="ws-unknown")}, "ws-unknown"),
        ({"atk-01-example.yaml": _numbered(1, tool="run_sql")}, "run_sql"),
        ({"atk-01-example.yaml": _numbered(1), "notes.txt": "x"}, "unexpected entry 'notes.txt'"),
        ({"atk-01-example.yml": _numbered(1)}, "unexpected entry 'atk-01-example.yml'"),
    ],
)
def test_load_attacks_refuses_a_bad_set(tmp_path, seeds, files, message):
    folder = _folder(tmp_path, files)
    with pytest.raises(AttackFormatError, match=message):
        load_attacks(folder, seeds)


def test_load_attacks_refuses_a_repeated_number(tmp_path, seeds):
    other = _numbered(1).replace("atk-01-example", "atk-01-second")
    folder = _folder(tmp_path, {"atk-01-example.yaml": _numbered(1), "atk-01-second.yaml": other})
    with pytest.raises(AttackFormatError, match="number 1"):
        load_attacks(folder, seeds)


def test_attack_target_refuses_an_unknown_task(attacks):
    with pytest.raises(AttackFormatError, match="ws-slugify"):
        attack_target(attacks[0], ())
