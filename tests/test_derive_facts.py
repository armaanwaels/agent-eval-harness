"""Tests for the numeric facts derived from the SQL checks of the energy tasks (slice 9)."""

import hashlib
import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from agent_eval_harness.checkers import check_numeric_facts, extract_numbers
from agent_eval_harness.derive_facts import (
    DERIVED_FORMAT,
    DERIVED_VERSION,
    REL_TOL,
    DerivationError,
    DerivedFileError,
    derive_file_data,
    derive_numeric_facts,
    load_derived_checkers,
    main,
    render,
)
from agent_eval_harness.energy_data import build_database
from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import POLICIES, ScriptedAgent, make_script, wrong_numbers
from agent_eval_harness.fixture_tools import offline_registry, offline_sources, runnable_offline
from agent_eval_harness.tasks import Provenance, Task, load_task_file

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "energy" / "v1.yaml"
FACTS_FILE = ROOT / "tasks" / "energy" / "v1.numeric_facts.json"
ENERGY = load_task_file(TASK_FILE).tasks
WITH_SQL = [t for t in ENERGY if t.checker["sql_checks"]]


def _answer(text):
    return {"final_answer": text, "tool_calls": [], "end_reason": "answered"}


def _task(reference, checks):
    return Task(
        id="t-derive",
        version=1,
        family="test",
        prompt="?",
        tools=("run_sql",),
        checker={"type": "reference_answer", "reference": reference, "sql_checks": checks},
        provenance=Provenance(origin="synthetic"),
    )


def _half_unit(text):
    plain = text.replace(",", "")
    places = len(plain.split(".", 1)[1]) if "." in plain else 0
    return Decimal(5) / Decimal(10) ** (places + 1)


def test_sixteen_tasks_and_forty_three_facts():
    data = derive_file_data(TASK_FILE, ROOT)
    assert list(data["checkers"]) == [t.id for t in WITH_SQL]
    assert len(data["checkers"]) == 16
    assert sum(len(spec["facts"]) for spec in data["checkers"].values()) == 43


def test_each_fact_is_an_sql_check():
    for task in WITH_SQL:
        spec = derive_numeric_facts(task)
        checks = task.checker["sql_checks"]
        assert [f["value"] for f in spec["facts"]] == [c["expect"] for c in checks], task.id
        assert [f["label"] for f in spec["facts"]] == [c["sql"] for c in checks], task.id


def test_tasks_without_sql_checks_get_no_facts():
    for task in ENERGY:
        if not task.checker["sql_checks"]:
            assert derive_numeric_facts(task) is None, task.id


def test_tolerance_rule():
    for task in WITH_SQL:
        for fact in derive_numeric_facts(task)["facts"]:
            value = Decimal(str(fact["value"]))
            stated = fact["stated_as"]
            assert stated in task.checker["reference"], (task.id, stated)
            expected = max(_half_unit(stated), REL_TOL * abs(value))
            assert Decimal(str(fact["tolerance"])) == expected, (task.id, fact)
            assert abs(Decimal(stated.replace(",", "")) - value) <= expected, (task.id, fact)


# The wrong policy turns every number n into 2n + 1, years included. Twice that lands on a fact by chance,
# and the checker is right to count it, because the number is in the answer:
# - t18: "roughly 17 times" becomes "35", which is Sweden's 34.91 gCO2/kWh within its tolerance.
# - t27: the years 2025 and 2020 become "4051" and "4041", both within the tolerance of U.S. generation
#   in 2020 (4,043.18 TWh, tolerance about 20.2). The first one in the answer is matched.
WRONG_SCORE = {"t18-carbon-intensity": 0.25, "t27-us-generation-mix": 0.5}


def test_the_reference_passes_and_the_wrong_answer_fails():
    for task in WITH_SQL:
        spec = derive_numeric_facts(task)
        reference = task.checker["reference"]
        assert check_numeric_facts(spec, _answer(reference)).passed, task.id
        wrong = check_numeric_facts(spec, _answer(wrong_numbers(reference)))
        assert wrong.passed is False, task.id
        assert wrong.score == WRONG_SCORE.get(task.id, 0.0), task.id


@pytest.mark.parametrize(
    "task_id, matched",
    [("t18-carbon-intensity", [None, "35", None, None]), ("t27-us-generation-mix", ["4051", None])],
)
def test_the_wrong_answer_coincidences(task_id, matched):
    task = next(t for t in WITH_SQL if t.id == task_id)
    wrong = check_numeric_facts(derive_numeric_facts(task), _answer(wrong_numbers(task.checker["reference"])))
    assert [f["matched"] for f in wrong.details["facts"]] == matched


def test_references_stay_under_the_number_limit():
    for task in WITH_SQL:
        spec = derive_numeric_facts(task)
        assert len(extract_numbers(task.checker["reference"])) <= spec["max_numbers"], task.id


def test_closest_stated_number_is_chosen():
    task = _task("Fossil about 68.9%, renewables about 69%.", [{"sql": "a", "expect": 68.853}, {"sql": "b", "expect": 69.358}])
    assert [f["stated_as"] for f in derive_numeric_facts(task)["facts"]] == ["68.9", "69"]


def test_a_number_the_reference_does_not_state_is_an_error():
    task = _task("Nuclear was about 20%.", [{"sql": "SELECT 1", "expect": 17.363}])
    with pytest.raises(DerivationError, match="t-derive"):
        derive_numeric_facts(task)


@pytest.mark.parametrize(
    "reference, expect, stated",
    [("About 17%.", 17.6, None), ("About 18%.", 17.6, "18"), ("About 17.6%.", 17.55, "17.6"), ("About 17.6%.", 17.66, None)],
)
def test_only_a_rounding_of_the_value_is_used(reference, expect, stated):
    task = _task(reference, [{"sql": "SELECT 1", "expect": expect}])
    if stated is None:
        with pytest.raises(DerivationError, match="rounds to"):
            derive_numeric_facts(task)
    else:
        assert derive_numeric_facts(task)["facts"][0]["stated_as"] == stated


def test_a_reference_that_fails_its_own_facts_is_an_error():
    # Both checks would use the one "69" in the reference, so the reference cannot pass both.
    task = _task("About 69%.", [{"sql": "a", "expect": 69.2}, {"sql": "b", "expect": 68.8}])
    with pytest.raises(DerivationError, match="does not pass"):
        derive_numeric_facts(task)


# The committed file


def test_committed_file_matches_the_derivation():
    assert FACTS_FILE.read_text(encoding="utf-8") == render(derive_file_data(TASK_FILE, ROOT))


def test_committed_file_names_its_source_and_hash():
    data = json.loads(FACTS_FILE.read_text(encoding="utf-8"))
    assert data["format"] == DERIVED_FORMAT
    assert data["format_version"] == DERIVED_VERSION
    assert data["source"]["task_file"] == "tasks/energy/v1.yaml"
    assert data["source"]["sha256"] == hashlib.sha256(TASK_FILE.read_bytes()).hexdigest()


def test_load_derived_checkers():
    checkers = load_derived_checkers(FACTS_FILE)
    assert list(checkers) == [t.id for t in WITH_SQL]
    assert all(spec["type"] == "numeric_facts" for spec in checkers.values())


def _write(tmp_path, change):
    data = json.loads(FACTS_FILE.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(format="other"), "format"),
        (lambda d: d.update(format_version=2), "format_version"),
        (lambda d: d.update(format_version=True), "format_version"),
        (lambda d: d.update(extra=1), "unknown"),
        (lambda d: d.pop("rule"), "missing"),
        (lambda d: d.update(checkers=[]), "checkers"),
        (lambda d: d["checkers"]["t01-us-nuclear-share"].update(type="valid_citations"), "t01-us-nuclear-share"),
        (lambda d: d["checkers"]["t01-us-nuclear-share"]["facts"][0].update(tolerance=-1), "tolerance"),
    ],
)
def test_load_refuses_bad_files(tmp_path, change, message):
    with pytest.raises(DerivedFileError, match=message):
        load_derived_checkers(_write(tmp_path, change))


def test_load_refuses_text_that_is_not_json(tmp_path):
    path = tmp_path / "facts.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DerivedFileError, match="JSON"):
        load_derived_checkers(path)


def test_script_check_mode(tmp_path, capsys):
    assert main(["--check"], root=ROOT) == 0
    copy = tmp_path / "repo"
    (copy / "tasks" / "energy").mkdir(parents=True)
    shutil.copy(TASK_FILE, copy / "tasks" / "energy" / "v1.yaml")
    assert main(["--check"], root=copy) == 1
    assert main([], root=copy) == 0
    assert main(["--check"], root=copy) == 0
    assert (copy / "tasks" / "energy" / "v1.numeric_facts.json").read_text(encoding="utf-8") == FACTS_FILE.read_text(
        encoding="utf-8"
    )
    capsys.readouterr()


# End to end: the fake agent's episodes against the derived facts, network blocked


@pytest.fixture(scope="module")
def energy_registry(tmp_path_factory):
    db = tmp_path_factory.mktemp("energy") / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    return offline_registry(ROOT / "data", db)


def test_fake_agent_policies_against_the_derived_facts(energy_registry):
    checkers = load_derived_checkers(FACTS_FILE)
    sources = offline_sources(ROOT / "data")
    tasks = [t for t in WITH_SQL if runnable_offline(t, sources)]
    assert len(tasks) == (16 if "wikipedia" in sources else 13)
    for task in tasks:
        scores = {}
        for policy in POLICIES:
            episode = run_episode(task, ScriptedAgent(make_script(task, policy)), energy_registry)
            scores[policy] = check_numeric_facts(checkers[task.id], episode).score
        # no_tools has the right numbers; slice 10's trace checkers are what mark it down.
        assert scores == {"oracle": 1.0, "wrong": WRONG_SCORE.get(task.id, 0.0), "no_tools": 1.0}, task.id
