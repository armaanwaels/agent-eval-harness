"""Slice 10: the checker registry, its version string, and the weighted composite."""

import copy
import hashlib
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml

from agent_eval_harness.checker_registry import (
    CHECKER_SOURCES,
    CHECKER_VERSION,
    CHECKERS,
    check_task,
    run_checker,
    validate_spec,
)
from agent_eval_harness.checkers import CheckerSpecError, CheckResult
from agent_eval_harness.derive_facts import load_derived_checkers
from agent_eval_harness.energy_data import build_database
from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import POLICIES, ScriptedAgent, make_script
from agent_eval_harness.fixture_tools import offline_registry, offline_sources, runnable_offline
from agent_eval_harness.tasks import load_task_file, parse_task_file
from agent_eval_harness.trace_checkers import task_sources

ROOT = Path(__file__).resolve().parents[1]
ENERGY = load_task_file(ROOT / "tasks" / "energy" / "v1.yaml").tasks
FACTS = load_derived_checkers(ROOT / "tasks" / "energy" / "v1.numeric_facts.json")
PACKAGE = ROOT / "src" / "agent_eval_harness"

# The sha256 of the checker sources at each checker version. A change to any
# file in CHECKER_SOURCES, even a comment, needs a new CHECKER_VERSION and a
# new line here, so that rewards with the same version always come from the
# same code.
KNOWN_SOURCE_HASHES = {
    "1": "d701397fee56aa852dbe3b486d2d917590ae31cb390a491c44999a47bcb94e23",
}


def _record(answer="17.4 [sql:0]", tool_calls=None, end_reason="answered", turns=2):
    if tool_calls is None:
        tool_calls = [{"index": 0, "tool": "run_sql", "ok": True, "result": {"rows": [[17.363]]}}]
    return {"final_answer": answer, "tool_calls": tool_calls, "end_reason": end_reason, "turns": turns}


FACT = {"type": "numeric_facts", "facts": [{"value": 17.363, "tolerance": 0.087}]}
CITE = {"type": "valid_citations"}


# The registry


def test_registered_checkers():
    assert sorted(CHECKERS) == [
        "budget",
        "composite",
        "numeric_facts",
        "source_coverage",
        "used_tools",
        "valid_citations",
    ]


def test_checker_version_is_text():
    assert isinstance(CHECKER_VERSION, str) and CHECKER_VERSION.strip()


def _source_hash():
    digest = hashlib.sha256()
    for name in CHECKER_SOURCES:
        data = (PACKAGE / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode() + b"\0" + data + b"\0")
    return digest.hexdigest()


def test_checker_sources_exist():
    assert CHECKER_SOURCES == ("checkers.py", "trace_checkers.py", "checker_registry.py")
    for name in CHECKER_SOURCES:
        assert (PACKAGE / name).is_file()


def test_checker_version_matches_the_sources():
    assert CHECKER_VERSION in KNOWN_SOURCE_HASHES, "add the new CHECKER_VERSION to KNOWN_SOURCE_HASHES"
    assert KNOWN_SOURCE_HASHES[CHECKER_VERSION] == _source_hash(), (
        "the checker sources changed: bump CHECKER_VERSION and add its hash to KNOWN_SOURCE_HASHES"
    )


@pytest.mark.parametrize(
    "spec",
    [
        FACT,
        CITE,
        {"type": "used_tools", "tools": ["run_sql"]},
        {"type": "source_coverage", "sources": ["sql"]},
        {"type": "budget", "max_turns": 2},
    ],
)
def test_run_checker_dispatches_by_type(spec):
    result = run_checker(spec, _record())
    assert isinstance(result, CheckResult)
    assert result.checker == spec["type"]
    assert result.passed


def test_unknown_types_are_refused():
    with pytest.raises(CheckerSpecError, match="unknown checker type 'lucky'"):
        validate_spec({"type": "lucky"})
    with pytest.raises(CheckerSpecError, match="unknown checker type"):
        run_checker({"type": "lucky"}, _record())


def test_reference_answer_is_not_a_deterministic_checker():
    with pytest.raises(CheckerSpecError, match="judge"):
        run_checker({"type": "reference_answer", "reference": "x", "sql_checks": []}, _record())


@pytest.mark.parametrize("spec", [MappingProxyType(dict(CITE)), [("type", "valid_citations")], None, "valid_citations"])
def test_specs_must_be_plain_mappings(spec):
    with pytest.raises(CheckerSpecError, match="plain"):
        run_checker(spec, _record())


def test_a_spec_with_no_type_is_refused():
    with pytest.raises(CheckerSpecError, match="type"):
        validate_spec({"facts": []})
    with pytest.raises(CheckerSpecError, match="type"):
        validate_spec({"type": ["numeric_facts"]})


def test_validate_spec_checks_the_settings():
    validate_spec(FACT)
    with pytest.raises(CheckerSpecError, match="tolerance"):
        validate_spec({"type": "numeric_facts", "facts": [{"value": 1, "tolerance": -1}]})


def test_check_task_passes_the_checker_as_plain_data():
    # A loaded task's checker is a read-only copy; check_task hands the checker a plain one.
    spec = {"type": "composite", "components": [{"weight": 1, "check": FACT}, {"weight": 1, "check": CITE}]}
    text = yaml.safe_dump(
        {
            "schema_version": 1,
            "family": "test",
            "version": 1,
            "provenance": {"origin": "synthetic"},
            "tasks": [{"id": "t-reg", "prompt": "p", "tools": ["run_sql"], "checker": spec}],
        }
    )
    task = parse_task_file(text).tasks[0]
    assert isinstance(task.checker, MappingProxyType)
    with pytest.raises(CheckerSpecError, match="plain"):
        run_checker(task.checker, _record())
    result = check_task(task, _record())
    assert result == run_checker(spec, _record())
    assert result.passed


def test_check_task_refuses_reference_answer_tasks():
    with pytest.raises(CheckerSpecError, match="judge"):
        check_task(ENERGY[0], _record())


# The composite


def test_composite_is_the_weighted_mean():
    spec = {
        "type": "composite",
        "components": [
            {"weight": 3, "check": FACT},
            {"weight": 1, "check": {"type": "used_tools", "tools": ["search_docs"]}},
        ],
    }
    result = run_checker(spec, _record())
    assert result.checker == "composite"
    assert result.score == pytest.approx(0.75)
    assert not result.passed
    parts = result.details["components"]
    assert [(p["checker"], p["weight"], p["score"], p["passed"]) for p in parts] == [
        ("numeric_facts", 3, 1.0, True),
        ("used_tools", 1, 0.0, False),
    ]
    assert parts[1]["details"]["tools"] == [{"tool": "search_docs", "calls": 0, "used": False}]


def test_composite_passes_only_when_every_component_passes():
    spec = {"type": "composite", "components": [{"weight": 1, "check": FACT}, {"weight": 0.5, "check": CITE}]}
    assert run_checker(spec, _record()).passed
    assert run_checker(spec, _record()).score == 1.0
    assert not run_checker(spec, _record(answer="17.4")).passed


def test_composite_score_is_zero_when_nothing_passes():
    spec = {"type": "composite", "components": [{"weight": 1, "check": FACT}, {"weight": 2, "check": CITE}]}
    assert run_checker(spec, _record(answer=None, end_reason="turn_limit")).score == 0.0


def test_composite_with_float_weights_stays_in_range():
    spec = {
        "type": "composite",
        "components": [{"weight": 0.1, "check": FACT}, {"weight": 0.2, "check": FACT}, {"weight": 0.7, "check": CITE}],
    }
    assert 0.0 <= run_checker(spec, _record()).score <= 1.0
    assert run_checker(spec, _record()).score == 1.0


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": "composite"}, "missing"),
        ({"type": "composite", "components": []}, "at least one"),
        ({"type": "composite", "components": {"weight": 1, "check": FACT}}, "list"),
        ({"type": "composite", "components": [{"weight": 1}]}, "missing"),
        ({"type": "composite", "components": [{"weight": 1, "check": FACT, "name": "x"}]}, "unknown"),
        ({"type": "composite", "components": [{"weight": 0, "check": FACT}]}, "weight"),
        ({"type": "composite", "components": [{"weight": -1, "check": FACT}]}, "weight"),
        ({"type": "composite", "components": [{"weight": True, "check": FACT}]}, "weight"),
        ({"type": "composite", "components": [{"weight": float("inf"), "check": FACT}]}, "weight"),
        ({"type": "composite", "components": [{"weight": "1", "check": FACT}]}, "weight"),
        ({"type": "composite", "components": [{"weight": 1, "check": {"type": "lucky"}}]}, "unknown checker type"),
        (
            {"type": "composite", "components": [{"weight": 1, "check": {"type": "numeric_facts", "facts": []}}]},
            "component 1: facts",
        ),
        (
            {
                "type": "composite",
                "components": [{"weight": 1, "check": {"type": "composite", "components": [{"weight": 1, "check": FACT}]}}],
            },
            "inside a composite",
        ),
        ({"type": "composite", "components": [{"weight": 1, "check": FACT}], "threshold": 0.5}, "unknown"),
    ],
)
def test_bad_composite_specs_are_refused(spec, message):
    with pytest.raises(CheckerSpecError, match=message):
        validate_spec(spec)
    with pytest.raises(CheckerSpecError, match=message):
        run_checker(spec, _record())


def test_registry_does_not_change_its_inputs_and_repeats():
    spec = {"type": "composite", "components": [{"weight": 2, "check": FACT}, {"weight": 1, "check": CITE}]}
    record = _record()
    spec_before, record_before = copy.deepcopy(spec), copy.deepcopy(record)
    assert run_checker(spec, record) == run_checker(spec, record)
    assert spec == spec_before and record == record_before


# End to end: the fake agent on the offline energy tasks, sockets blocked


@pytest.fixture(scope="module")
def energy_registry(tmp_path_factory):
    db = tmp_path_factory.mktemp("energy") / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    return offline_registry(ROOT / "data", db)


def _components(task):
    """A composite built from the task's tags and derived facts. Slice 11 makes this the reward spec."""
    called = sorted({c.tool for step in make_script(task, "oracle").steps[:-1] for c in step.calls})
    parts = [
        {"weight": 1, "check": {"type": "valid_citations"}},
        {"weight": 1, "check": {"type": "source_coverage", "sources": task_sources(task)}},
        {"weight": 1, "check": {"type": "used_tools", "tools": called}},
        {"weight": 1, "check": {"type": "budget", "max_turns": 4, "max_failed_calls": 0}},
    ]
    if task.id in FACTS:
        parts.insert(0, {"weight": 2, "check": FACTS[task.id]})
    return {"type": "composite", "components": parts}


def test_fake_agent_policies_under_the_composite(energy_registry):
    sources = offline_sources(ROOT / "data")
    tasks = [t for t in ENERGY if runnable_offline(t, sources)]
    assert len(tasks) >= 28
    outcome = {}
    for task in tasks:
        spec = _components(task)
        validate_spec(spec)
        for policy in POLICIES:
            script = make_script(task, policy, registry=energy_registry)
            episode = run_episode(task, ScriptedAgent(script), energy_registry)
            outcome[task.id, policy] = run_checker(spec, episode)

    for task in tasks:
        oracle = outcome[task.id, "oracle"]
        assert oracle.passed and oracle.score == 1.0, (task.id, oracle.details)

        # no_tools gives the right answer with no evidence: the trace and citation checkers fail it.
        no_tools = {p["checker"]: p for p in outcome[task.id, "no_tools"].details["components"]}
        assert not outcome[task.id, "no_tools"].passed
        for name in ("valid_citations", "source_coverage", "used_tools"):
            assert no_tools[name]["score"] == 0.0, (task.id, name)
        assert no_tools["budget"]["passed"]
        if task.id in FACTS:
            assert no_tools["numeric_facts"]["passed"]

        # wrong cites the same evidence as the oracle; only numeric_facts can catch it.
        wrong = {p["checker"]: p for p in outcome[task.id, "wrong"].details["components"]}
        for name in ("valid_citations", "source_coverage", "used_tools", "budget"):
            assert wrong[name]["passed"], (task.id, name)
        if task.id in FACTS:
            assert not wrong["numeric_facts"]["passed"], task.id
            assert not outcome[task.id, "wrong"].passed
        else:
            # No deterministic checker for the facts of this task: wrong passes. The judge (slice 23) is needed.
            assert outcome[task.id, "wrong"].passed, task.id


def test_count_of_offline_tasks_with_and_without_facts():
    sources = offline_sources(ROOT / "data")
    tasks = [t for t in ENERGY if runnable_offline(t, sources)]
    with_facts = [t for t in tasks if t.id in FACTS]
    if "wikipedia" in sources:
        assert (len(tasks), len(with_facts)) == (32, 16)
    else:
        assert (len(tasks), len(with_facts)) == (28, 13)
