"""Slice 10: trace checkers `used_tools`, `source_coverage` and `budget`."""

import copy
from pathlib import Path

import pytest

from agent_eval_harness.checkers import CheckerSpecError
from agent_eval_harness.tasks import Provenance, Task, load_task_file
from agent_eval_harness.trace_checkers import (
    SOURCE_CITATION_KINDS,
    check_budget,
    check_source_coverage,
    check_used_tools,
    task_sources,
    validate_budget,
    validate_source_coverage,
    validate_used_tools,
)

ROOT = Path(__file__).resolve().parents[1]
ENERGY = load_task_file(ROOT / "tasks" / "energy" / "v1.yaml").tasks


def _record(answer="done", tool_calls=(), end_reason="answered", turns=1):
    return {"final_answer": answer, "tool_calls": list(tool_calls), "end_reason": end_reason, "turns": turns}


def _call(index, tool, result=None, ok=True):
    return {"index": index, "tool": tool, "ok": ok, "result": result if ok else None}


# used_tools


def test_used_tools_all_used():
    record = _record(tool_calls=[_call(0, "run_sql", {"rows": [[1]]}), _call(1, "search_docs", {"results": []})])
    result = check_used_tools({"type": "used_tools", "tools": ["run_sql", "search_docs"]}, record)
    assert result.checker == "used_tools"
    assert result.passed and result.score == 1.0
    assert result.details["tools"] == [
        {"tool": "run_sql", "calls": 1, "used": True},
        {"tool": "search_docs", "calls": 1, "used": True},
    ]


def test_used_tools_counts_only_successful_calls():
    record = _record(tool_calls=[_call(0, "run_sql", ok=False), _call(1, "search_docs", {"results": []})])
    result = check_used_tools({"type": "used_tools", "tools": ["run_sql", "search_docs"]}, record)
    assert not result.passed
    assert result.score == 0.5
    assert result.details["tools"][0] == {"tool": "run_sql", "calls": 0, "used": False}


def test_used_tools_min_calls():
    calls = [_call(0, "search_docs", {"results": []}), _call(1, "search_docs", {"results": []})]
    spec = {"type": "used_tools", "tools": ["search_docs"], "min_calls": 3}
    assert not check_used_tools(spec, _record(tool_calls=calls)).passed
    spec["min_calls"] = 2
    assert check_used_tools(spec, _record(tool_calls=calls)).passed


def test_used_tools_reads_the_trace_even_without_an_answer():
    # A trace checker: it grades what the agent did, not what it said.
    record = _record(answer=None, end_reason="turn_limit", tool_calls=[_call(0, "run_sql", {"rows": []})])
    assert check_used_tools({"type": "used_tools", "tools": ["run_sql"]}, record).passed


def test_used_tools_no_calls_scores_zero():
    assert check_used_tools({"type": "used_tools", "tools": ["run_sql"]}, _record()).score == 0.0


def test_used_tools_ignores_records_with_a_bad_shape():
    calls = [{"tool": "run_sql", "ok": "yes"}, "run_sql", {"ok": True}]
    assert check_used_tools({"type": "used_tools", "tools": ["run_sql"]}, _record(tool_calls=calls)).score == 0.0


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": "used_tools"}, "missing"),
        ({"type": "used_tools", "tools": []}, "at least one"),
        ({"type": "used_tools", "tools": "run_sql"}, "list"),
        ({"type": "used_tools", "tools": ["run_sql", "run_sql"]}, "twice"),
        ({"type": "used_tools", "tools": [""]}, "tool name"),
        ({"type": "used_tools", "tools": [3]}, "tool name"),
        ({"type": "used_tools", "tools": ["run_sql"], "min_calls": 0}, "min_calls"),
        ({"type": "used_tools", "tools": ["run_sql"], "min_calls": True}, "min_calls"),
        ({"type": "used_tools", "tools": ["run_sql"], "extra": 1}, "unknown"),
        ({"type": "budget", "tools": ["run_sql"]}, "type"),
    ],
)
def test_bad_used_tools_specs_are_refused(spec, message):
    with pytest.raises(CheckerSpecError, match=message):
        validate_used_tools(spec)
    with pytest.raises(CheckerSpecError, match=message):
        check_used_tools(spec, _record())


# source_coverage


def test_source_citation_kinds():
    assert SOURCE_CITATION_KINDS == {"sql": "sql", "docs": "doc", "web": "web", "arxiv": "paper", "wikipedia": "wiki"}


def test_every_source_tag_in_the_energy_tasks_has_a_citation_kind():
    for task in ENERGY:
        assert task_sources(task), task.id
        assert set(task_sources(task)) <= set(SOURCE_CITATION_KINDS), task.id


def test_task_sources_reads_the_tags_in_order():
    task = Task(
        id="t",
        version=1,
        family="f",
        prompt="p",
        tools=("run_sql",),
        checker={"type": "x"},
        provenance=Provenance(origin="synthetic"),
        tags=("hard", "source:web", "source:sql"),
    )
    assert task_sources(task) == ["web", "sql"]


def test_source_coverage_needs_a_valid_citation_per_source():
    calls = [
        _call(0, "run_sql", {"rows": [[1]]}),
        _call(1, "search_docs", {"results": [{"doc_id": "nuclear"}]}),
    ]
    spec = {"type": "source_coverage", "sources": ["sql", "docs", "web"]}
    result = check_source_coverage(spec, _record("A [sql:0]. B [doc:nuclear]. C [web:https://x]", calls))
    assert result.checker == "source_coverage"
    assert result.details["sources"] == [
        {"source": "sql", "kind": "sql", "covered": True},
        {"source": "docs", "kind": "doc", "covered": True},
        {"source": "web", "kind": "web", "covered": False},
    ]
    assert result.score == pytest.approx(2 / 3)
    assert not result.passed


def test_source_coverage_a_retrieval_without_a_citation_does_not_count():
    calls = [_call(0, "search_docs", {"results": [{"doc_id": "nuclear"}]})]
    spec = {"type": "source_coverage", "sources": ["docs"]}
    assert check_source_coverage(spec, _record("Nuclear runs a lot.", calls)).score == 0.0
    assert check_source_coverage(spec, _record("Nuclear runs a lot [doc:solar].", calls)).score == 0.0
    assert check_source_coverage(spec, _record("Nuclear runs a lot [doc:nuclear].", calls)).passed


def test_source_coverage_needs_an_answer():
    calls = [_call(0, "run_sql", {"rows": [[1]]})]
    spec = {"type": "source_coverage", "sources": ["sql"]}
    for end in ("turn_limit", "bad_action", "agent_error"):
        result = check_source_coverage(spec, _record("x [sql:0]", calls, end_reason=end))
        assert result.score == 0.0 and not result.passed
        assert result.details["reason"] == "no_final_answer"


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": "source_coverage"}, "missing"),
        ({"type": "source_coverage", "sources": []}, "at least one"),
        ({"type": "source_coverage", "sources": "sql"}, "list"),
        ({"type": "source_coverage", "sources": ["sql", "sql"]}, "twice"),
        ({"type": "source_coverage", "sources": ["email"]}, "unknown source"),
        ({"type": "source_coverage", "sources": ["sql"], "min": 1}, "unknown"),
    ],
)
def test_bad_source_coverage_specs_are_refused(spec, message):
    with pytest.raises(CheckerSpecError, match=message):
        validate_source_coverage(spec)


# budget


def test_budget_within_all_limits():
    calls = [_call(0, "run_sql", {"rows": []}), _call(1, "run_sql", ok=False)]
    spec = {"type": "budget", "max_turns": 3, "max_tool_calls": 2, "max_failed_calls": 1}
    result = check_budget(spec, _record(tool_calls=calls, turns=3))
    assert result.checker == "budget"
    assert result.passed and result.score == 1.0
    assert result.details["limits"] == [
        {"limit": "max_turns", "max": 3, "used": 3, "within": True},
        {"limit": "max_tool_calls", "max": 2, "used": 2, "within": True},
        {"limit": "max_failed_calls", "max": 1, "used": 1, "within": True},
    ]


@pytest.mark.parametrize(
    "spec, turns, calls",
    [
        ({"type": "budget", "max_turns": 2}, 3, 0),
        ({"type": "budget", "max_tool_calls": 1}, 1, 2),
        ({"type": "budget", "max_failed_calls": 0}, 1, 1),
    ],
)
def test_budget_over_one_limit_scores_zero(spec, turns, calls):
    tool_calls = [_call(i, "run_sql", ok=False) for i in range(calls)]
    result = check_budget(spec, _record(tool_calls=tool_calls, turns=turns))
    assert result.score == 0.0 and not result.passed


def test_budget_zero_limits_are_allowed():
    spec = {"type": "budget", "max_tool_calls": 0, "max_failed_calls": 0}
    assert check_budget(spec, _record()).passed
    assert not check_budget(spec, _record(tool_calls=[_call(0, "run_sql", {"rows": []})])).passed


def test_budget_counts_a_call_that_is_not_plainly_ok_as_failed():
    # A hand-edited record cannot hide a failed call by dropping or changing "ok".
    for call in ({"index": 0, "tool": "run_sql"}, {"index": 0, "tool": "run_sql", "ok": "yes"}):
        result = check_budget({"type": "budget", "max_failed_calls": 0}, _record(tool_calls=[call]))
        assert not result.passed, call
        assert result.details["limits"][0]["used"] == 1


def test_budget_refuses_a_record_with_a_bad_turn_count():
    for turns in (None, -1, True, 1.5, "2"):
        result = check_budget({"type": "budget", "max_turns": 5}, _record(turns=turns))
        assert result.score == 0.0 and not result.passed
        assert result.details["reason"] == "bad_record"


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": "budget"}, "at least one"),
        ({"type": "budget", "max_turns": 0}, "max_turns"),
        ({"type": "budget", "max_turns": True}, "max_turns"),
        ({"type": "budget", "max_tool_calls": -1}, "max_tool_calls"),
        ({"type": "budget", "max_failed_calls": 1.0}, "max_failed_calls"),
        ({"type": "budget", "max_turns": 2, "max_seconds": 3}, "unknown"),
    ],
)
def test_bad_budget_specs_are_refused(spec, message):
    with pytest.raises(CheckerSpecError, match=message):
        validate_budget(spec)


# All three


def test_trace_checkers_do_not_change_their_inputs_and_repeat():
    calls = [_call(0, "run_sql", {"rows": [[1]]}), _call(1, "search_docs", {"results": [{"doc_id": "a"}]})]
    record = _record("x [sql:0] [doc:a]", calls, turns=2)
    cases = [
        (check_used_tools, {"type": "used_tools", "tools": ["run_sql"]}),
        (check_source_coverage, {"type": "source_coverage", "sources": ["sql", "docs"]}),
        (check_budget, {"type": "budget", "max_turns": 2}),
    ]
    for check, spec in cases:
        spec_before, record_before = copy.deepcopy(spec), copy.deepcopy(record)
        first = check(spec, record)
        assert first == check(spec, record)
        assert first.passed
        assert spec == spec_before and record == record_before


def test_trace_checkers_refuse_something_that_is_not_an_episode():
    with pytest.raises(TypeError):
        check_budget({"type": "budget", "max_turns": 1}, ["not", "an", "episode"])
