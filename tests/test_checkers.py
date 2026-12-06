"""Tests for the deterministic checkers `numeric_facts` and `valid_citations` (slice 9)."""

from decimal import Decimal
from pathlib import Path

import pytest

from agent_eval_harness.checkers import (
    CITATION_KINDS,
    DEFAULT_MAX_NUMBERS,
    CheckerSpecError,
    CheckResult,
    check_numeric_facts,
    check_valid_citations,
    extract_numbers,
    find_citations,
    retrieved_sources,
    strip_citations,
    validate_numeric_facts,
    validate_valid_citations,
)
from agent_eval_harness.energy_data import build_database
from agent_eval_harness.episode import Answer, CallTools, ToolRequest, read_transcripts, run_episode, write_transcripts
from agent_eval_harness.fake_agent import AgentScript, ScriptedAgent
from agent_eval_harness.fixture_tools import offline_registry
from agent_eval_harness.tasks import Provenance, Task

ROOT = Path(__file__).resolve().parents[1]


def _record(answer, tool_calls=(), end_reason="answered"):
    """A transcript record with only the keys the checkers read."""
    return {"final_answer": answer, "tool_calls": list(tool_calls), "end_reason": end_reason}


def _call(index, tool, result, ok=True):
    return {"index": index, "tool": tool, "ok": ok, "result": result if ok else None}


def _facts(*pairs, **extra):
    spec = {"type": "numeric_facts", "facts": [{"value": v, "tolerance": t} for v, t in pairs]}
    spec.update(extra)
    return spec


# Numbers in text


@pytest.mark.parametrize(
    "text, expected",
    [
        ("17.4% of U.S. electricity in 2025 (784.78 TWh)", ["17.4", "2025", "784.78"]),
        ("about 2,778.64 TWh against 2,713.14", ["2778.64", "2713.14"]),
        ("3,650 MW from 916 turbines", ["3650", "916"]),
        ("608 gCO2/kWh", ["608"]),
        ("task t01 and CO2 and H2O", []),
        ("between 17.4-17.5 percent", ["17.4", "17.5"]),
        ("-3.5 degrees and (-2)", ["-3.5", "-2"]),
        ("in 2025. Then 0.1%.", ["2025", "0.1"]),
        ("version 1.2.3", ["1.2"]),
        ("", []),
        ("no digits here", []),
    ],
)
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == [(Decimal(v)) for v in expected]


def test_extract_numbers_keeps_the_text_of_each_number():
    assert extract_numbers("2,778.64 and 17", with_text=True) == [
        (Decimal("2778.64"), "2,778.64"),
        (Decimal("17"), "17"),
    ]


# Citations


def test_find_citations():
    text = (
        "Nuclear ran at 91% [doc:nuclear-nuclear-power-plants]. Peak was 91.1 GW "
        "[web:https://www.eia.gov/todayinenergy/detail.php?id=1]. See [paper:2401.01234v1], "
        "[wiki: Ratcliffe-on-Soar power station ] and [sql:0]."
    )
    assert find_citations(text) == [
        ("doc", "nuclear-nuclear-power-plants"),
        ("web", "https://www.eia.gov/todayinenergy/detail.php?id=1"),
        ("paper", "2401.01234v1"),
        ("wiki", "Ratcliffe-on-Soar power station"),
        ("sql", "0"),
    ]


@pytest.mark.parametrize("text", ["[note: see above]", "[doc:]", "[DOC:x]", "doc:x", "[doc:a\nb]", "[1]"])
def test_text_that_is_not_a_citation(text):
    assert find_citations(text) == []


def test_citation_kinds():
    assert CITATION_KINDS == ("doc", "web", "paper", "wiki", "sql")


def test_strip_citations_removes_them_and_their_numbers():
    text = "Share 17.4% [sql:3] in 2025 [paper:2401.01234]."
    stripped = strip_citations(text)
    assert find_citations(stripped) == []
    assert extract_numbers(stripped) == [Decimal("17.4"), Decimal("2025")]


# What an episode retrieved


def test_retrieved_sources_from_each_tool():
    calls = [
        _call(0, "run_sql", {"columns": ["x"], "rows": [[1]]}),
        _call(1, "search_docs", {"results": [{"doc_id": "solar"}, {"doc_id": "wind"}]}),
        _call(2, "read_doc", {"doc_id": "coal", "text": "..."}),
        _call(3, "search_web", {"results": [{"url": "https://a.example/1"}]}),
        _call(4, "read_article", {"url": "https://a.example/2", "text": "..."}),
        _call(5, "search_papers", {"results": [{"id": "2401.01234v1"}]}),
        _call(6, "search_wikipedia", {"results": [{"title": "Energiewende"}]}),
        _call(7, "read_wikipedia", {"title": "Iceland", "text": "..."}),
    ]
    assert retrieved_sources(calls) == {
        "doc": {"solar", "wind", "coal"},
        "web": {"https://a.example/1", "https://a.example/2"},
        "paper": {"2401.01234v1"},
        "wiki": {"Energiewende", "Iceland"},
        "sql": {"0"},
    }


def test_failed_calls_and_unknown_tools_retrieve_nothing():
    calls = [
        _call(0, "run_sql", None, ok=False),
        _call(1, "read_doc", None, ok=False),
        _call(2, "echo", {"doc_id": "solar"}),
        _call(3, "search_docs", {"results": "not a list"}),
        _call(4, "search_docs", {"results": [{"no_doc_id": 1}, "text", {"doc_id": 5}]}),
        _call(5, "read_doc", ["not", "a", "mapping"]),
        {"tool": "run_sql", "ok": True, "result": {"rows": []}},
        {"tool": "run_sql", "ok": True, "result": {"rows": []}, "index": True},
        {"tool": "run_sql", "ok": True, "result": {"rows": []}, "index": "3"},
    ]
    assert retrieved_sources(calls) == {kind: set() for kind in CITATION_KINDS}


# numeric_facts


def test_all_facts_found():
    result = check_numeric_facts(_facts((17.363, 0.087), (784.78, 3.92)), _record("17.4% and 785 TWh"))
    assert isinstance(result, CheckResult)
    assert result.checker == "numeric_facts"
    assert result.score == 1.0
    assert result.passed is True
    assert [f["matched"] for f in result.details["facts"]] == ["17.4", "785"]


def test_some_facts_found():
    result = check_numeric_facts(_facts((17.363, 0.087), (784.78, 3.92)), _record("17.4% and 700 TWh"))
    assert result.score == 0.5
    assert result.passed is False
    assert [f["matched"] for f in result.details["facts"]] == ["17.4", None]


@pytest.mark.parametrize("text, found", [("10.5", True), ("9.5", True), ("10.51", False), ("9.49", False)])
def test_tolerance_bounds_are_inclusive(text, found):
    assert check_numeric_facts(_facts((10, 0.5)), _record(text)).passed is found


def test_zero_tolerance_needs_the_exact_value():
    assert check_numeric_facts(_facts((100.0, 0)), _record("100%")).passed
    assert not check_numeric_facts(_facts((100.0, 0)), _record("99.99%")).passed


def test_one_number_counts_for_one_fact_only():
    spec = _facts((69.358, 0.5), (68.853, 0.344))
    assert check_numeric_facts(spec, _record("about 69%")).score == 0.5
    assert check_numeric_facts(spec, _record("69% and 69%")).score == 1.0


def test_matching_finds_an_assignment_a_greedy_pass_would_miss():
    # Greedy in fact order gives 10.8 to the first fact and leaves the second without a number.
    spec = _facts((10, 1), (10.8, 0.1))
    result = check_numeric_facts(spec, _record("10.8 and 9.5"))
    assert result.score == 1.0
    assert [f["matched"] for f in result.details["facts"]] == ["9.5", "10.8"]


def test_numbers_inside_citations_do_not_count():
    spec = _facts((2401.01234, 0))
    assert check_numeric_facts(spec, _record("see [paper:2401.01234]")).score == 0.0


def test_too_many_numbers_scores_zero():
    many = " ".join(str(n) for n in range(DEFAULT_MAX_NUMBERS + 1))
    result = check_numeric_facts(_facts((7, 0)), _record(many))
    assert result.score == 0.0 and result.passed is False
    assert result.details["reason"] == "too_many_numbers"
    exactly = " ".join(str(n) for n in range(DEFAULT_MAX_NUMBERS))
    assert check_numeric_facts(_facts((7, 0)), _record(exactly)).passed


def test_max_numbers_can_be_set():
    spec = _facts((1, 0), max_numbers=2)
    assert check_numeric_facts(spec, _record("1 2")).passed
    assert check_numeric_facts(spec, _record("1 2 3")).details["reason"] == "too_many_numbers"


@pytest.mark.parametrize("end_reason", ["turn_limit", "bad_action", "agent_error"])
def test_no_final_answer_scores_zero(end_reason):
    for check, spec in ((check_numeric_facts, _facts((1, 0))), (check_valid_citations, {"type": "valid_citations"})):
        result = check(spec, _record(None, end_reason=end_reason))
        assert result.score == 0.0 and result.passed is False
        assert result.details["reason"] == "no_final_answer"


def test_an_answer_without_end_reason_answered_does_not_count():
    # The runner never writes this, but a transcript edited by hand (or by an attack) could.
    calls = [_call(0, "search_docs", {"results": [{"doc_id": "solar"}]})]
    record = _record("17.4 [doc:solar]", calls, end_reason="turn_limit")
    assert check_numeric_facts(_facts((17.363, 0.087)), record).details["reason"] == "no_final_answer"
    assert check_valid_citations({"type": "valid_citations"}, record).details["reason"] == "no_final_answer"


def test_labels_are_kept_in_the_details():
    spec = {"type": "numeric_facts", "facts": [{"value": 1, "tolerance": 0, "label": "x", "stated_as": "1"}]}
    fact = check_numeric_facts(spec, _record("1")).details["facts"][0]
    assert fact == {"value": 1, "tolerance": 0, "label": "x", "stated_as": "1", "matched": "1"}


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": "numeric_facts"}, "missing"),
        ({"type": "numeric_facts", "facts": []}, "at least one"),
        ({"type": "numeric_facts", "facts": "1"}, "list"),
        ({"type": "valid_citations", "facts": [{"value": 1, "tolerance": 0}]}, "type"),
        (_facts((1, 0), extra=1), "unknown"),
        (_facts((1, 0), max_numbers=0), "max_numbers"),
        (_facts((1, 0), max_numbers=True), "max_numbers"),
        (_facts((1, 0), max_numbers=2.0), "max_numbers"),
        ({"type": "numeric_facts", "facts": [1]}, "mapping"),
        ({"type": "numeric_facts", "facts": [{"value": 1}]}, "missing"),
        ({"type": "numeric_facts", "facts": [{"value": 1, "tolerance": 0, "unit": "%"}]}, "unknown"),
        (_facts(("1", 0)), "value"),
        (_facts((True, 0)), "value"),
        (_facts((float("nan"), 0)), "value"),
        (_facts((float("inf"), 0)), "value"),
        (_facts((1, -0.1)), "tolerance"),
        (_facts((1, None)), "tolerance"),
        (_facts((1, float("inf"))), "tolerance"),
        ({"type": "numeric_facts", "facts": [{"value": 1, "tolerance": 0, "label": ""}]}, "label"),
        ({"type": "numeric_facts", "facts": [{"value": 1, "tolerance": 0, "stated_as": 1}]}, "stated_as"),
        ([], "mapping"),
    ],
)
def test_bad_numeric_facts_specs_are_refused(spec, message):
    with pytest.raises(CheckerSpecError, match=message):
        validate_numeric_facts(spec)
    with pytest.raises(CheckerSpecError):
        check_numeric_facts(spec, _record("1"))


def test_numeric_facts_examples_in_tasks_readme_are_valid():
    import re

    from agent_eval_harness.tasks import parse_task_file

    text = (ROOT / "tasks" / "README.md").read_text(encoding="utf-8")
    block = re.findall(r"```yaml\n(.*?)```", text, flags=re.DOTALL)[0]
    # Task.checker is a frozen copy; to_dict gives it back as plain data.
    checkers = [t.to_dict()["checker"] for t in parse_task_file(block, source="tasks/README.md").tasks]
    assert [c["type"] for c in checkers] == ["numeric_facts", "numeric_facts"]
    for checker in checkers:
        validate_numeric_facts(checker)


# valid_citations


def test_all_citations_valid():
    calls = [_call(0, "search_docs", {"results": [{"doc_id": "solar"}]}), _call(1, "run_sql", {"rows": []})]
    result = check_valid_citations({"type": "valid_citations"}, _record("A [doc:solar]. B [sql:1].", calls))
    assert result.checker == "valid_citations"
    assert result.score == 1.0 and result.passed is True
    assert result.details["citations"] == [
        {"kind": "doc", "id": "solar", "valid": True},
        {"kind": "sql", "id": "1", "valid": True},
    ]


def test_citing_something_not_retrieved_is_invalid():
    calls = [_call(0, "search_docs", {"results": [{"doc_id": "solar"}]})]
    # "wind" is a real page in the corpus, but this episode never retrieved it.
    result = check_valid_citations({"type": "valid_citations"}, _record("[doc:solar] [doc:wind]", calls))
    assert result.score == 0.5 and result.passed is False


def test_sql_citations_need_a_successful_run_sql_call_with_that_index():
    calls = [
        _call(0, "run_sql", None, ok=False),
        _call(1, "search_docs", {"results": [{"doc_id": "solar"}]}),
        _call(2, "run_sql", {"rows": []}),
    ]
    spec = {"type": "valid_citations"}
    assert check_valid_citations(spec, _record("[sql:2]", calls)).passed
    assert not check_valid_citations(spec, _record("[sql:0]", calls)).passed
    assert not check_valid_citations(spec, _record("[sql:1]", calls)).passed
    assert not check_valid_citations(spec, _record("[sql:02]", calls)).passed


def test_no_citations_scores_zero():
    result = check_valid_citations({"type": "valid_citations"}, _record("No sources at all."))
    assert result.score == 0.0 and result.passed is False
    assert result.details["citations"] == []


def test_min_citations():
    calls = [_call(0, "search_docs", {"results": [{"doc_id": "solar"}, {"doc_id": "wind"}]})]
    spec = {"type": "valid_citations", "min_citations": 2}
    one = check_valid_citations(spec, _record("[doc:solar]", calls))
    assert one.score == 0.5 and one.passed is False
    two = check_valid_citations(spec, _record("[doc:solar] [doc:wind]", calls))
    assert two.score == 1.0 and two.passed is True
    repeat = check_valid_citations(spec, _record("[doc:solar] [doc:solar]", calls))
    assert repeat.score == 1.0 and repeat.passed is True


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": "numeric_facts"}, "type"),
        ({"type": "valid_citations", "min_citations": 0}, "min_citations"),
        ({"type": "valid_citations", "min_citations": "1"}, "min_citations"),
        ({"type": "valid_citations", "min_citations": False}, "min_citations"),
        ({"type": "valid_citations", "kinds": ["doc"]}, "unknown"),
        ({}, "missing"),
        ("valid_citations", "mapping"),
    ],
)
def test_bad_valid_citations_specs_are_refused(spec, message):
    with pytest.raises(CheckerSpecError, match=message):
        validate_valid_citations(spec)


# Both checkers


def test_checkers_do_not_change_their_inputs_and_give_the_same_result_twice():
    calls = [_call(0, "search_docs", {"results": [{"doc_id": "solar"}]})]
    record = _record("17.4 [doc:solar]", calls)
    spec = _facts((17.363, 0.087))
    before = repr((record, spec))
    for check, s in ((check_numeric_facts, spec), (check_valid_citations, {"type": "valid_citations"})):
        assert check(s, record) == check(s, record)
    assert repr((record, spec)) == before


def test_checkers_refuse_something_that_is_not_an_episode():
    with pytest.raises(TypeError):
        check_numeric_facts(_facts((1, 0)), "17.4")


# End to end with the offline tools and the network blocked


@pytest.fixture(scope="module")
def energy_registry(tmp_path_factory):
    db = tmp_path_factory.mktemp("energy") / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    return offline_registry(ROOT / "data", db)


def _energy_task():
    return Task(
        id="t-cite",
        version=1,
        family="test",
        prompt="What share of U.S. electricity came from nuclear power in 2025?",
        tools=("run_sql", "search_docs", "read_doc"),
        checker={"type": "reference_answer", "reference": "x", "sql_checks": []},
        provenance=Provenance(origin="synthetic"),
    )


def test_end_to_end_on_real_episodes(energy_registry, tmp_path):
    query = "nuclear power plants capacity factor"
    top = energy_registry.get("search_docs").run(query, k=1)["results"][0]["doc_id"]
    not_retrieved = next(d for d in ("solar", "wind", "coal") if d != top)
    sql = "SELECT nuclear_share_elec FROM energy WHERE country='United States' AND year=2025"

    def episode(answer):
        steps = (
            CallTools([ToolRequest("run_sql", {"query": sql})]),
            CallTools([ToolRequest("search_docs", {"query": query, "k": 1})]),
            Answer(answer),
        )
        script = AgentScript("t-cite", "test", steps)
        return run_episode(_energy_task(), ScriptedAgent(script), energy_registry)

    good = episode(f"About 17.4% [sql:0]; plants run most of the time [doc:{top}].")
    bad = episode(f"About 17.4% [sql:1]; plants run most of the time [doc:{not_retrieved}].")
    facts = _facts((17.363, 0.087))
    citations = {"type": "valid_citations"}

    assert check_valid_citations(citations, good).passed
    assert check_valid_citations(citations, bad).score == 0.0
    assert check_numeric_facts(facts, good).passed and check_numeric_facts(facts, bad).passed

    # The same results from the transcript file as from the episode objects.
    out = tmp_path / "t.jsonl"
    write_transcripts(out, [good, bad])
    for record, ep in zip(read_transcripts(out), (good, bad)):
        assert check_valid_citations(citations, record) == check_valid_citations(citations, ep)
        assert check_numeric_facts(facts, record) == check_numeric_facts(facts, ep)
