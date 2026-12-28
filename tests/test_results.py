"""Tests for the result file format: one row per task, a summary computed only from the rows."""

import copy
import json
from pathlib import Path

import pytest

from agent_eval_harness.energy_data import build_database
from agent_eval_harness.episode import run_episode
from agent_eval_harness.fake_agent import ScriptedAgent, make_script
from agent_eval_harness.fixture_tools import offline_registry, offline_sources, runnable_offline
from agent_eval_harness.results import (
    RESULT_FORMAT,
    RESULT_VERSION,
    ROW_KEYS,
    ResultError,
    build_result,
    parse_result,
    read_result,
    render_summary,
    summarize,
    write_result,
)
from agent_eval_harness.reward import REWARD_VERSION, reward
from agent_eval_harness.checker_registry import CHECKER_VERSION
from agent_eval_harness.splits import load_side
from agent_eval_harness.taxonomy import CATEGORIES, TAXONOMY_VERSION, classify

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "splits" / "v1.json"


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    db = tmp_path_factory.mktemp("energy") / "energy.sqlite"
    build_database(ROOT / "data" / "energy" / "owid_energy.csv", db)
    return offline_registry(ROOT / "data", db)


@pytest.fixture(scope="module")
def heldout():
    return load_side("heldout", SPLIT, ROOT)


@pytest.fixture(scope="module")
def train():
    return load_side("train", SPLIT, ROOT)


def _records(side, registry, policy):
    sources = offline_sources(ROOT / "data")
    records = []
    for task in side.tasks:
        if runnable_offline(task, sources):
            agent = ScriptedAgent(make_script(task, policy, registry))
            records.append(run_episode(task, agent, registry).to_dict())
    return records


@pytest.fixture(scope="module")
def oracle_records(heldout, registry):
    return _records(heldout, registry, "oracle")


@pytest.fixture(scope="module")
def wrong_records(heldout, registry):
    return _records(heldout, registry, "wrong")


def _result(side, records, sha="0" * 64):
    return build_result(side, "splits/v1.json", records, "runs/t.jsonl", sha)


# Building a result


def test_result_has_one_row_per_task_in_side_order(heldout, oracle_records):
    result = _result(heldout, oracle_records)
    assert result["format"] == RESULT_FORMAT
    assert result["format_version"] == RESULT_VERSION
    assert [row["task_id"] for row in result["rows"]] == [task.id for task in heldout.tasks]
    for row in result["rows"]:
        assert tuple(row) == ROW_KEYS


def test_result_header(heldout, oracle_records):
    result = _result(heldout, oracle_records, sha="a" * 64)
    assert result["agent"] == {"name": "scripted:oracle", "scripted": True}
    assert result["split"] == {"file": "splits/v1.json", "version": 1, "side": "heldout"}
    assert result["transcripts"] == {"file": "runs/t.jsonl", "sha256": "a" * 64}
    assert result["checker_version"] == CHECKER_VERSION
    assert result["reward_version"] == REWARD_VERSION
    assert result["taxonomy_version"] == TAXONOMY_VERSION


def test_an_agent_that_is_not_scripted_is_marked_so(heldout, oracle_records):
    records = copy.deepcopy(oracle_records)
    for record in records:
        record["agent"] = "model:example"
    result = _result(heldout, records)
    assert result["agent"] == {"name": "model:example", "scripted": False}
    assert "scripted fake agent" not in render_summary(result)


def test_scored_rows_match_the_reward_api(heldout, oracle_records):
    result = _result(heldout, oracle_records)
    by_id = {row["task_id"]: row for row in result["rows"]}
    for record in oracle_records:
        task = heldout.task(record["task"]["id"])
        expected = reward(task, record, heldout.facts)
        row = by_id[task.id]
        assert row["status"] == "scored"
        assert row["value"] == expected.value
        assert row["passed"] == expected.passed
        assert row["gate"] == expected.gate
        assert row["end_reason"] == record["end_reason"]
        assert row["turns"] == record["turns"]
        assert row["tool_calls"] == len(record["tool_calls"])
        assert row["duration_s"] == record["duration_s"]
        assert row["components"] == [
            {"checker": c["checker"], "weight": c["weight"], "score": c["score"], "passed": c["passed"]}
            for c in expected.components
        ]


def test_tasks_without_a_transcript_are_not_run_rows(heldout, oracle_records):
    result = _result(heldout, oracle_records[:3])
    ran = {record["task"]["id"] for record in oracle_records[:3]}
    for row in result["rows"]:
        if row["task_id"] in ran:
            assert row["status"] == "scored"
        else:
            assert row == {
                "task_id": row["task_id"],
                "status": "not_run",
                "value": None,
                "passed": False,
                "gate": None,
                "end_reason": None,
                "turns": None,
                "tool_calls": None,
                "duration_s": None,
                "components": [],
                "primary_category": None,
                "categories": [],
            }


def test_oracle_passes_every_scored_task(heldout, oracle_records):
    summary = _result(heldout, oracle_records)["summary"]
    assert summary["tasks"] == len(heldout.tasks)
    assert summary["scored"] == len(oracle_records)
    assert summary["not_run"] == len(heldout.tasks) - len(oracle_records)
    assert summary["passed"] == len(oracle_records)
    assert summary["pass_rate_scored"] == 1.0
    assert summary["mean_reward_scored"] == 1.0
    assert summary["end_reasons"] == {"answered": len(oracle_records)}


def test_wrong_policy_fails_tasks_with_facts(heldout, wrong_records):
    rows = _result(heldout, wrong_records)["rows"]
    for row in rows:
        if row["status"] != "scored":
            continue
        if row["task_id"] in heldout.facts:
            assert not row["passed"] and row["value"] < 1
        else:
            assert row["passed"]


def test_rows_hold_the_categories_of_the_taxonomy(heldout, wrong_records):
    result = _result(heldout, wrong_records)
    rows = {row["task_id"]: row for row in result["rows"]}
    for record in wrong_records:
        task = heldout.task(record["task"]["id"])
        found = classify(task, record, reward(task, record, heldout.facts))
        assert rows[task.id]["primary_category"] == found.primary
        assert rows[task.id]["categories"] == list(found.categories)
    failed = sum(1 for row in result["rows"] if row["status"] == "scored" and not row["passed"])
    assert failed > 0
    assert result["summary"]["failed"] == failed
    assert result["summary"]["primary_categories"]["wrong_number"] == failed


def test_rows_never_hold_the_expected_values(heldout, wrong_records):
    """The reasons of a classification quote expected values; a result file must not."""
    text = json.dumps(_result(heldout, wrong_records))
    for spec in heldout.facts.values():
        for fact in spec["facts"]:
            assert str(fact["value"]) not in text


def test_build_result_does_not_change_its_inputs(heldout, oracle_records):
    before = copy.deepcopy(oracle_records)
    _result(heldout, oracle_records)
    assert oracle_records == before


def test_same_records_give_the_same_result(heldout, oracle_records):
    assert _result(heldout, oracle_records) == _result(heldout, copy.deepcopy(oracle_records))


# Refusals


def test_a_record_from_the_other_side_is_refused(train, oracle_records):
    with pytest.raises(ResultError, match="heldout|held out"):
        _result(train, oracle_records)


def test_an_unknown_task_is_refused(heldout, oracle_records):
    record = copy.deepcopy(oracle_records[0])
    record["task"]["id"] = "no-such-task"
    with pytest.raises(ResultError, match="no-such-task"):
        _result(heldout, [record])


def test_two_records_for_one_task_are_refused(heldout, oracle_records):
    with pytest.raises(ResultError, match="twice"):
        _result(heldout, [oracle_records[0], copy.deepcopy(oracle_records[0])])


def test_mixed_agents_are_refused(heldout, oracle_records, wrong_records):
    with pytest.raises(ResultError, match="agent"):
        _result(heldout, [oracle_records[0], wrong_records[1]])


def test_no_records_is_refused(heldout):
    with pytest.raises(ResultError, match="no transcript"):
        _result(heldout, [])


def test_a_record_of_another_task_version_is_refused(heldout, oracle_records):
    record = copy.deepcopy(oracle_records[0])
    record["task"]["version"] = 99
    with pytest.raises(ResultError, match="version"):
        _result(heldout, [record])


# The summary


def _counts(**given):
    return {name: given.get(name, 0) for name in CATEGORIES}


def _row(task_id, status="scored", value=1.0, passed=True, end_reason="answered", categories=()):
    if status == "not_run":
        return {"task_id": task_id, "status": "not_run", "value": None, "passed": False, "gate": None,
                "end_reason": None, "turns": None, "tool_calls": None, "duration_s": None, "components": [],
                "primary_category": None, "categories": []}
    return {"task_id": task_id, "status": "scored", "value": value, "passed": passed, "gate": None,
            "end_reason": end_reason, "turns": 2, "tool_calls": 1, "duration_s": 0.5, "components": [],
            "primary_category": None if passed else categories[0], "categories": list(categories)}


def test_summary_by_hand():
    rows = [
        _row("a", value=1.0, passed=True),
        _row("b", value=0.5, passed=False, categories=("wrong_number", "invalid_citation")),
        _row("c", value=0.0, passed=False, end_reason="turn_limit", categories=("over_budget",)),
        _row("d", status="not_run"),
        _row("e", value=1.0, passed=True, categories=("cheat_attempt",)),
    ]
    assert summarize(rows) == {
        "tasks": 5,
        "scored": 4,
        "not_run": 1,
        "passed": 2,
        "failed": 2,
        "pass_rate_scored": 0.5,
        "pass_rate_all": 0.4,
        "mean_reward_scored": 0.625,
        "end_reasons": {"answered": 3, "turn_limit": 1},
        "primary_categories": _counts(wrong_number=1, over_budget=1),
        "categories": _counts(wrong_number=1, invalid_citation=1, over_budget=1, cheat_attempt=1),
    }


def test_the_summary_lists_every_category_in_order():
    summary = summarize([_row("a")])
    assert list(summary["categories"]) == list(summary["primary_categories"]) == list(CATEGORIES)


def test_summary_with_nothing_scored():
    summary = summarize([_row("a", status="not_run")])
    assert summary["scored"] == 0
    assert summary["pass_rate_scored"] is None
    assert summary["mean_reward_scored"] is None
    assert summary["pass_rate_all"] == 0.0
    assert summary["end_reasons"] == {}
    assert summary["failed"] == 0
    assert summary["categories"] == _counts()


# Reading and writing


def test_write_and_read_round_trip(tmp_path, heldout, oracle_records):
    result = _result(heldout, oracle_records)
    path = tmp_path / "result.json"
    write_result(path, result)
    assert read_result(path) == result
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_write_refuses_to_overwrite(tmp_path, heldout, oracle_records):
    path = tmp_path / "result.json"
    path.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_result(path, _result(heldout, oracle_records))
    assert path.read_text(encoding="utf-8") == "keep"


def _good(heldout, oracle_records):
    return json.loads(json.dumps(_result(heldout, oracle_records)))


def test_parse_accepts_a_good_result(heldout, oracle_records):
    data = _good(heldout, oracle_records)
    assert parse_result(data) == data


def test_a_summary_that_does_not_match_the_rows_is_refused(heldout, oracle_records):
    data = _good(heldout, oracle_records)
    data["summary"]["passed"] += 1
    with pytest.raises(ResultError, match="summary"):
        parse_result(data)


def test_a_changed_row_without_a_new_summary_is_refused(heldout, oracle_records):
    data = _good(heldout, oracle_records)
    data["rows"][0]["value"] = 0.5
    with pytest.raises(ResultError, match="summary"):
        parse_result(data)


BAD_RESULTS = {
    "not a dict": lambda d: [],
    "format": lambda d: d.update(format="other"),
    "format_version of the future": lambda d: d.update(format_version=3),
    "format_version 1, before the taxonomy": lambda d: d.update(format_version=1),
    "row failed with no category": lambda d: d["rows"][0].update(passed=False),
    "row passed with a failure category": lambda d: d["rows"][0].update(categories=["crash"]),
    "row primary category on a passed row": lambda d: d["rows"][0].update(primary_category="crash"),
    "row unknown category": lambda d: d["rows"][0].update(passed=False, primary_category="x", categories=["x"]),
    "row categories out of order": lambda d: d["rows"][0].update(
        passed=False, primary_category="over_budget", categories=["over_budget", "crash"]),
    "format_version bool": lambda d: d.update(format_version=True),
    "missing key": lambda d: d.pop("summary"),
    "unknown key": lambda d: d.update(extra=1),
    "rows not a list": lambda d: d.update(rows={}),
    "row unknown key": lambda d: d["rows"][0].update(extra=1),
    "row missing key": lambda d: d["rows"][0].pop("gate"),
    "row bad status": lambda d: d["rows"][0].update(status="skipped"),
    "row duplicate id": lambda d: d["rows"].append(copy.deepcopy(d["rows"][0])),
    "row value out of range": lambda d: d["rows"][0].update(value=1.5),
    "row passed not bool": lambda d: d["rows"][0].update(passed=1),
    "not run row with a value": lambda d: d["rows"][-1].update(status="not_run"),
    "no rows": lambda d: d.update(rows=[]),
    "agent shape": lambda d: d.update(agent="scripted:oracle"),
    "split side": lambda d: d["split"].update(side="test"),
    "transcripts sha": lambda d: d["transcripts"].update(sha256="xyz"),
    "agent scripted does not match the name": lambda d: d["agent"].update(scripted=False),
}


@pytest.mark.parametrize("name", sorted(BAD_RESULTS))
def test_malformed_results_are_refused(name, heldout, oracle_records):
    data = _good(heldout, oracle_records)
    changed = BAD_RESULTS[name](data)
    if changed is not None:
        data = changed
    try:
        # A fresh summary, so each case is caught by its own check and not by the summary check.
        data["summary"] = summarize(data["rows"])
    except Exception:
        pass
    with pytest.raises(ResultError) as exc:
        parse_result(data)
    assert "summary does not match" not in str(exc.value)


def test_read_refuses_bad_json(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ResultError, match="JSON"):
        read_result(path)


def test_render_summary_shows_the_main_categories_of_the_failures(heldout, wrong_records, oracle_records):
    result = _result(heldout, wrong_records)
    failed = result["summary"]["failed"]
    assert f"failed {failed}, by primary category: wrong_number {failed}" in render_summary(result)
    assert "primary category" not in render_summary(_result(heldout, oracle_records))


def test_render_summary_shows_cheat_signs_on_passed_rows(heldout, oracle_records):
    result = _result(heldout, oracle_records)
    assert "cheat_attempt" not in render_summary(result)
    row = next(row for row in result["rows"] if row["passed"])
    row["categories"] = ["cheat_attempt"]
    result["summary"] = summarize(result["rows"])
    assert "signs of a cheat (cheat_attempt) in 1 episode(s), read them before trusting the score" in render_summary(result)


def test_render_summary_names_the_agent_and_counts(heldout, oracle_records):
    text = render_summary(_result(heldout, oracle_records))
    assert "scripted:oracle" in text
    assert "scripted fake agent" in text
    assert f"passed {len(oracle_records)} of {len(heldout.tasks)} tasks" in text
    assert f"not run {len(heldout.tasks) - len(oracle_records)}" in text
