"""Slice 3: the 32 orchestrator tasks imported into tasks/energy/v1.yaml."""

import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agent_eval_harness.import_orchestrator import (
    CHECKER_TYPE,
    SOURCE_TOOLS,
    OrchestratorImportError,
    convert,
    main,
)
from agent_eval_harness.tasks import load_task_file, parse_task_file

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "energy" / "v1.yaml"
SOURCE_COPY = ROOT / "data" / "orchestrator" / "tasks_fdb7aeb.yaml"
SCRIPT = ROOT / "scripts" / "import_orchestrator_tasks.py"

REPOSITORY = "armaanwaels/multi-agent-research-orchestrator"
COMMIT = "fdb7aeb737dd4f2755e6163f50142f5ec0e8e7fb"
SOURCE_PATH = "evals/tasks.yaml"


def source_items():
    return yaml.safe_load(SOURCE_COPY.read_text(encoding="utf-8"))


def tasks():
    return load_task_file(TASK_FILE).tasks


# The committed task file


def test_task_file_loads_with_the_strict_loader():
    task_set = load_task_file(TASK_FILE)
    assert task_set.family == "energy"
    assert task_set.version == 1
    assert len(task_set.tasks) == 32


def test_same_ids_in_the_same_order_as_the_source():
    assert [t.id for t in tasks()] == [item["id"] for item in source_items()]


def test_43_sql_checks_on_16_tasks():
    counts = [len(t.checker["sql_checks"]) for t in tasks()]
    assert sum(counts) == 43
    assert sum(1 for n in counts if n) == 16


def test_source_type_counts_match_the_plan():
    tags = collections.Counter(tag for t in tasks() for tag in t.tags)
    assert tags == {
        "source:docs": 17,
        "source:sql": 16,
        "source:web": 12,
        "source:arxiv": 6,
        "source:wikipedia": 4,
    }
    assert sum(1 for t in tasks() if len(t.tags) >= 2) == 22


def test_provenance_names_repository_commit_and_path():
    for task in tasks():
        assert task.provenance.origin == "imported"
        assert task.provenance.repository == REPOSITORY
        assert task.provenance.commit == COMMIT
        assert task.provenance.path == SOURCE_PATH


def test_text_and_checks_are_carried_over_unchanged():
    for task, item in zip(tasks(), source_items(), strict=True):
        assert task.prompt == item["question"]
        assert task.checker["type"] == CHECKER_TYPE
        assert task.checker["reference"] == item["reference"]
        got = [dict(c) for c in task.checker["sql_checks"]]
        assert got == item.get("checks", [])


def test_tools_and_tags_follow_the_sources():
    for task, item in zip(tasks(), source_items(), strict=True):
        expected_tools = [tool for s in item["sources"] for tool in SOURCE_TOOLS[s]]
        assert list(task.tools) == expected_tools
        assert list(task.tags) == [f"source:{s}" for s in item["sources"]]


def test_agent_view_holds_no_reference_text_or_expected_value():
    for task in tasks():
        view = json.dumps(task.agent_view())
        assert task.checker["reference"] not in view
        for check in task.checker["sql_checks"]:
            assert check["sql"] not in view
            assert repr(check["expect"]) not in view


def test_header_records_the_hash_of_the_source_copy():
    digest = hashlib.sha256(SOURCE_COPY.read_bytes()).hexdigest()
    header = TASK_FILE.read_text(encoding="utf-8").splitlines()[:6]
    assert f"# Source sha256: {digest}" in header
    assert any(COMMIT in line for line in header)


def test_regenerating_from_the_source_copy_gives_the_same_bytes():
    text = convert(
        SOURCE_COPY.read_bytes(),
        repository=REPOSITORY,
        commit=COMMIT,
        source_path=SOURCE_PATH,
    )
    assert text == TASK_FILE.read_text(encoding="utf-8")


# The converter refuses source files it does not understand

GOOD_ITEM = {
    "id": "t01-x",
    "question": "What share?",
    "sources": ["sql", "docs"],
    "reference": "About 17%.",
    "checks": [{"sql": "SELECT 1", "expect": 17.363}],
}


def convert_items(items):
    return convert(
        yaml.safe_dump(items).encode("utf-8"),
        repository=REPOSITORY,
        commit=COMMIT,
        source_path=SOURCE_PATH,
    )


def changed(**changes):
    item = json.loads(json.dumps(GOOD_ITEM))
    for key, value in changes.items():
        if value is None:
            del item[key]
        else:
            item[key] = value
    return [item]


def test_good_item_converts_and_loads():
    task = parse_task_file(convert_items([GOOD_ITEM])).tasks[0]
    assert task.tools == ("run_sql", "search_docs", "read_doc")
    assert task.tags == ("source:sql", "source:docs")
    assert task.checker["sql_checks"][0]["expect"] == 17.363


def test_tool_groups_do_not_overlap():
    names = [tool for group in SOURCE_TOOLS.values() for tool in group]
    assert len(names) == len(set(names))


def test_question_is_kept_exactly_as_written():
    question = "  What share?\nAnd why?  "
    task = parse_task_file(convert_items(changed(question=question))).tasks[0]
    assert task.prompt == question


def test_task_without_checks_gets_an_empty_list():
    task = parse_task_file(convert_items(changed(checks=None))).tasks[0]
    assert task.checker["sql_checks"] == ()


@pytest.mark.parametrize(
    "items, message",
    [
        (changed(answer="x"), "unknown key"),
        (changed(question=None), "missing key"),
        (changed(sources=["sql", "radio"]), "unknown source"),
        (changed(sources=[]), "sources"),
        (changed(sources=["sql", "sql"]), "twice"),
        (changed(checks=[{"sql": "SELECT 1", "expect": 1.0, "tol": 0.1}]), "unknown key"),
        (changed(checks=[{"sql": "SELECT 1"}]), "missing key"),
        (changed(checks=[{"sql": "SELECT 1", "expect": True}]), "expect"),
        (changed(checks=[{"sql": "SELECT 1", "expect": "17"}]), "expect"),
        (changed(question=" "), "question"),
        (GOOD_ITEM, "list"),
        ([GOOD_ITEM, GOOD_ITEM], "duplicate id"),
    ],
)
def test_converter_refuses_bad_source(items, message):
    with pytest.raises(OrchestratorImportError, match=message):
        convert_items(items)


def test_converter_refuses_a_repeated_yaml_key():
    text = b"- id: a\n  id: b\n  question: q\n  sources: [sql]\n  reference: r\n"
    with pytest.raises(OrchestratorImportError, match="duplicate key"):
        convert(text, repository=REPOSITORY, commit=COMMIT, source_path=SOURCE_PATH)


def test_converter_refuses_a_short_commit():
    with pytest.raises(OrchestratorImportError, match="commit"):
        convert(
            yaml.safe_dump([GOOD_ITEM]).encode(),
            repository=REPOSITORY,
            commit="fdb7aeb",
            source_path=SOURCE_PATH,
        )


# The command line


def cli_args(out, *extra):
    return [
        "--source",
        str(SOURCE_COPY),
        "--repository",
        REPOSITORY,
        "--commit",
        COMMIT,
        "--source-path",
        SOURCE_PATH,
        "--out",
        str(out),
        *extra,
    ]


def test_check_mode_passes_on_the_committed_file():
    assert main(cli_args(TASK_FILE, "--check")) == 0


def test_check_mode_fails_on_a_stale_file(tmp_path):
    stale = tmp_path / "v1.yaml"
    stale.write_text("stale\n", encoding="utf-8")
    assert main(cli_args(stale, "--check")) == 1
    assert stale.read_text(encoding="utf-8") == "stale\n"


def test_write_mode_refuses_to_overwrite_without_force(tmp_path):
    out = tmp_path / "v1.yaml"
    out.write_text("old\n", encoding="utf-8")
    assert main(cli_args(out)) == 2
    assert out.read_text(encoding="utf-8") == "old\n"
    assert main(cli_args(out, "--force")) == 0
    assert out.read_text(encoding="utf-8") == TASK_FILE.read_text(encoding="utf-8")


def test_script_wrapper_runs(tmp_path):
    out = tmp_path / "v1.yaml"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *cli_args(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert out.read_text(encoding="utf-8") == TASK_FILE.read_text(encoding="utf-8")
