"""Task schema v1 and its strict YAML loader."""

import copy
import dataclasses
import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

from agent_eval_harness.tasks import (
    SCHEMA_VERSION,
    Provenance,
    Task,
    TaskFormatError,
    TaskSet,
    load_task_file,
    load_tasks,
    parse_task_file,
)

ROOT = Path(__file__).resolve().parents[1]

HIDDEN = "the hidden answer is 4217"


def good_doc():
    """A valid task file as plain data. Tests change one thing and expect an error."""
    return {
        "schema_version": 1,
        "family": "demo",
        "version": 1,
        "provenance": {"origin": "synthetic", "note": "written for the tests"},
        "tasks": [
            {
                "id": "demo-001",
                "prompt": "How many rows does the table have?",
                "tools": ["run_sql"],
                "checker": {"type": "numeric_facts", "expected": [4217], "reference": HIDDEN},
            },
            {
                "id": "demo-002",
                "prompt": "Name the largest region.\n",
                "tools": ["run_sql", "search_docs"],
                "checker": {"type": "numeric_facts", "expected": [{"value": 1.5, "tolerance": 0.01}]},
                "tags": ["source:sql", "source:docs"],
                "provenance": {
                    "origin": "imported",
                    "repository": "example/some-repo",
                    "commit": "0123abc",
                    "path": "evals/tasks.yaml",
                },
            },
        ],
    }


def parse(doc, source="demo.yaml"):
    return parse_task_file(yaml.safe_dump(doc, sort_keys=False), source=source)


def error_for(doc):
    with pytest.raises(TaskFormatError) as caught:
        parse(doc)
    return str(caught.value)


# A valid file


def test_good_file_loads():
    task_set = parse(good_doc())
    assert isinstance(task_set, TaskSet)
    assert task_set.family == "demo"
    assert task_set.version == 1
    assert [t.id for t in task_set.tasks] == ["demo-001", "demo-002"]

    first = task_set.tasks[0]
    assert isinstance(first, Task)
    assert first.family == "demo"
    assert first.version == 1
    assert first.prompt == "How many rows does the table have?"
    assert first.tools == ("run_sql",)
    assert first.tags == ()
    assert first.checker_type == "numeric_facts"
    assert first.checker["expected"] == (4217,)


def test_schema_version_constant_is_one():
    assert SCHEMA_VERSION == 1


def test_file_provenance_is_the_default_and_a_task_can_replace_it():
    first, second = parse(good_doc()).tasks
    assert first.provenance == Provenance(origin="synthetic", note="written for the tests")
    assert second.provenance == Provenance(
        origin="imported",
        repository="example/some-repo",
        commit="0123abc",
        path="evals/tasks.yaml",
    )


def test_file_provenance_may_be_left_out_when_every_task_has_its_own():
    doc = good_doc()
    doc["tasks"][0]["provenance"] = doc.pop("provenance")
    assert len(parse(doc).tasks) == 2


def test_prompt_text_is_kept_exactly():
    assert parse(good_doc()).tasks[1].prompt == "Name the largest region.\n"


def test_load_task_file_reads_from_disk(tmp_path):
    path = tmp_path / "v1.yaml"
    path.write_text(yaml.safe_dump(good_doc(), sort_keys=False), encoding="utf-8")
    task_set = load_task_file(path)
    assert [t.id for t in task_set.tasks] == ["demo-001", "demo-002"]


def test_missing_file_is_a_plain_file_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_task_file(tmp_path / "nope.yaml")


# Unknown keys


@pytest.mark.parametrize(
    "change, where",
    [
        (lambda d: d.update(extra=1), "top level"),
        (lambda d: d["tasks"][0].update(promt="typo"), "tasks[0]"),
        (lambda d: d["tasks"][1].update(reference="answers do not go here"), "tasks[1]"),
        (lambda d: d["provenance"].update(url="x"), "provenance"),
        (lambda d: d["tasks"][1]["provenance"].update(sha="x"), "tasks[1]"),
    ],
)
def test_unknown_key_is_an_error(change, where):
    doc = good_doc()
    change(doc)
    message = error_for(doc)
    assert "unknown key" in message
    assert where in message


def test_unknown_key_error_names_the_key_and_the_task():
    doc = good_doc()
    doc["tasks"][0]["promt"] = "typo"
    message = error_for(doc)
    assert "'promt'" in message
    assert "demo-001" in message
    assert message.startswith("demo.yaml: ")


# Missing keys


@pytest.mark.parametrize("key", ["schema_version", "family", "version", "tasks"])
def test_missing_top_level_key_is_an_error(key):
    doc = good_doc()
    del doc[key]
    message = error_for(doc)
    assert "missing key" in message
    assert repr(key) in message


@pytest.mark.parametrize("key", ["id", "prompt", "tools", "checker"])
def test_missing_task_key_is_an_error(key):
    doc = good_doc()
    del doc["tasks"][1][key]
    message = error_for(doc)
    assert "missing key" in message
    assert repr(key) in message
    assert "tasks[1]" in message


def test_checker_without_a_type_is_an_error():
    doc = good_doc()
    del doc["tasks"][0]["checker"]["type"]
    message = error_for(doc)
    assert "missing key" in message
    assert "'type'" in message


def test_task_without_any_provenance_is_an_error():
    doc = good_doc()
    del doc["provenance"]
    message = error_for(doc)
    assert "provenance" in message
    assert "tasks[0]" in message


def test_provenance_without_origin_is_an_error():
    doc = good_doc()
    del doc["provenance"]["origin"]
    assert "'origin'" in error_for(doc)


@pytest.mark.parametrize("key", ["repository", "commit"])
def test_imported_provenance_needs_repository_and_commit(key):
    doc = good_doc()
    del doc["tasks"][1]["provenance"][key]
    message = error_for(doc)
    assert "missing key" in message
    assert repr(key) in message


# Duplicates


def test_duplicate_id_in_one_file_is_an_error():
    doc = good_doc()
    doc["tasks"][1]["id"] = "demo-001"
    message = error_for(doc)
    assert "duplicate id" in message
    assert "'demo-001'" in message
    assert "tasks[0]" in message and "tasks[1]" in message


def test_duplicate_yaml_key_is_an_error_instead_of_last_one_wins():
    text = yaml.safe_dump(good_doc(), sort_keys=False)
    text = text.replace(
        "  prompt: How many rows does the table have?\n",
        "  prompt: How many rows does the table have?\n  prompt: A second prompt\n",
    )
    assert text.count("prompt: A second prompt") == 1
    with pytest.raises(TaskFormatError, match="duplicate key 'prompt'"):
        parse_task_file(text, source="demo.yaml")


def test_duplicate_yaml_key_inside_a_checker_is_an_error():
    text = (
        "schema_version: 1\nfamily: demo\nversion: 1\n"
        "provenance: {origin: synthetic}\n"
        "tasks:\n"
        "  - id: a\n    prompt: p\n    tools: []\n"
        "    checker: {type: exact, expected: 1, expected: 2}\n"
    )
    with pytest.raises(TaskFormatError, match="duplicate key 'expected'"):
        parse_task_file(text)


def test_load_tasks_joins_files_in_order(tmp_path):
    one = good_doc()
    two = good_doc()
    two["family"] = "other"
    two["tasks"][0]["id"] = "other-001"
    two["tasks"][1]["id"] = "other-002"
    path_one = tmp_path / "one.yaml"
    path_two = tmp_path / "two.yaml"
    path_one.write_text(yaml.safe_dump(one), encoding="utf-8")
    path_two.write_text(yaml.safe_dump(two), encoding="utf-8")
    tasks = load_tasks([path_one, path_two])
    assert [t.id for t in tasks] == ["demo-001", "demo-002", "other-001", "other-002"]
    assert [t.family for t in tasks] == ["demo", "demo", "other", "other"]


def test_load_tasks_rejects_the_same_id_in_two_files(tmp_path):
    one = good_doc()
    two = good_doc()
    two["family"] = "other"
    two["tasks"][0]["id"] = "other-001"
    path_one = tmp_path / "one.yaml"
    path_two = tmp_path / "two.yaml"
    path_one.write_text(yaml.safe_dump(one), encoding="utf-8")
    path_two.write_text(yaml.safe_dump(two), encoding="utf-8")
    with pytest.raises(TaskFormatError) as caught:
        load_tasks([path_one, path_two])
    message = str(caught.value)
    assert "duplicate id 'demo-002'" in message
    assert "one.yaml" in message and "two.yaml" in message


# Wrong values


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(schema_version="1"), "schema_version"),
        (lambda d: d.update(schema_version=1.0), "schema_version"),
        (lambda d: d.update(schema_version=True), "schema_version"),
        (lambda d: d.update(family="Demo Family"), "family"),
        (lambda d: d.update(version=0), "version"),
        (lambda d: d.update(version=1.0), "version"),
        (lambda d: d.update(version=True), "version"),
        (lambda d: d.update(version="1"), "version"),
        (lambda d: d.update(tasks=[]), "tasks"),
        (lambda d: d.update(tasks={"a": 1}), "tasks"),
        (lambda d: d["tasks"].__setitem__(0, "not a mapping"), "tasks[0]"),
        (lambda d: d["tasks"][0].update(id=12), "id"),
        (lambda d: d["tasks"][0].update(id="has space"), "id"),
        (lambda d: d["tasks"][0].update(id="../escape"), "id"),
        (lambda d: d["tasks"][0].update(id=""), "id"),
        (lambda d: d["tasks"][0].update(id="x" * 81), "id"),
        (lambda d: d["tasks"][0].update(prompt="   \n"), "prompt"),
        (lambda d: d["tasks"][0].update(prompt=["a list"]), "prompt"),
        (lambda d: d["tasks"][0].update(tools="run_sql"), "tools"),
        (lambda d: d["tasks"][0].update(tools=["run_sql", "run_sql"]), "tools"),
        (lambda d: d["tasks"][0].update(tools=["Run SQL"]), "tools"),
        (lambda d: d["tasks"][0].update(tools=[3]), "tools"),
        (lambda d: d["tasks"][0].update(checker="numeric_facts"), "checker"),
        (lambda d: d["tasks"][0]["checker"].update(type="Not A Name"), "checker"),
        (lambda d: d["tasks"][0]["checker"].update(type=5), "checker"),
        (lambda d: d["tasks"][0].update(tags="source:sql"), "tags"),
        (lambda d: d["tasks"][0].update(tags=["ok", "ok"]), "tags"),
        (lambda d: d["tasks"][0].update(tags=["has space"]), "tags"),
        (lambda d: d["provenance"].update(origin="found somewhere"), "origin"),
        (lambda d: d["provenance"].update(note=7), "note"),
        (lambda d: d["provenance"].update(repository="x/y"), "repository"),
        (lambda d: d["provenance"].update(commit="0123abc"), "commit"),
        (lambda d: d["tasks"][1]["provenance"].update(commit="not hex"), "commit"),
        (lambda d: d["tasks"][1]["provenance"].update(commit="abc"), "commit"),
        (lambda d: d.update(provenance="synthetic"), "provenance"),
    ],
)
def test_wrong_value_is_an_error(change, expected):
    doc = good_doc()
    change(doc)
    assert expected in error_for(doc)


def test_empty_tool_list_is_allowed():
    doc = good_doc()
    doc["tasks"][0]["tools"] = []
    assert parse(doc).tasks[0].tools == ()


def test_unquoted_numeric_commit_gets_a_hint_to_quote_it():
    text = yaml.safe_dump(good_doc(), sort_keys=False).replace("commit: 0123abc", "commit: 1234567")
    assert "commit: 1234567" in text
    with pytest.raises(TaskFormatError, match="quote"):
        parse_task_file(text)


def test_unquoted_numeric_id_gets_a_hint_to_quote_it():
    text = yaml.safe_dump(good_doc(), sort_keys=False).replace("id: demo-001", "id: 001")
    with pytest.raises(TaskFormatError, match="quote"):
        parse_task_file(text)


def test_dates_and_other_yaml_only_types_are_rejected_in_a_checker():
    text = yaml.safe_dump(good_doc(), sort_keys=False).replace(
        "type: numeric_facts\n    expected:\n    - 4217\n",
        "type: numeric_facts\n    expected:\n    - 2026-11-28\n",
    )
    assert "2026-11-28" in text
    with pytest.raises(TaskFormatError, match="checker"):
        parse_task_file(text)


def test_not_a_number_is_rejected_in_a_checker():
    doc = good_doc()
    doc["tasks"][0]["checker"]["expected"] = [float("nan")]
    assert "checker" in error_for(doc)


def test_non_string_key_inside_a_checker_is_rejected():
    doc = good_doc()
    doc["tasks"][0]["checker"]["by_year"] = {2020: 1.0}
    assert "checker" in error_for(doc)


def test_structure_that_contains_itself_is_rejected():
    # A YAML alias can point back at its own anchor.
    text = (
        "schema_version: 1\nfamily: demo\nversion: 1\n"
        "provenance: {origin: synthetic}\n"
        "tasks:\n"
        "  - id: a\n    prompt: p\n    tools: []\n"
        "    checker:\n      type: exact\n      expected: &loop\n        - 1\n        - *loop\n"
    )
    with pytest.raises(TaskFormatError, match="contains itself"):
        parse_task_file(text)


def test_alias_that_repeats_a_value_without_a_loop_is_allowed():
    text = (
        "schema_version: 1\nfamily: demo\nversion: 1\n"
        "provenance: {origin: synthetic}\n"
        "tasks:\n"
        "  - id: a\n    prompt: p\n    tools: []\n"
        "    checker:\n      type: exact\n      first: &same [1, 2]\n      second: *same\n"
    )
    checker = parse_task_file(text).tasks[0].checker
    assert checker["first"] == checker["second"] == (1, 2)


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "just text\n", "a: [unclosed\n"])
def test_text_that_is_not_a_task_file_is_an_error(text):
    with pytest.raises(TaskFormatError):
        parse_task_file(text, source="bad.yaml")


def test_yaml_syntax_error_names_the_file():
    with pytest.raises(TaskFormatError, match=r"^bad\.yaml: "):
        parse_task_file("a: [unclosed\n", source="bad.yaml")


def test_yaml_tags_that_build_python_objects_are_rejected():
    text = "!!python/object/apply:os.getcwd []\n"
    with pytest.raises(TaskFormatError):
        parse_task_file(text)


def test_error_is_a_value_error():
    assert issubclass(TaskFormatError, ValueError)


# What a task shows and to whom


def test_agent_view_has_no_checker_and_no_provenance():
    task = parse(good_doc()).tasks[0]
    view = task.agent_view()
    assert view == {
        "id": "demo-001",
        "family": "demo",
        "version": 1,
        "prompt": "How many rows does the table have?",
        "tools": ["run_sql"],
    }
    assert HIDDEN not in json.dumps(view)


def test_repr_and_str_do_not_show_the_checker():
    task = parse(good_doc()).tasks[0]
    assert HIDDEN not in repr(task)
    assert HIDDEN not in str(task)
    assert HIDDEN not in repr(parse(good_doc()))


def test_to_dict_is_plain_json_data_and_keeps_everything():
    doc = good_doc()
    first, second = parse(doc).tasks
    plain = first.to_dict()
    assert json.loads(json.dumps(plain)) == plain
    assert plain == {
        "id": "demo-001",
        "version": 1,
        "family": "demo",
        "prompt": "How many rows does the table have?",
        "tools": ["run_sql"],
        "checker": {"type": "numeric_facts", "expected": [4217], "reference": HIDDEN},
        "provenance": {"origin": "synthetic", "note": "written for the tests"},
        "tags": [],
    }
    assert second.to_dict()["checker"] == doc["tasks"][1]["checker"]
    assert second.to_dict()["tags"] == ["source:sql", "source:docs"]


def test_task_cannot_be_changed_after_loading():
    task = parse(good_doc()).tasks[1]
    with pytest.raises(dataclasses.FrozenInstanceError):
        task.prompt = "something else"
    with pytest.raises(TypeError):
        task.checker["type"] = "always_pass"
    with pytest.raises(TypeError):
        task.checker["expected"][0]["value"] = 0
    with pytest.raises(AttributeError):
        task.checker["expected"].append(1)


def test_changing_to_dict_output_does_not_change_the_task():
    task = parse(good_doc()).tasks[0]
    plain = task.to_dict()
    plain["checker"]["expected"].append(1)
    plain["tools"].append("extra")
    assert task.to_dict()["checker"]["expected"] == [4217]
    assert task.tools == ("run_sql",)


def test_parsing_does_not_change_the_input_data():
    # parse_task_file takes text, but the freezing step must not share state
    # between two parses of the same text either.
    doc = good_doc()
    before = copy.deepcopy(doc)
    text = yaml.safe_dump(doc, sort_keys=False)
    one = parse_task_file(text)
    two = parse_task_file(text)
    assert doc == before
    assert one == two
    assert one.tasks[0].checker is not two.tasks[0].checker


# The documented example and the declared dependency


def test_example_in_tasks_readme_loads():
    text = (ROOT / "tasks" / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```yaml\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) == 1, "tasks/README.md should hold exactly one yaml example"
    task_set = parse_task_file(blocks[0], source="tasks/README.md")
    assert task_set.family == "example"
    assert len(task_set.tasks) == 2
    assert {t.provenance.origin for t in task_set.tasks} == {"synthetic", "imported"}


def test_pyyaml_is_a_declared_dependency():
    with open(ROOT / "pyproject.toml", "rb") as handle:
        project = tomllib.load(handle)["project"]
    names = [re.split(r"[<>=!~ ]", dep, maxsplit=1)[0].lower() for dep in project["dependencies"]]
    assert "pyyaml" in names
