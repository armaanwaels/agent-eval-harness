"""Import the orchestrator eval tasks into the task format of this repository.

Source: `evals/tasks.yaml` in armaanwaels/multi-agent-research-orchestrator.
Each source item has the keys `id`, `question`, `sources`, `reference` and,
on some items, `checks` (a list of `{sql, expect}`). They map to schema v1 so:

- `question` becomes `prompt`, unchanged.
- `sources` becomes `tools` (see SOURCE_TOOLS) and one `source:<type>` tag per source.
- `reference` and `checks` go inside the checker, which is grader side only.

The checker type `reference_answer` holds data and grades nothing. The orchestrator's
SQL checks test the reference answers, not an agent's answer. Checkers that grade
an agent's answer arrive with slices 9 and 10, in a new version of the task file.

The output is plain text that this module writes the same way every time, so the
committed task file can be checked against a fresh import byte for byte.
"""

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

import yaml

from agent_eval_harness.tasks import TaskFormatError, _read_yaml, parse_task_file

CHECKER_TYPE = "reference_answer"
FAMILY = "energy"
VERSION = 1

# Tool names follow AUTOPILOT/PLAN.md slices 5 and 6. The tools themselves do not
# exist yet; the loader does not check tool names until the registry in slice 5.
SOURCE_TOOLS = {
    "sql": ("run_sql",),
    "docs": ("search_docs", "read_doc"),
    "web": ("search_web", "read_article"),
    "arxiv": ("search_papers",),
    "wikipedia": ("search_wikipedia", "read_wikipedia"),
}

_ITEM_REQUIRED = ("id", "question", "sources", "reference")
_ITEM_OPTIONAL = ("checks",)
_CHECK_KEYS = ("sql", "expect")
_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


class OrchestratorImportError(ValueError):
    """The source file is not in the shape this importer understands."""


def _fail(where, message):
    raise OrchestratorImportError(f"{where}: {message}")


def _keys(mapping, required, optional, where):
    if not isinstance(mapping, dict):
        _fail(where, f"must be a mapping, got {type(mapping).__name__}")
    unknown = [k for k in mapping if k not in required + optional]
    if unknown:
        _fail(where, f"unknown key {unknown[0]!r}")
    missing = [k for k in required if k not in mapping]
    if missing:
        _fail(where, f"missing key {missing[0]!r}")


def _text(value, key, where):
    if not isinstance(value, str) or not value.strip():
        _fail(where, f"{key} must be non-empty text")
    return value


def _sources(value, where):
    if not isinstance(value, list) or not value:
        _fail(where, "sources must be a list with at least one source type")
    for source in value:
        if source not in SOURCE_TOOLS:
            _fail(where, f"unknown source type {source!r}")
    if len(set(value)) != len(value):
        _fail(where, "a source type is listed twice")
    return value


def _checks(value, where):
    if not isinstance(value, list):
        _fail(where, "checks must be a list")
    out = []
    for index, check in enumerate(value):
        place = f"{where}: checks[{index}]"
        _keys(check, _CHECK_KEYS, (), place)
        sql = _text(check["sql"], "sql", place)
        expect = check["expect"]
        if isinstance(expect, bool) or not isinstance(expect, (int, float)):
            _fail(place, f"expect must be a number, got {type(expect).__name__}")
        if not math.isfinite(expect):
            _fail(place, "expect must be a finite number")
        out.append({"sql": sql, "expect": expect})
    return out


def _tools(sources):
    # The tool groups do not overlap and a source is never listed twice,
    # so no tool can appear twice here.
    return [tool for source in sources for tool in SOURCE_TOOLS[source]]


def _convert_item(item, index):
    where = f"item {index}"
    _keys(item, _ITEM_REQUIRED, _ITEM_OPTIONAL, where)
    task_id = _text(item["id"], "id", where)
    where = f"item {index} ({task_id})"
    sources = _sources(item["sources"], where)
    return {
        "id": task_id,
        "prompt": _text(item["question"], "question", where),
        "tools": _tools(sources),
        "checker": {
            "type": CHECKER_TYPE,
            "reference": _text(item["reference"], "reference", where),
            "sql_checks": _checks(item.get("checks", []), where),
        },
        "tags": [f"source:{s}" for s in sources],
    }


def convert(source_bytes, *, repository, commit, source_path):
    """Turn the bytes of the orchestrator tasks file into the text of a task file."""
    if not _FULL_COMMIT.fullmatch(commit or ""):
        _fail("arguments", "commit must be the full 40 hex digit commit id")
    try:
        items = _read_yaml(source_bytes.decode("utf-8"), "source")
    except TaskFormatError as error:
        raise OrchestratorImportError(str(error)) from error
    if not isinstance(items, list) or not items:
        _fail("source", "top level must be a list with at least one task")

    tasks = []
    seen = set()
    for index, item in enumerate(items):
        task = _convert_item(item, index)
        if task["id"] in seen:
            _fail(f"item {index}", f"duplicate id {task['id']!r}")
        seen.add(task["id"])
        tasks.append(task)

    doc = {
        "schema_version": 1,
        "family": FAMILY,
        "version": VERSION,
        "provenance": {
            "origin": "imported",
            "repository": repository,
            "commit": commit,
            "path": source_path,
            "note": (
                "Imported by scripts/import_orchestrator_tasks.py. The source file says its "
                "references were written from the committed source snapshots and were not "
                "reviewed line by line."
            ),
        },
        "tasks": tasks,
    }
    digest = hashlib.sha256(source_bytes).hexdigest()
    header = (
        f"# Imported from {repository} at commit {commit}, file {source_path}.\n"
        f"# Source sha256: {digest}\n"
        "# Written by scripts/import_orchestrator_tasks.py. Do not edit by hand.\n"
        "# A changed task means a new version file, not an edit here.\n"
    )
    body = yaml.safe_dump(
        doc,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=100,
    )
    text = header + body
    parse_task_file(text, source="import output")  # the output must load
    return text


def build_parser():
    parser = argparse.ArgumentParser(
        description="Import the orchestrator eval tasks into tasks/energy/v1.yaml.",
    )
    parser.add_argument("--source", required=True, help="path to the orchestrator tasks.yaml")
    parser.add_argument("--repository", required=True, help="owner/name of the source repository")
    parser.add_argument("--commit", required=True, help="full commit id the source was read at")
    parser.add_argument("--source-path", required=True, help="path of the file inside that repository")
    parser.add_argument("--out", required=True, help="task file to write or check")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with --out and write nothing")
    mode.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    return parser


def main(argv=None):
    """Exit codes: 0 done or up to date, 1 out of date (--check), 2 refused."""
    args = build_parser().parse_args(argv)
    try:
        text = convert(
            Path(args.source).read_bytes(),
            repository=args.repository,
            commit=args.commit,
            source_path=args.source_path,
        )
    except OrchestratorImportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else None
        if current == text:
            print(f"{out} is up to date")
            return 0
        print(f"{out} differs from a fresh import", file=sys.stderr)
        return 1
    if out.exists() and not args.force:
        print(f"error: {out} exists; use --force to overwrite", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {len(text.splitlines())} lines to {out}")
    return 0
