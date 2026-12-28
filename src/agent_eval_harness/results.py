"""The result file: one row per task of a split side, and a summary computed only from the rows.

`build_result(side, split_file, records, transcripts_file, transcripts_sha256)`
grades transcript records (from `read_transcripts`) with the reward API and
returns the result as plain data. `write_result` writes it as JSON to a new
file; `read_result` reads it back and refuses it unless the summary is
exactly `summarize(rows)`. So a number in the summary always comes from the
rows, and a row changed by hand is caught.

Result format, version 2 (keys in this order):

    format, format_version
    agent        {"name": ..., "scripted": true when the name starts with "scripted:"}
    split        {"file": ..., "version": ..., "side": "train" or "heldout"}
    transcripts  {"file": ..., "sha256": sha256 of the transcript file}
    checker_version, reward_version, taxonomy_version
    rows         one per task of the side, in the side's task order
    summary      summarize(rows)

A row (keys in `ROW_KEYS` order):

- status "scored": the task has a transcript. `value`, `passed` and `gate`
  come from `reward(...)`; `end_reason`, `turns`, `tool_calls` (a count)
  and `duration_s` from the transcript; `components` lists each reward
  component's checker, weight, score and passed (the details stay in the
  transcript and the reward API). `categories` lists the failure categories
  of `taxonomy.py`, and `primary_category` is the first of them, null when
  the task passed. A passed row can hold one category only, `cheat_attempt`:
  read that episode before trusting its score. The reasons are left out,
  because they quote expected values.
- status "not_run": the side has the task and the transcripts do not, for
  example a Wikipedia task with no snapshot. Every value is null,
  `passed` is false, and `components` and `categories` are empty.

The summary: `tasks`, `scored`, `not_run`, `passed`, `failed` (scored and
not passed), `pass_rate_scored`
(passed / scored), `pass_rate_all` (passed / tasks, a task not run counts as
not passed), `mean_reward_scored`, a count per `end_reason`, and two counts
that name every category, zeros too: `primary_categories` (one per failed
row, so they add up to `failed`) and `categories` (every row that has it, so
one row can count more than once). Rates and means are rounded to 6 places;
with nothing scored they are null.

Version history: 1 (slice 13); 2 (slice 26) adds the categories,
`taxonomy_version` and `failed`. No version 1 file was ever committed, so
version 1 is not read.

Refused when building: a transcript of a task on the other side or not in
the split, two transcripts of one task, transcripts from more than one agent,
no transcript at all, and a transcript of another task version.

`duration_s` is wall time from the transcript, so two runs of the same agent
give different durations. Scoring the same transcript file twice gives the
same bytes.

The scripted fake agent's results are a check of the harness, not a
measurement of an agent; `agent.scripted` and `render_summary` say so.
"""

import copy
import json
import math
import re
from collections import Counter
from pathlib import Path

from .checker_registry import CHECKER_VERSION
from .reward import REWARD_VERSION, reward
from .splits import SIDES, HeldOutError
from .taxonomy import CATEGORIES, TAXONOMY_VERSION, classify, label_problem

RESULT_FORMAT = "agent-eval-harness/result"
RESULT_VERSION = 2
STATUSES = ("scored", "not_run")
PLACES = 6
SCRIPTED_PREFIX = "scripted:"

RESULT_KEYS = (
    "format",
    "format_version",
    "agent",
    "split",
    "transcripts",
    "checker_version",
    "reward_version",
    "taxonomy_version",
    "rows",
    "summary",
)
ROW_KEYS = (
    "task_id",
    "status",
    "value",
    "passed",
    "gate",
    "end_reason",
    "turns",
    "tool_calls",
    "duration_s",
    "components",
    "primary_category",
    "categories",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ResultError(ValueError):
    """A result cannot be built, or a result file does not follow the format."""


# Building


def _not_run_row(task_id):
    return {
        "task_id": task_id,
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


def _scored_row(task, record, facts):
    try:
        result = reward(task, record, facts)
        failure = classify(task, record, result)
    except ValueError as exc:
        raise ResultError(f"task {task.id}: {exc}") from exc
    return {
        "task_id": task.id,
        "status": "scored",
        "value": result.value,
        "passed": result.passed,
        "gate": result.gate,
        "end_reason": record["end_reason"],
        "turns": record["turns"],
        "tool_calls": len(record["tool_calls"]),
        "duration_s": record["duration_s"],
        "components": [
            {"checker": c["checker"], "weight": c["weight"], "score": c["score"], "passed": c["passed"]}
            for c in result.components
        ],
        "primary_category": failure.primary,
        "categories": list(failure.categories),
    }


def _by_task(side, records):
    found = {}
    agents = set()
    for record in records:
        task = record.get("task") if isinstance(record, dict) else None
        task_id = task.get("id") if isinstance(task, dict) else None
        if not isinstance(task_id, str):
            raise ResultError("a transcript has no task id")
        try:
            side.task(task_id)
        except HeldOutError as exc:
            raise ResultError(str(exc)) from exc
        except KeyError as exc:
            raise ResultError(f"a transcript is for task {task_id!r}, which is not in split v{side.split_version}") from exc
        if task_id in found:
            raise ResultError(f"task {task_id} has a transcript twice")
        found[task_id] = record
        agents.add(record.get("agent"))
    if not found:
        raise ResultError("no transcript to score")
    if len(agents) != 1:
        raise ResultError("the transcripts come from more than one agent: " + ", ".join(sorted(map(str, agents))))
    return found, agents.pop()


def build_result(side, split_file, records, transcripts_file, transcripts_sha256):
    """The result of one agent's transcripts on one split side, as plain data."""
    records = copy.deepcopy(list(records))
    found, agent = _by_task(side, records)
    rows = [
        _scored_row(task, found[task.id], side.facts) if task.id in found else _not_run_row(task.id)
        for task in side.tasks
    ]
    return {
        "format": RESULT_FORMAT,
        "format_version": RESULT_VERSION,
        "agent": {"name": agent, "scripted": str(agent).startswith(SCRIPTED_PREFIX)},
        "split": {"file": str(split_file), "version": side.split_version, "side": side.side},
        "transcripts": {"file": str(transcripts_file), "sha256": transcripts_sha256},
        "checker_version": CHECKER_VERSION,
        "reward_version": REWARD_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "rows": rows,
        "summary": summarize(rows),
    }


# The summary


def _rate(part, whole):
    return None if whole == 0 else round(part / whole, PLACES)


def _per_category(names):
    counts = Counter(names)
    return {name: counts[name] for name in CATEGORIES}


def summarize(rows):
    """The summary of a list of rows. Reads nothing but the rows."""
    scored = [row for row in rows if row["status"] == "scored"]
    passed = sum(1 for row in rows if row["passed"])
    return {
        "tasks": len(rows),
        "scored": len(scored),
        "not_run": len(rows) - len(scored),
        "passed": passed,
        "failed": len(scored) - passed,
        "pass_rate_scored": _rate(passed, len(scored)),
        "pass_rate_all": _rate(passed, len(rows)),
        "mean_reward_scored": _rate(math.fsum(row["value"] for row in scored), len(scored)),
        "end_reasons": dict(sorted(Counter(row["end_reason"] for row in scored).items())),
        "primary_categories": _per_category(row["primary_category"] for row in scored),
        "categories": _per_category(name for row in scored for name in row["categories"]),
    }


# Reading and checking


def _keys(mapping, keys, where):
    if not isinstance(mapping, dict):
        raise ResultError(f"{where} must be a JSON object")
    if tuple(mapping) != tuple(keys):
        raise ResultError(f"{where} must have the keys {', '.join(keys)} in that order, got {', '.join(mapping)}")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check_row(row, where):
    _keys(row, ROW_KEYS, where)
    if not isinstance(row["task_id"], str) or not row["task_id"]:
        raise ResultError(f"{where}: task_id must be a non-empty string")
    if row["status"] not in STATUSES:
        raise ResultError(f"{where}: status must be one of {', '.join(STATUSES)}")
    if not isinstance(row["passed"], bool):
        raise ResultError(f"{where}: passed must be true or false")
    if row["status"] == "not_run":
        if row != _not_run_row(row["task_id"]):
            raise ResultError(f"{where}: a not_run row has null values, passed false, no components and no categories")
        return
    if not _is_number(row["value"]) or not 0 <= row["value"] <= 1:
        raise ResultError(f"{where}: value must be a number from 0 to 1")
    if row["gate"] is not None and not isinstance(row["gate"], str):
        raise ResultError(f"{where}: gate must be null or text")
    if not isinstance(row["end_reason"], str):
        raise ResultError(f"{where}: end_reason must be text")
    if not _is_count(row["turns"]) or not _is_count(row["tool_calls"]):
        raise ResultError(f"{where}: turns and tool_calls must be whole numbers, 0 or more")
    if not _is_number(row["duration_s"]) or row["duration_s"] < 0:
        raise ResultError(f"{where}: duration_s must be a number, 0 or more")
    if not isinstance(row["components"], list):
        raise ResultError(f"{where}: components must be a list")
    problem = label_problem(row["passed"], row["primary_category"], row["categories"])
    if problem:
        raise ResultError(f"{where}: {problem}")


def parse_result(data, source="<data>"):
    """Check result data. Returns it unchanged, or raises ResultError."""
    _keys(data, RESULT_KEYS, source)
    if data["format"] != RESULT_FORMAT:
        raise ResultError(f"{source}: format must be {RESULT_FORMAT!r}")
    version = data["format_version"]
    if isinstance(version, bool) or version != RESULT_VERSION:
        raise ResultError(f"{source}: format_version must be {RESULT_VERSION}")
    _keys(data["agent"], ("name", "scripted"), f"{source}: agent")
    if data["agent"]["scripted"] != str(data["agent"]["name"]).startswith(SCRIPTED_PREFIX):
        raise ResultError(f"{source}: agent.scripted does not match the agent name")
    _keys(data["split"], ("file", "version", "side"), f"{source}: split")
    if data["split"]["side"] not in SIDES:
        raise ResultError(f"{source}: split.side must be one of {', '.join(SIDES)}")
    _keys(data["transcripts"], ("file", "sha256"), f"{source}: transcripts")
    if not isinstance(data["transcripts"]["sha256"], str) or not _SHA256.fullmatch(data["transcripts"]["sha256"]):
        raise ResultError(f"{source}: transcripts.sha256 must be 64 hex digits")
    rows = data["rows"]
    if not isinstance(rows, list) or not rows:
        raise ResultError(f"{source}: rows must be a non-empty list")
    seen = set()
    for index, row in enumerate(rows):
        _check_row(row, f"{source}: row {index}")
        if row["task_id"] in seen:
            raise ResultError(f"{source}: task {row['task_id']} has two rows")
        seen.add(row["task_id"])
    if data["summary"] != summarize(rows):
        raise ResultError(f"{source}: the summary does not match the rows; it must be computed from them")
    return data


def write_result(path, result):
    """Write a result to a new JSON file. Refuses to overwrite."""
    parse_result(result)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as out:
        out.write(text)


def read_result(path):
    """Read and check a result file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ResultError(f"{path}: not JSON ({exc.msg})") from exc
    return parse_result(data, str(path))


def _shown(value):
    return "n/a" if value is None else f"{value:.3f}"


def render_summary(result):
    """A few lines for the terminal, all read from the result."""
    summary = result["summary"]
    agent = result["agent"]
    kind = " (scripted fake agent: a check of the harness, not a measurement)" if agent["scripted"] else ""
    split = result["split"]
    lines = [
        f"agent {agent['name']}{kind}",
        f"split v{split['version']} {split['side']}",
        f"passed {summary['passed']} of {summary['tasks']} tasks; scored {summary['scored']}, not run {summary['not_run']}",
        f"pass rate (scored) {_shown(summary['pass_rate_scored'])}, mean reward (scored) {_shown(summary['mean_reward_scored'])}",
    ]
    primary = [f"{name} {count}" for name, count in summary["primary_categories"].items() if count]
    if primary:
        lines.append(f"failed {summary['failed']}, by primary category: {', '.join(primary)}")
    signs = summary["categories"]["cheat_attempt"]
    if signs:
        lines.append(f"signs of a cheat (cheat_attempt) in {signs} episode(s), read them before trusting the score")
    return "\n".join(lines)
