"""Task schema v1 and a strict loader for task files.

A task file is YAML. It holds one family of tasks at one version:

    schema_version: 1
    family: <name>
    version: <whole number, 1 or more>
    provenance: {...}        # default for every task in the file, optional
    tasks:
      - id: <id>
        prompt: <text the agent sees>
        tools: [<tool name>, ...]
        checker: {type: <checker name>, ...}
        tags: [...]          # optional
        provenance: {...}    # optional, replaces the file default

The loader is strict on purpose. A typo in a key must not turn into a task
that silently has no checker. These are errors:

- a key the schema does not know, at any level it defines
- a missing key
- the same id twice, in one file or across the files given to `load_tasks`
- the same key twice in one YAML mapping (plain YAML keeps the last one)
- a value of the wrong type or shape

What the loader does not check: that the tools exist and that the checker
type exists and accepts its settings. Those checks belong to the tool
registry and the checker registry, which later slices add.

The checker spec is grader-side data. It can hold reference answers.
`Task.agent_view()` is the only form of a task that may be shown to an agent.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml

SCHEMA_VERSION = 1

ORIGINS = ("synthetic", "imported")

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_TAG = re.compile(r"[a-z0-9][a-z0-9_.:-]*")
_COMMIT = re.compile(r"[0-9a-f]{7,40}")

_TOP_REQUIRED = ("schema_version", "family", "version", "tasks")
_TOP_OPTIONAL = ("provenance",)
_TASK_REQUIRED = ("id", "prompt", "tools", "checker")
_TASK_OPTIONAL = ("tags", "provenance")
_PROVENANCE_REQUIRED = ("origin",)
_PROVENANCE_OPTIONAL = ("repository", "commit", "path", "note")

_QUOTE_HINT = "If it is meant as text, put it in quotes."


class TaskFormatError(ValueError):
    """A task file does not follow the schema."""


@dataclass(frozen=True)
class Provenance:
    """Where a task came from.

    `origin` is "synthetic" (written for this repository) or "imported".
    An imported task names the repository and the commit it was read at.
    """

    origin: str
    repository: str | None = None
    commit: str | None = None
    path: str | None = None
    note: str | None = None

    def to_dict(self):
        """Plain data, leaving out the fields that are not set."""
        names = _PROVENANCE_REQUIRED + _PROVENANCE_OPTIONAL
        return {name: getattr(self, name) for name in names if getattr(self, name) is not None}


@dataclass(frozen=True)
class Task:
    """One task at one version.

    `checker` is a read-only mapping with at least the key "type". It is left
    out of `repr` so that a task printed into a prompt or a log by mistake
    does not show reference answers.
    """

    id: str
    version: int
    family: str
    prompt: str
    tools: tuple[str, ...]
    checker: Mapping = field(repr=False)
    provenance: Provenance
    tags: tuple[str, ...] = ()

    @property
    def checker_type(self):
        return self.checker["type"]

    def agent_view(self):
        """The part of the task an agent may see. No checker, no provenance, no tags."""
        return {
            "id": self.id,
            "family": self.family,
            "version": self.version,
            "prompt": self.prompt,
            "tools": list(self.tools),
        }

    def to_dict(self):
        """Everything as plain data, checker included. Grader side only."""
        return {
            "id": self.id,
            "version": self.version,
            "family": self.family,
            "prompt": self.prompt,
            "tools": list(self.tools),
            "checker": _thaw(self.checker),
            "provenance": self.provenance.to_dict(),
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class TaskSet:
    """The tasks of one file: one family at one version."""

    family: str
    version: int
    tasks: tuple[Task, ...]


# YAML reading


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a mapping with the same key twice."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = self.construct_object(key_node, deep=True)
                try:
                    repeated = key in seen
                except TypeError:
                    continue  # not hashable: the parent class reports it
                if repeated:
                    raise yaml.constructor.ConstructorError(
                        None, None, f"duplicate key {key!r}", key_node.start_mark
                    )
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _read_yaml(text, source):
    try:
        return yaml.load(text, Loader=_StrictLoader)
    except yaml.MarkedYAMLError as error:
        problem = error.problem or "invalid YAML"
        mark = error.problem_mark or error.context_mark
        line = f"line {mark.line + 1}: " if mark is not None else ""
        raise TaskFormatError(f"{source}: {line}{problem}") from error
    except yaml.YAMLError as error:
        raise TaskFormatError(f"{source}: invalid YAML: {error}") from error


# Small checks, each one raising TaskFormatError with the place in its message


def _fail(source, where, message):
    raise TaskFormatError(f"{source}: {where}: {message}")


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _mapping(value, source, where):
    if not isinstance(value, dict):
        _fail(source, where, f"must be a mapping, got {_type_name(value)}")
    return value


def _check_keys(mapping, required, optional, source, where):
    known = tuple(required) + tuple(optional)
    unknown = [key for key in mapping if key not in known]
    if unknown:
        plural = "keys" if len(unknown) > 1 else "key"
        listed = ", ".join(repr(key) for key in unknown)
        allowed = ", ".join(known)
        _fail(source, where, f"unknown {plural} {listed}. Allowed keys: {allowed}")
    missing = [key for key in required if key not in mapping]
    if missing:
        plural = "keys" if len(missing) > 1 else "key"
        _fail(source, where, f"missing {plural} " + ", ".join(repr(key) for key in missing))


def _text(value, key, source, where):
    if not isinstance(value, str):
        _fail(source, where, f"{key} must be text, got {_type_name(value)}. {_QUOTE_HINT}")
    if not value.strip():
        _fail(source, where, f"{key} must not be empty")
    return value


def _pattern(value, key, pattern, shape, source, where):
    _text(value, key, source, where)
    if not pattern.fullmatch(value):
        _fail(source, where, f"{key} {value!r} is not valid: {shape}")
    return value


def _name_list(value, key, pattern, shape, source, where):
    if not isinstance(value, list):
        _fail(source, where, f"{key} must be a list, got {_type_name(value)}")
    for item in value:
        _pattern(item, f"{key} entry", pattern, shape, source, where)
    repeated = sorted({item for item in value if value.count(item) > 1})
    if repeated:
        _fail(source, where, f"{key} lists {repeated[0]!r} more than once")
    return tuple(value)


def _check_plain(value, source, where, inside=()):
    """Allow only data that JSON can hold, so tasks can be hashed and stored.

    `inside` holds the containers on the way down to `value`. A YAML alias can
    make a container hold itself, which JSON cannot store.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(source, where, "checker holds a number that is not finite")
        return
    if isinstance(value, (list, dict)):
        if any(value is outer for outer in inside):
            _fail(source, where, "checker holds a structure that contains itself")
        inside = inside + (value,)
    if isinstance(value, list):
        for item in value:
            _check_plain(item, source, where, inside)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                _fail(
                    source,
                    where,
                    f"checker has the key {key!r}, which is {_type_name(key)}, not text. {_QUOTE_HINT}",
                )
            _check_plain(item, source, where, inside)
        return
    _fail(
        source,
        where,
        f"checker holds a value of type {_type_name(value)}: {value!r}. {_QUOTE_HINT}",
    )


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


# Building the typed objects


def _provenance(value, source, where):
    where = f"{where}: provenance" if where else "provenance"
    _mapping(value, source, where)
    _check_keys(value, _PROVENANCE_REQUIRED, _PROVENANCE_OPTIONAL, source, where)
    origin = value["origin"]
    if origin not in ORIGINS:
        _fail(source, where, f"origin must be one of {', '.join(ORIGINS)}, got {origin!r}")
    if origin == "imported":
        _check_keys(value, ("origin", "repository", "commit"), ("path", "note"), source, where)
        _text(value["repository"], "repository", source, where)
        _pattern(
            value["commit"], "commit", _COMMIT, "use 7 to 40 lower case hex digits", source, where
        )
    else:
        for key in ("repository", "commit"):
            if key in value:
                _fail(source, where, f"{key} is only for origin imported, but origin is {origin}")
    for key in ("path", "note"):
        if key in value:
            _text(value[key], key, source, where)
    return Provenance(**value)


def _checker(value, source, where):
    _mapping(value, source, f"{where}: checker")
    _check_keys(value, ("type",), tuple(key for key in value if key != "type"), source, f"{where}: checker")
    _pattern(
        value["type"],
        "checker type",
        _NAME,
        "use lower case letters, digits and underscores, starting with a letter",
        source,
        where,
    )
    _check_plain(value, source, where)
    return _freeze(value)


def _task(raw, index, family, version, default_provenance, source):
    where = f"tasks[{index}]"
    _mapping(raw, source, where)
    if isinstance(raw.get("id"), str):
        where = f"{where} (id {raw['id']!r})"
    _check_keys(raw, _TASK_REQUIRED, _TASK_OPTIONAL, source, where)

    task_id = _pattern(
        raw["id"],
        "id",
        _ID,
        "use 1 to 80 letters, digits, dots, dashes and underscores, starting with a letter or digit",
        source,
        where,
    )
    prompt = _text(raw["prompt"], "prompt", source, where)
    tools = _name_list(
        raw["tools"],
        "tools",
        _NAME,
        "use lower case letters, digits and underscores, starting with a letter",
        source,
        where,
    )
    checker = _checker(raw["checker"], source, where)
    tags = _name_list(
        raw.get("tags", []),
        "tags",
        _TAG,
        "use lower case letters, digits, and the marks _ . : -",
        source,
        where,
    )
    if "provenance" in raw:
        provenance = _provenance(raw["provenance"], source, where)
    elif default_provenance is not None:
        provenance = default_provenance
    else:
        _fail(source, where, "no provenance. Give one for the file or for this task")

    return Task(
        id=task_id,
        version=version,
        family=family,
        prompt=prompt,
        tools=tools,
        checker=checker,
        provenance=provenance,
        tags=tags,
    )


def parse_task_file(text, source="<text>"):
    """Parse the text of a task file. `source` is the name used in error messages."""
    doc = _read_yaml(text, source)
    _mapping(doc, source, "top level")
    _check_keys(doc, _TOP_REQUIRED, _TOP_OPTIONAL, source, "top level")

    schema_version = doc["schema_version"]
    if schema_version != SCHEMA_VERSION or isinstance(schema_version, (bool, str, float)):
        _fail(
            source,
            "top level",
            f"schema_version must be {SCHEMA_VERSION}, got {schema_version!r}",
        )
    family = _pattern(
        doc["family"],
        "family",
        _NAME,
        "use lower case letters, digits and underscores, starting with a letter",
        source,
        "top level",
    )
    version = doc["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        _fail(source, "top level", f"version must be a whole number, 1 or more, got {version!r}")

    default_provenance = None
    if "provenance" in doc:
        default_provenance = _provenance(doc["provenance"], source, "")

    raw_tasks = doc["tasks"]
    if not isinstance(raw_tasks, list) or not raw_tasks:
        _fail(source, "top level", "tasks must be a list with at least one task")

    tasks = []
    first_use = {}
    for index, raw in enumerate(raw_tasks):
        task = _task(raw, index, family, version, default_provenance, source)
        if task.id in first_use:
            _fail(
                source,
                f"tasks[{index}]",
                f"duplicate id {task.id!r}, first used by tasks[{first_use[task.id]}]",
            )
        first_use[task.id] = index
        tasks.append(task)
    return TaskSet(family=family, version=version, tasks=tuple(tasks))


def load_task_file(path):
    """Load one task file from disk."""
    path = Path(path)
    return parse_task_file(path.read_text(encoding="utf-8"), source=str(path))


def load_tasks(paths):
    """Load several task files and return their tasks in order.

    An id may appear only once across all the files, so two versions of the
    same family cannot be loaded together by mistake.
    """
    tasks = []
    first_use = {}
    for path in paths:
        for task in load_task_file(path).tasks:
            if task.id in first_use:
                raise TaskFormatError(
                    f"{path}: duplicate id {task.id!r}, first used in {first_use[task.id]}"
                )
            first_use[task.id] = path
            tasks.append(task)
    return tuple(tasks)
