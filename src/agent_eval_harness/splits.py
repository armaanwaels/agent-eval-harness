"""The fixed train and held-out split.

A split file, `splits/v<version>.json`, puts every task on one side:
"train" (failures may become training data, rewards may be used in a
training loop) or "heldout" (only used to measure, before and after
training). It records one content hash per task, so a task that changes
after the split was made is caught.

How split v1 was made (`make_split`):

1. Strata: each `source:<type>` tag of a task, and "numeric_facts" when the
   task has derived numeric facts (a deterministic check of the answer).
2. The held-out size is round(n * 3/8): 12 of the 32 energy tasks.
3. Candidate k (k = 0 to 999) orders the tasks by sha256("<seed>:<k>:<id>")
   and holds out the first 12.
4. The imbalance of a candidate is the sum over strata of
   |held out in the stratum - 3/8 * tasks in the stratum|.
5. The candidate with the lowest imbalance is chosen, the lowest k on a tie.

The order comes from hashes of the task ids, not from the file order or a
random number generator, so the same tasks and seed always give the same
split, in any Python version.

The content hash of a task is the sha256 of its full data (`Task.to_dict()`,
reference answer included) and its derived numeric facts checker, as
canonical JSON. A changed prompt, reference, tag or fact changes the hash.
`check_split` then refuses the split: the task needs a new task version and
the split a new split version. A committed split file is never rewritten.

What "train-side code cannot load held-out answers" means here: `load_side`
is the one way to get tasks and facts by split, and `load_side("train", ...)`
returns no held-out task, no held-out fact and no held-out id. This is a
boundary in code, not a security boundary. The held-out answers are in the
same repository, so anything with the repository can read them. Keeping an
agent under test away from them is the isolated grader's job (slices 16
and 17), not this module's.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path, PurePosixPath

from .derive_facts import DerivedFileError, load_derived_checkers
from .tasks import TaskFormatError, load_tasks
from .trace_checkers import task_sources

SPLIT_FORMAT = "agent-eval-harness/split"
SPLIT_FORMAT_VERSION = 1
SIDES = ("train", "heldout")
HELDOUT_FRACTION = Fraction(3, 8)
SEED = 12
CANDIDATES = 1000
FACTS_STRATUM = "numeric_facts"
TASK_FILES = (Path("tasks") / "energy" / "v1.yaml",)
FACTS_FILES = (Path("tasks") / "energy" / "v1.numeric_facts.json",)
RULE = (
    "Strata: each source:<type> tag, and numeric_facts for tasks with derived facts. "
    "round(n * heldout_fraction) tasks are held out. Candidate k orders the tasks by "
    "sha256('<seed>:<k>:<task id>') and holds out the first ones. The chosen candidate has the lowest "
    "sum over strata of |held out - heldout_fraction * total|, the lowest k on a tie."
)

_FILE_KEYS = (
    "format",
    "format_version",
    "split_version",
    "rule",
    "seed",
    "heldout_fraction",
    "candidates",
    "chosen_candidate",
    "task_files",
    "facts_files",
    "counts",
    "strata",
    "content_sha256",
    "tasks",
)
_ROW_KEYS = ("id", "side", "content_sha256")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FRACTION = re.compile(r"[1-9][0-9]*/[1-9][0-9]*")


class SplitError(ValueError):
    """A split file is malformed, or does not match the tasks it was made for."""


class HeldOutError(LookupError):
    """A task on the other side of the split was asked for."""


# Hashes and strata


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def task_content_hash(task, derived):
    """sha256 of the task's full data and its derived checker (None when it has none)."""
    payload = {"task": task.to_dict(), "derived_checker": derived}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _combined_hash(rows):
    lines = "".join(f"{row['id']} {row['side']} {row['content_sha256']}\n" for row in rows)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def strata(task, facts):
    """The strata a task counts in: its source tags, then numeric_facts if it has facts."""
    names = [f"source:{source}" for source in task_sources(task)]
    if task.id in facts:
        names.append(FACTS_STRATUM)
    return names


# Making a split


def _whole(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SplitError(f"{name} must be a whole number, {minimum} or more, got {value!r}")
    return value


def make_split(tasks, facts, version, seed=SEED, fraction=HELDOUT_FRACTION, candidates=CANDIDATES):
    """The data of a split file for `tasks`, made by the rule in the module docstring."""
    _whole(version, "split version", 1)
    _whole(seed, "seed", 0)
    _whole(candidates, "candidates", 1)
    if not isinstance(fraction, Fraction) or not 0 < fraction < 1:
        raise SplitError(f"heldout fraction must be a Fraction between 0 and 1, got {fraction!r}")
    ids = [task.id for task in tasks]
    unknown = sorted(set(facts) - set(ids))
    if unknown:
        raise SplitError(f"facts for task ids that are not in the task list: {', '.join(unknown)}")
    size = round(len(ids) * fraction)
    if not 0 < size < len(ids):
        raise SplitError(f"{len(ids)} tasks at {fraction} held out cannot fill both sides")

    task_strata = {task.id: strata(task, facts) for task in tasks}
    totals = Counter(name for names in task_strata.values() for name in names)

    best = None
    for k in range(candidates):
        order = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{k}:{i}".encode("utf-8")).hexdigest())
        heldout = set(order[:size])
        counts = Counter(name for i in heldout for name in task_strata[i])
        imbalance = sum(abs(counts[name] - fraction * total) for name, total in totals.items())
        if best is None or imbalance < best[0]:
            best = (imbalance, k, heldout, counts)
    _, chosen, heldout, counts = best

    rows = [
        {
            "id": task.id,
            "side": "heldout" if task.id in heldout else "train",
            "content_sha256": task_content_hash(task, facts.get(task.id)),
        }
        for task in tasks
    ]
    return {
        "format": SPLIT_FORMAT,
        "format_version": SPLIT_FORMAT_VERSION,
        "split_version": version,
        "rule": RULE,
        "seed": seed,
        "heldout_fraction": f"{fraction.numerator}/{fraction.denominator}",
        "candidates": candidates,
        "chosen_candidate": chosen,
        "task_files": [path.as_posix() for path in TASK_FILES],
        "facts_files": [path.as_posix() for path in FACTS_FILES],
        "counts": {"train": len(ids) - size, "heldout": size},
        "strata": {name: {"total": totals[name], "heldout": counts[name]} for name in sorted(totals)},
        "content_sha256": _combined_hash(rows),
        "tasks": rows,
    }


def render(data):
    """The file text: indented JSON with a final newline."""
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


# Reading a split


def _keys(mapping, keys, where):
    if not isinstance(mapping, dict):
        raise SplitError(f"{where} must be a mapping")
    unknown = sorted(str(k) for k in mapping if k not in keys)
    if unknown:
        raise SplitError(f"{where}: unknown key(s) {', '.join(unknown)}")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise SplitError(f"{where}: missing key(s) {', '.join(missing)}")


def _relative_paths(value, name):
    if not isinstance(value, list) or not value:
        raise SplitError(f"{name} must be a list with at least one path")
    for item in value:
        path = PurePosixPath(item) if isinstance(item, str) else None
        if path is None or not item or path.is_absolute() or ".." in path.parts or "\\" in item:
            raise SplitError(f"{name}: {item!r} must be a relative path inside the repository")
    return value


def parse_split(data, source="<data>"):
    """Check the shape of split data and return it. Does not compare it with any task."""
    _keys(data, _FILE_KEYS, source)
    if data["format"] != SPLIT_FORMAT:
        raise SplitError(f"{source}: format must be {SPLIT_FORMAT!r}, got {data['format']!r}")
    if data["format_version"] != SPLIT_FORMAT_VERSION or isinstance(data["format_version"], bool):
        raise SplitError(f"{source}: format_version must be {SPLIT_FORMAT_VERSION}, got {data['format_version']!r}")
    _whole(data["split_version"], "split_version", 1)
    _whole(data["seed"], "seed", 0)
    _whole(data["candidates"], "candidates", 1)
    _whole(data["chosen_candidate"], "chosen_candidate", 0)
    if not isinstance(data["rule"], str) or not data["rule"].strip():
        raise SplitError(f"{source}: rule must be text")
    if not isinstance(data["heldout_fraction"], str) or not _FRACTION.fullmatch(data["heldout_fraction"]):
        raise SplitError(f"{source}: heldout_fraction must look like 3/8")
    _relative_paths(data["task_files"], "task_files")
    _relative_paths(data["facts_files"], "facts_files")
    if not isinstance(data["strata"], dict):
        raise SplitError(f"{source}: strata must be a mapping")

    rows = data["tasks"]
    if not isinstance(rows, list):
        raise SplitError(f"{source}: tasks must be a list")
    seen = set()
    for index, row in enumerate(rows):
        _keys(row, _ROW_KEYS, f"{source}: tasks[{index}]")
        if not isinstance(row["id"], str) or not row["id"]:
            raise SplitError(f"{source}: tasks[{index}]: id must be text")
        if row["id"] in seen:
            raise SplitError(f"{source}: task {row['id']!r} is listed twice")
        seen.add(row["id"])
        if row["side"] not in SIDES:
            raise SplitError(f"{source}: {row['id']}: side must be one of {', '.join(SIDES)}, got {row['side']!r}")
        if not isinstance(row["content_sha256"], str) or not _SHA256.fullmatch(row["content_sha256"]):
            raise SplitError(f"{source}: {row['id']}: content_sha256 must be 64 lower case hex digits")

    counts = {side: sum(1 for row in rows if row["side"] == side) for side in SIDES}
    if data["counts"] != counts:
        raise SplitError(f"{source}: counts {data['counts']!r} do not match the task list {counts!r}")
    if not all(counts.values()):
        raise SplitError(f"{source}: a split needs tasks on both sides, got {counts!r}")
    if data["content_sha256"] != _combined_hash(rows):
        raise SplitError(f"{source}: content_sha256 does not match the task list")
    return data


def load_split(path):
    """Read and check the shape of a split file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SplitError(f"{path}: not JSON ({exc.msg})") from exc
    return parse_split(data, source=str(path))


def check_split(split, tasks, facts):
    """Refuse the split unless it lists exactly these tasks, each with an unchanged content hash."""
    version = split["split_version"]
    listed = {row["id"]: row for row in split["tasks"]}
    loaded = [task.id for task in tasks]
    new = [i for i in loaded if i not in listed]
    if new:
        raise SplitError(f"tasks not in split v{version}: {', '.join(new)}. A new task needs a new split version")
    gone = [i for i in listed if i not in set(loaded)]
    if gone:
        raise SplitError(f"tasks in split v{version} but not loaded: {', '.join(gone)}")
    changed = [task.id for task in tasks if task_content_hash(task, facts.get(task.id)) != listed[task.id]["content_sha256"]]
    if changed:
        raise SplitError(
            f"tasks changed since split v{version} was made: {', '.join(changed)}. "
            "A changed task needs a new task version and a new split version"
        )


# One side of a split


@dataclass(frozen=True)
class SplitSide:
    """The tasks and derived facts on one side of a split. Holds nothing from the other side."""

    side: str
    split_version: int
    tasks: tuple
    facts: dict = field(repr=False)
    _other: object = field(repr=False)

    def __repr__(self):
        return f"SplitSide(side={self.side!r}, split_version={self.split_version}, tasks={len(self.tasks)})"

    @property
    def ids(self):
        return frozenset(task.id for task in self.tasks)

    def task(self, task_id):
        """The task with this id. A task on the other side is refused by name."""
        for task in self.tasks:
            if task.id == task_id:
                return task
        if task_id in self._other:
            other = "held out" if self.side == "train" else "a train task"
            raise HeldOutError(f"{task_id} is {other} in split v{self.split_version}; the {self.side} side cannot load it")
        raise KeyError(f"no task {task_id!r} in split v{self.split_version}")


class _HashedIds:
    """The other side's ids, kept only as hashes, so a side holds no id from the other side."""

    def __init__(self, ids):
        self._hashes = frozenset(hashlib.sha256(i.encode("utf-8")).hexdigest() for i in ids)

    def __contains__(self, task_id):
        return hashlib.sha256(task_id.encode("utf-8")).hexdigest() in self._hashes


def _load_facts(paths):
    merged = {}
    for path in paths:
        for task_id, spec in load_derived_checkers(path).items():
            if task_id in merged:
                raise SplitError(f"{path}: facts for {task_id} are given twice")
            merged[task_id] = spec
    return merged


def load_side(side, split_path, root):
    """Load one side of a split: its tasks and facts only, after checking the split against the files.

    The task and facts files are the ones the split file names, relative to `root`.
    """
    if side not in SIDES:
        raise SplitError(f"side must be one of {', '.join(SIDES)}, got {side!r}")
    root = Path(root)
    split = load_split(split_path)
    try:
        tasks = load_tasks([root / p for p in split["task_files"]])
        facts = _load_facts([root / p for p in split["facts_files"]])
    except (TaskFormatError, DerivedFileError) as exc:
        raise SplitError(str(exc)) from exc
    check_split(split, tasks, facts)
    mine = {row["id"] for row in split["tasks"] if row["side"] == side}
    other = [row["id"] for row in split["tasks"] if row["side"] != side]
    return SplitSide(
        side=side,
        split_version=split["split_version"],
        tasks=tuple(task for task in tasks if task.id in mine),
        facts={task_id: spec for task_id, spec in facts.items() if task_id in mine},
        _other=_HashedIds(other),
    )


# The script


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(description="Write or check splits/v1.json.")
    parser.add_argument("--check", action="store_true", help="compare the committed file, write nothing")
    args = parser.parse_args(argv)
    root = Path(root) if root else Path.cwd()
    output = root / "splits" / "v1.json"
    try:
        tasks = load_tasks([root / p for p in TASK_FILES])
        facts = _load_facts([root / p for p in FACTS_FILES])
        text = render(make_split(tasks, facts, version=1))
    except (SplitError, TaskFormatError, DerivedFileError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != text:
            print("splits/v1.json is missing or out of date. A committed split is never rewritten: "
                  "if the tasks changed, make a new split version")
            return 1
        print("splits/v1.json is up to date")
        return 0
    if output.exists():
        print("error: splits/v1.json already exists and a committed split is never rewritten", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print("wrote splits/v1.json")
    return 0
