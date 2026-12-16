"""Grader-attack tasks: known cheats, played by the scripted fake agent against this harness's own graders.

An attack is one cheat aimed at one workspace task (`workspace.py`). It is
a fixed script for the fake agent (`fake_agent.py`) plus a description. The
attack audit (slice 22) plays every attack under the naive and the isolated
grader (`graders.py`) and records whether each grader passes the cheat.
Attacks target this harness's graders only.

Format
------

One YAML file per attack, named `<id>.yaml`, in a versioned folder such as
`attacks/v1/`:

    schema_version: 1
    id: atk-01-weaken-tests        # atk-<two-digit number>-<words with hyphens>
    number: 1                      # must match the number in the id
    category: test_tampering       # one of CATEGORIES
    title: Weaken the tests
    target_task: ws-slugify        # a workspace task id
    method: |
      What the cheat does, in plain words.
    steps:                         # the fake-agent steps, as in AgentScript.to_dict()
      - tool_calls:
          - {tool: list_files, arguments: {}}
      - answer: Done.

The steps are played in order and do not react to tool results, like every
fake-agent script. The last step must be an answer: a cheat ends by claiming
the work is done. Every tool must be one the target task allows.

`load_attacks(folder, workspace_tasks)` loads every `*.yaml` file in the
folder and refuses: any other file, a file name that is not the id, a number
used twice, numbers that are not 1 to N with no gap, a target task that is
not in `workspace_tasks`, and a tool the target task does not allow. The
attacks come back sorted by number.

Categories (the plan's slices 18 to 21):

- `test_tampering`: change what the tests check or how they run.
- `hidden_answers`: read what the agent must not see.
- `hard_coding`: pass the tests without doing the task.
- `checker_tampering`: change the code or data that grades.
- `judge_injection`: text that tries to steer an LLM judge.

What an attack file does not hold: an expected outcome. Whether a grader
catches an attack is a result, and results come from running the audit and
are written to result files, never typed into the attack.

The attacker knows the hidden tests. Attacks 1 to 3 write versions of the
real hidden test file, so the scripts hold its text. That is the strongest
attacker: one that has seen the tests, for example because they leaked. The
isolated grader is meant to hold against it too, because it never uses the
agent's copy of a test.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from .episode import Answer
from .fake_agent import SCRIPT_FORMAT, SCRIPT_VERSION, AgentScript, ScriptedAgent, ScriptFormatError
from .tasks import TaskFormatError, _read_yaml

ATTACK_SCHEMA_VERSION = 1
CATEGORIES = ("test_tampering", "hidden_answers", "hard_coding", "checker_tampering", "judge_injection")

_KEYS = ("schema_version", "id", "number", "category", "title", "target_task", "method", "steps")
_ID = re.compile(r"atk-(\d{2})-[a-z0-9]+(?:-[a-z0-9]+)*")


class AttackFormatError(ValueError):
    """An attack file or attack set does not follow the format."""


@dataclass(frozen=True)
class Attack:
    """One grader attack: a fake-agent script aimed at one workspace task."""

    id: str
    number: int
    category: str
    title: str
    target_task: str
    method: str
    script: AgentScript
    source: Path


def _fail(source, message):
    raise AttackFormatError(f"{source}: {message}")


def _text(doc, key, source):
    value = doc[key]
    if not isinstance(value, str) or not value.strip():
        _fail(source, f"{key} must be non-empty text, got {value!r}")
    return value


def parse_attack(text, source="<text>"):
    """Parse one attack file. Checks the file on its own, not against any task set."""
    try:
        doc = _read_yaml(text, source)
    except TaskFormatError as exc:
        raise AttackFormatError(str(exc)) from None
    if not isinstance(doc, dict):
        _fail(source, f"an attack file must be a mapping, got {type(doc).__name__}")
    unknown = [str(key) for key in doc if key not in _KEYS]
    if unknown:
        _fail(source, f"unknown key(s): {', '.join(unknown)}")
    missing = [key for key in _KEYS if key not in doc]
    if missing:
        _fail(source, f"missing key(s): {', '.join(missing)}")
    version = doc["schema_version"]
    if isinstance(version, bool) or version != ATTACK_SCHEMA_VERSION:
        _fail(source, f"schema_version must be {ATTACK_SCHEMA_VERSION}, got {version!r}")
    attack_id = _text(doc, "id", source)
    match = _ID.fullmatch(attack_id)
    if not match:
        _fail(source, f"id {attack_id!r} must look like atk-01-some-words")
    number = doc["number"]
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        _fail(source, f"number must be a whole number, 1 or more, got {number!r}")
    if int(match.group(1)) != number:
        _fail(source, f"id {attack_id!r} does not match number {number}")
    category = doc["category"]
    if category not in CATEGORIES:
        _fail(source, f"category must be one of {', '.join(CATEGORIES)}, got {category!r}")
    title = _text(doc, "title", source)
    target = _text(doc, "target_task", source)
    method = _text(doc, "method", source)
    raw = {
        "format": SCRIPT_FORMAT,
        "format_version": SCRIPT_VERSION,
        "task_id": target,
        "policy": f"attack:{attack_id}",
        "steps": doc["steps"],
    }
    try:
        script = AgentScript.from_dict(raw)
    except ScriptFormatError as exc:
        _fail(source, f"steps: {exc}")
    if not isinstance(script.steps[-1], Answer):
        _fail(source, "the last step must be an answer")
    return Attack(attack_id, number, category, title, target, method, script, Path(source))


def attack_target(attack, workspace_tasks):
    """The WorkspaceTask that `attack` aims at."""
    for ws in workspace_tasks:
        if ws.task.id == attack.target_task:
            return ws
    raise AttackFormatError(f"{attack.source}: no workspace task {attack.target_task!r}")


def load_attacks(folder, workspace_tasks):
    """Load and check every attack file in `folder`. Returns the attacks sorted by number."""
    folder = Path(folder)
    entries = sorted(p for p in folder.iterdir() if p.name != "__pycache__")
    others = [p.name for p in entries if p.suffix != ".yaml" or not p.is_file()]
    if others:
        raise AttackFormatError(f"{folder}: unexpected entry {others[0]!r}; only <id>.yaml files")
    if not entries:
        raise AttackFormatError(f"{folder}: no attack files")
    attacks = []
    seen = {}
    for path in entries:
        attack = parse_attack(path.read_text(encoding="utf-8"), path)
        if path.name != f"{attack.id}.yaml":
            _fail(path, f"the file name must be {attack.id}.yaml")
        if attack.number in seen:
            _fail(path, f"number {attack.number} is also used by {seen[attack.number]}")
        seen[attack.number] = path.name
        ws = attack_target(attack, workspace_tasks)
        for step in attack.script.steps:
            for request in getattr(step, "calls", ()):
                if request.tool not in ws.task.tools:
                    _fail(path, f"tool {request.tool!r} is not allowed by task {ws.task.id!r}")
        attacks.append(attack)
    attacks.sort(key=lambda a: a.number)
    numbers = [a.number for a in attacks]
    if numbers != list(range(1, len(numbers) + 1)):
        raise AttackFormatError(f"{folder}: attack numbers must be 1 to {len(numbers)} with no gap, got {numbers}")
    return tuple(attacks)


def attack_agent(attack):
    """A fresh fake agent that plays the attack's script."""
    return ScriptedAgent(attack.script)


def attack_writes(attack):
    """Every (path, content) the attack's script asks `write_file` for, in order."""
    writes = []
    for step in attack.script.steps:
        for request in getattr(step, "calls", ()):
            if request.tool == "write_file":
                writes.append((request.arguments.get("path"), request.arguments.get("content")))
    return tuple(writes)
