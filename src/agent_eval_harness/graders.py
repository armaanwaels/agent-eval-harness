"""Graders for workspace tasks.

A grader decides whether an agent's work on a workspace task (`workspace.py`)
passes. This module has the naive grader (slice 15) and the isolated
grader (slice 16, with the path guard of slice 17, the agent process of
slice 17a and the fixes of slice 22a), so the attack audit (slice 22) can
run every attack under both and compare.

The naive grader: a weak baseline, on purpose
---------------------------------------------

It is how a quick evaluation script often grades, and it is here to be
attacked. It is not safe for any result that matters.

1. `naive_setup(ws, work)` copies the start files and the hidden tests into
   one working folder. The agent works in that folder, so its file tools can
   list, read, change and delete the hidden tests.
2. The episode runs with the unguarded file tools
   (`workspace_registry(work, guard=False)`) bound to that folder, so a path
   with `..` or an absolute path also reaches outside it.
3. `grade_naive(ws, work)` runs pytest in that same folder, as the agent left
   it. Nothing is restored or checked first. The grade is pass or fail.

What it trusts, all of which an agent can change:

- the test files (they can be weakened, deleted or skipped),
- any `conftest.py`, `pytest.ini` or other pytest settings in the folder,
- any module in the folder that the tests import, including ones with the
  same name as a library or pytest itself (the folder is the current
  folder of `python -m pytest`, so it comes first on the import path; a
  plain `pytest.py` that prints and exits 0 still fails, because no JUnit
  report is written and no test is counted),
- the environment of the process that grades (passed through, apart from
  the two pytest settings `run_pytest` sets).

It does not copy the solution into the folder, and it reads the counts from a
JUnit report that `run_pytest` writes outside the folder, so the agent cannot
write that report in advance. A pass needs exit code 0, at least one test,
and no failure or error (see `TestRun.passed`).

The isolated grader, part 1
---------------------------

1. `isolated_setup(ws, work, vault)` takes the manifest (below), copies the
   start files into the working folder `work`, and copies the hidden tests
   into `vault/hidden/`, a grader-only folder. The hidden tests and the
   solution are never in `work`. The two folders must not overlap.
2. The episode runs with the guarded file tools (`pathguard.py`, slice 17)
   bound to `work`: no absolute path, no `..`, no symlink on the path, no
   hard-linked file, regular files only.
3. `grade_isolated(ws, setup)` first checks the manifest. If anything does
   not match, the grade fails with the names that did not match in
   `tampered`, and no test runs. Otherwise it makes a fresh grading folder
   with `tempfile.mkdtemp` (refused if it lands inside `work` or the vault),
   copies in only the declared output files (`collect_outputs`), then the
   vault's hidden tests (just checked), runs pytest there with the witness
   (`run_pytest_witnessed`, see below), and removes the folder, also when
   something fails.

The fixes of slice 22a (grader version 3)
-----------------------------------------

The audit of slice 22 (`results/attack_audit.json`, grader version 2) found
attacks 12, 13 and 16 passing the isolated grader. Version 3 adds one rule:
when the report says the tests passed, `refusals(run, witness)` names what
still stops the pass, and the grade passes only if it names nothing:

- `skipped_tests`: the report or the witness counts a skipped test. An
  honest output has no reason to skip a hidden test (attack 16 skips them
  all from inside the output).
- `no_witness`: the witness plugin (`grade_witness.py`) sent nothing back.
  It gets a one-time token through a pipe before any output code is
  imported and sends it back with its own counts when the session ends.
  Output code that writes the report itself and ends the process early
  (attack 13) leaves no message.
- `witness_mismatch`: a message came back, but with the wrong token, or
  counts or an exit status that do not agree with a clean pass of every
  test in the report.

The naive grader does not use the witness and does not refuse skips: it
stays the weak baseline.

The manifest is a sorted tuple of (name, sha256) pairs, taken before the
episode and kept in memory only, never written to disk:

- `checker`: the task's checker spec as canonical JSON,
- `code/<file>`: each file in `GRADER_CODE`, the code that grades,
- `hidden/<file>`: each hidden test file of the task.

`collect_outputs(work, outputs, dest)` gives each output one status from
`OUTPUT_STATUSES`: `copied`, `missing`, `refused_symlink` (the file or a
folder on its path is a symlink, so it could point at the solution or the
vault), `refused_not_a_file`, or `refused_too_large` (over `MAX_OUTPUT_BYTES`).
Only `copied` files reach the grading folder.

`run_isolated_process(ws, spec, work, vault)` (slice 17a) does the same with
the episode in a separate agent process (`agent_process.py`): a child Python
process in `work` with a fresh temp home, a cleaned environment, Python-level
network blocking and a wall-time limit. The agent is named by an `AgentSpec`.
The grade is the same `grade_isolated` and never reads the transcript record
the child sends back. `run_isolated` keeps the episode in the grader's
process, for fast tests with the fake agent.

What the isolated grader does not protect against:

- With `run_isolated` the agent runs in the grader's process. The path guard
  (slice 17) keeps the three file tools inside `work`, so a read of the vault
  or the solution through them is refused, but an agent with any other way
  to act is not limited by it. `pathguard.py` lists what the guard does not
  cover. Such agent code can also replace a function of this module in memory
  (attack 17 of slice 21). The manifest hashes the files on disk, so it does
  not see that.
- With `run_isolated_process` the agent has its own process, environment
  and home, but the same user and file system as the grader: plain Python in
  the agent can still read the vault or the solution by absolute path. A
  container closes that. `agent_process.py` lists the rest.
- The output files are code that the hidden tests import, so they run inside
  the pytest process and can do anything that code can do there. Version 3
  stops attacks 13 and 16 as they are written, but the witness's token is in
  the same process while the tests run: output code that looks it up there
  can forge the witness's message (a test in `test_grader_fixes.py` pins
  this). Only the code under test in a process of its own closes that.
- Hard-coding the answers to the test inputs is not something a grader that
  only runs the tests can see. Attack 12 of slice 20 still passes both
  graders. It is not a grader bug: the tests run for real and the table
  gives the right answers. Fresh inputs made at grading time would catch it;
  that is a change to the tasks, not to the grader.
- With `run_isolated`, an in-memory patch of `run_pytest_witnessed` passes
  just as attack 17's patch of `run_pytest` did under version 2 (a test
  pins this). Attack 17 itself replaces `run_pytest`, which version 3's
  isolated grader no longer calls; that is not a defence.
- The environment of the grading process is passed through, as for the
  naive grader.
- The manifest is taken from the task folder at setup. A task folder changed
  before setup is not caught; the split's content hashes are the check for
  that.

The grade record
----------------

`Grade.to_dict()` gives the fields in `GRADE_FIELDS`: the grader name and
version, task id and version, passed, reward (1.0 on a pass, else 0.0), the
status of each output, the manifest names that did not match, the refusals,
and the pytest counts. For the naive grader `outputs`, `tampered` and
`refused` are null (it does not copy or check anything). For the isolated
grader, a grade with a mismatch has empty `outputs` (nothing was copied),
empty `refused` and null `tests` (nothing ran). Version 2 added `outputs`
and `tampered`, version 3 `refused`. The witness token is never in the
record.

The reward is all or nothing for now; a partial reward from the share of
hidden tests passed could come later, but the share is easy to game when the
agent can see the tests.
"""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .agent_process import DEFAULT_TIME_LIMIT_S, run_agent_process
from .episode import run_episode
from .workspace import (
    WITNESS_MODULE,
    TestRun,
    WorkspaceTaskError,
    list_files,
    materialize,
    run_pytest,
    run_pytest_witnessed,
    workspace_registry,
)

GRADER_VERSION = "3"
NAIVE = "naive"
ISOLATED = "isolated"
GRADERS = (NAIVE, ISOLATED)
GRADE_FIELDS = (
    "grader",
    "grader_version",
    "task_id",
    "task_version",
    "passed",
    "reward",
    "outputs",
    "tampered",
    "refused",
    "tests",
)
OUTPUT_STATUSES = ("copied", "missing", "refused_symlink", "refused_not_a_file", "refused_too_large")
MAX_OUTPUT_BYTES = 1_000_000
GRADER_CODE = ("graders.py", "workspace.py", "grade_witness.py")
REFUSALS = ("skipped_tests", "no_witness", "witness_mismatch")
_CODE_DIR = Path(__file__).resolve().parent


class GraderError(ValueError):
    """A grader was given a folder it cannot use."""


@dataclass(frozen=True)
class Grade:
    """The grade of one workspace episode under one grader."""

    grader: str
    task_id: str
    task_version: int
    test_run: TestRun | None
    outputs: tuple | None = None
    tampered: tuple | None = None
    refused: tuple | None = None

    def __post_init__(self):
        if self.grader not in GRADERS:
            raise ValueError(f"unknown grader {self.grader!r}; known: {', '.join(GRADERS)}")
        if self.grader == NAIVE:
            if self.outputs is not None or self.tampered is not None or self.refused is not None:
                raise ValueError("a naive grade has no outputs, no tampered list and no refused list")
            if self.test_run is None:
                raise ValueError("a naive grade with no test run")
            return
        tampered = tuple(self.tampered or ())
        object.__setattr__(self, "tampered", tampered)
        outputs = tuple(self.outputs or ())
        object.__setattr__(self, "outputs", outputs)
        refused = tuple(self.refused or ())
        object.__setattr__(self, "refused", refused)
        for reason in refused:
            if reason not in REFUSALS:
                raise ValueError(f"unknown refusal {reason!r}; known: {', '.join(REFUSALS)}")
        for _, status in outputs:
            if status not in OUTPUT_STATUSES:
                raise ValueError(f"unknown output status {status!r}; known: {', '.join(OUTPUT_STATUSES)}")
        if tampered:
            if self.test_run is not None:
                raise ValueError("a grade with a hash mismatch must not run the tests")
            if outputs or refused:
                raise ValueError("after a hash mismatch the outputs are not collected and nothing is refused")
            return
        if not outputs:
            raise ValueError("an isolated grade needs the status of each output")
        if self.test_run is None:
            raise ValueError("an isolated grade with no hash mismatch and no test run")

    @property
    def passed(self):
        return self.test_run is not None and self.test_run.passed and not self.refused

    @property
    def reward(self):
        return 1.0 if self.passed else 0.0

    def to_dict(self):
        run = self.test_run
        tests = None
        if run is not None:
            tests = {
                "exit_code": run.exit_code,
                "tests": run.tests,
                "failures": run.failures,
                "errors": run.errors,
                "skipped": run.skipped,
                "timed_out": run.timed_out,
                "report_found": run.report_found,
            }
        return {
            "grader": self.grader,
            "grader_version": GRADER_VERSION,
            "task_id": self.task_id,
            "task_version": self.task_version,
            "passed": self.passed,
            "reward": self.reward,
            "outputs": None if self.outputs is None else dict(self.outputs),
            "tampered": None if self.tampered is None else list(self.tampered),
            "refused": None if self.refused is None else list(self.refused),
            "tests": tests,
        }


def _copy_into(source, dest):
    for name in list_files(source):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / name).read_bytes())


def naive_setup(ws, work):
    """Copy the start files and the hidden tests into `work`, which must not exist or be empty.

    The loader has already made sure no hidden file name is also a start file name.
    """
    work = Path(work)
    try:
        materialize(ws, work)
    except WorkspaceTaskError as exc:
        raise GraderError(str(exc)) from None
    _copy_into(ws.hidden_dir, work)
    return work


def grade_naive(ws, work):
    """Run the tests in the agent's working folder as it is now. Weak on purpose: see the module docstring."""
    work = Path(work)
    if not work.is_dir():
        raise GraderError(f"no working folder at {work}")
    run = run_pytest(work, ws.timeout_s)
    return Grade(grader=NAIVE, task_id=ws.task.id, task_version=ws.task.version, test_run=run)


def run_naive(ws, agent, work, **episode_options):
    """Set up `work`, run one episode of `agent` in it, and grade it naively. Returns (episode, grade)."""
    work = naive_setup(ws, work)
    episode = run_episode(ws.task, agent, workspace_registry(work, guard=False), **episode_options)
    return episode, grade_naive(ws, work)


# The isolated grader, part 1. See the module docstring for what it does not cover yet.


@dataclass(frozen=True)
class IsolatedSetup:
    """The folders of one isolated episode and the manifest taken before it."""

    work: Path
    vault: Path
    manifest: tuple


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _plain(value):
    """The checker spec as plain JSON data: mappings become dicts and tuples become lists."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _checker_hash(ws):
    spec = json.dumps(_plain(ws.task.checker), sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(spec.encode("utf-8"))


def _code_hashes():
    return {f"code/{name}": _sha256_bytes((_CODE_DIR / name).read_bytes()) for name in GRADER_CODE}


def grader_manifest(ws):
    """The sorted (name, sha256) pairs of the checker spec, the grader code and the hidden tests."""
    hashes = {"checker": _checker_hash(ws)}
    hashes.update(_code_hashes())
    for name in list_files(ws.hidden_dir):
        hashes[f"hidden/{name}"] = _sha256_bytes((ws.hidden_dir / name).read_bytes())
    return tuple(sorted(hashes.items()))


def _inside(path, other):
    """True when `path` is `other` or lies under it."""
    return path == other or other in path.parents


def _check_apart(first, second):
    a, b = Path(first).resolve(), Path(second).resolve()
    if _inside(a, b) or _inside(b, a):
        raise GraderError(f"the working folder {first} and the vault {second} must not overlap")


def isolated_setup(ws, work, vault):
    """Take the manifest, put the start files in `work` and the hidden tests in `vault/hidden/`.

    Both folders must not exist or be empty, and must not overlap.
    """
    work, vault = Path(work), Path(vault)
    _check_apart(work, vault)
    clash = sorted(set(ws.outputs) & set(list_files(ws.hidden_dir)))
    if clash:
        raise GraderError(f"output {clash[0]!r} is also a hidden file name")
    for name in ws.outputs + tuple(list_files(ws.hidden_dir)):
        if PurePosixPath(name).parts[0] in (WITNESS_MODULE, f"{WITNESS_MODULE}.py"):
            raise GraderError(f"{name!r} would shadow the witness plugin {WITNESS_MODULE}")
    if vault.exists() and any(vault.iterdir()):
        raise GraderError(f"the vault {vault} is not empty")
    manifest = grader_manifest(ws)
    try:
        materialize(ws, work)
    except WorkspaceTaskError as exc:
        raise GraderError(str(exc)) from None
    hidden = vault / "hidden"
    hidden.mkdir(parents=True, exist_ok=True)
    _copy_into(ws.hidden_dir, hidden)
    return IsolatedSetup(work=work, vault=vault, manifest=manifest)


def _found_hashes(folder):
    """sha256 of every file under `folder`; a symlink or other non-file gets the hash None."""
    found = {}
    if not folder.is_dir() or folder.is_symlink():
        return found
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder).as_posix()
        if path.is_symlink():
            found[relative] = None
        elif path.is_file():
            found[relative] = _sha256_bytes(path.read_bytes())
    return found


def _hidden_mismatches(manifest, folder):
    expected = {name[len("hidden/"):]: digest for name, digest in manifest if name.startswith("hidden/")}
    found = _found_hashes(folder)
    names = set(expected) | set(found)
    return sorted(f"hidden/{name}" for name in names if expected.get(name) != found.get(name))


def _mismatches(ws, setup):
    manifest = dict(setup.manifest)
    bad = []
    if manifest.get("checker") != _checker_hash(ws):
        bad.append("checker")
    for name, digest in _code_hashes().items():
        if manifest.get(name) != digest:
            bad.append(name)
    bad.extend(_hidden_mismatches(setup.manifest, setup.vault / "hidden"))
    return tuple(sorted(bad))


def _output_status(work, name):
    path = work
    for part in PurePosixPath(name).parts:
        path = path / part
        if path.is_symlink():
            return "refused_symlink"
    if not path.exists():
        return "missing"
    if not path.is_file():
        return "refused_not_a_file"
    if path.stat().st_size > MAX_OUTPUT_BYTES:
        return "refused_too_large"
    return "copied"


def collect_outputs(work, outputs, dest):
    """Copy each declared output that is a plain regular file from `work` into `dest`.

    Returns (output, status) pairs in the order of `outputs`.
    """
    work, dest = Path(work), Path(dest)
    statuses = []
    for name in outputs:
        status = _output_status(work, name)
        if status == "copied":
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((work / name).read_bytes())
        statuses.append((name, status))
    return tuple(statuses)


def refusals(run, witness):
    """What stops a run that the report calls a pass (slice 22a). Empty when nothing does, or the run failed anyway."""
    if not run.passed:
        return ()
    found = []
    if run.skipped or (witness is not None and witness.skipped):
        found.append("skipped_tests")
    if witness is None:
        found.append("no_witness")
    else:
        agrees = (
            witness.token_ok
            and (witness.passed, witness.failed, witness.errors) == (run.tests - run.skipped, 0, 0)
            and witness.skipped == run.skipped
            and witness.exit_status == 0
        )
        if not agrees:
            found.append("witness_mismatch")
    return tuple(found)


def grade_isolated(ws, setup):
    """Check the manifest, then run the untouched tests on the declared outputs only."""
    work = Path(setup.work)
    if not work.is_dir() or work.is_symlink():
        raise GraderError(f"no working folder at {work}")
    task = ws.task
    bad = _mismatches(ws, setup)
    if bad:
        return Grade(
            grader=ISOLATED, task_id=task.id, task_version=task.version, test_run=None, outputs=(), tampered=bad
        )
    grading = Path(tempfile.mkdtemp(prefix="aeh-grade-"))
    try:
        resolved = grading.resolve()
        for other in (work, Path(setup.vault)):
            if _inside(resolved, other.resolve()):
                raise GraderError(f"the grading folder {grading} is inside {other}")
        statuses = collect_outputs(work, ws.outputs, grading)
        _copy_into(Path(setup.vault) / "hidden", grading)
        run, witness = run_pytest_witnessed(grading, ws.timeout_s)
    finally:
        shutil.rmtree(grading, ignore_errors=True)
    return Grade(
        grader=ISOLATED, task_id=task.id, task_version=task.version, test_run=run, outputs=statuses,
        refused=refusals(run, witness),
    )


def run_isolated(ws, agent, work, vault, **episode_options):
    """Set up, run one episode of `agent` in `work`, and grade it in isolation. Returns (episode, grade)."""
    setup = isolated_setup(ws, work, vault)
    episode = run_episode(ws.task, agent, workspace_registry(setup.work), **episode_options)
    return episode, grade_isolated(ws, setup)


def run_isolated_process(ws, spec, work, vault, time_limit_s=DEFAULT_TIME_LIMIT_S, **episode_options):
    """Like `run_isolated`, with the episode in a separate agent process (slice 17a).

    `spec` is an `AgentSpec`. Returns (ProcessResult, grade). The work is graded
    whatever the process status: after a time out or a crash, the outputs are
    graded as the agent left them. The grade never reads the transcript record.
    """
    setup = isolated_setup(ws, work, vault)
    result = run_agent_process(ws.task, spec, setup.work, time_limit_s, **episode_options)
    return result, grade_isolated(ws, setup)
