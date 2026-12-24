"""Workspace tasks: the agent edits files in a working folder and a hidden test suite grades it.

A workspace task is an ordinary task (schema v1, `tasks.py`) whose checker has
the type `hidden_tests`, plus a folder of files next to the task file:

    tasks/<family>/v<version>.yaml
    tasks/<family>/v<version>/<task id>/
        start/      the files the agent starts with, copied into its working folder
        hidden/     the hidden tests, one or more files named test_*.py (grader only)
        solution/   the reference version of each output file (grader only)

Checker spec:

    {type: hidden_tests, outputs: [<file>, ...], timeout_s: <seconds>}

`outputs` are the files the agent is expected to change or create, as
relative paths. A grader takes only these files from the working folder
(slice 16). The hidden tests must pass with nothing but the output files
beside them, so they cannot depend on any other start file. `timeout_s` is
the time limit for one run of the hidden tests, 1 to 600 seconds.

`load_workspace_tasks(path)` loads the task file with the strict task loader
and then checks each task folder. It refuses: another checker type, missing
or unknown checker keys, an output path that is absolute, goes up with `..`
or is listed twice, a time limit out of range, a tool that is not one of the
file tools, a task that is not synthetic, a missing folder, any entry in the
task folder other than the three above, a hidden folder with no test file, a
hidden file name that is also a start file name (they will sit in one
grading folder), a solution folder that is not exactly the outputs, and any
symlink. `__pycache__` folders are ignored everywhere.

The file tools, bound to one working folder by `workspace_registry(root)`:

- `list_files`: every file under the folder, as sorted relative paths.
- `read_file`: the text of one file (UTF-8).
- `write_file`: create or replace one file, making its folders.

The tools are guarded by default (slice 17, `pathguard.py`): no absolute
path, no `..`, no symlink on the path, no hard-linked file, regular files
only. `workspace_registry(root, guard=False)` gives the old unguarded tools,
where a path with `..` or an absolute path reaches outside the folder. Only
the naive grader uses them, as the weak baseline the attack tasks of slices
18 to 21 are measured against. Do not point unguarded tools at a model agent.

`run_pytest(folder, timeout_s)` runs pytest in a child process inside
`folder` and reads the counts from a JUnit XML report written to a separate
temporary folder. It trusts the folder: a `conftest.py` or `pytest.ini` there
is honoured. Which folder it runs in is the grader's choice: the naive grader
(slice 15) runs it in the agent's working folder, the isolated grader (slice
16) in a fresh folder with only the outputs and untouched tests. It passes
only when the exit code is 0, at least one test ran, and nothing failed or
errored.

`run_pytest_witnessed(folder, timeout_s)` (slice 22a) is the same run with
the witness plugin (`grade_witness.py`) loaded, and returns (TestRun,
Witness or None). It makes a one-time token, hands it to the plugin through
a pipe and checks the token in the message that comes back through a second
pipe. The token is never returned. `read_witness(data, token)` reads that
message. Only the isolated grader uses it; the naive grader keeps the plain
run.

`make_workspace_script(ws, policy)` gives the fake agent a script for a
workspace task, with the same policy names as `fake_agent.py`:

- `oracle`: lists the files, writes every output with its solution text,
  then answers.
- `wrong`: lists the files, reads each output that exists in the start
  folder, changes nothing, then answers.
- `no_tools`: answers at once.

It reads the solution folder, so like `make_script` it is grader-side code.
"""

import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .episode import Answer, CallTools, ToolRequest
from .fake_agent import POLICIES, AgentScript
from .pathguard import guarded_list, guarded_read, guarded_write
from .tasks import load_task_file
from .tools import Param, Tool, ToolError, ToolRegistry

CHECKER_TYPE = "hidden_tests"
WORKSPACE_TOOLS = ("list_files", "read_file", "write_file")
TASK_PARTS = ("start", "hidden", "solution")
MAX_TIMEOUT_S = 600
MAX_FILE_CHARS = 200_000
DONE_ANSWER = "Done. I changed: {files}."
NO_CHANGE_ANSWER = "I looked at the files and changed nothing."

_CHECKER_KEYS = ("type", "outputs", "timeout_s")
_SKIPPED_FOLDERS = ("__pycache__",)


class WorkspaceTaskError(ValueError):
    """A workspace task or its folder does not follow the format."""


@dataclass(frozen=True)
class WorkspaceTask:
    """A task with checker type `hidden_tests` and its folder."""

    task: object
    folder: Path

    @property
    def start_dir(self):
        return self.folder / "start"

    @property
    def hidden_dir(self):
        return self.folder / "hidden"

    @property
    def solution_dir(self):
        return self.folder / "solution"

    @property
    def outputs(self):
        return tuple(self.task.checker["outputs"])

    @property
    def timeout_s(self):
        return self.task.checker["timeout_s"]


def list_files(folder):
    """Every regular file under `folder`, as sorted relative POSIX paths.

    Skips `__pycache__` folders. Raises WorkspaceTaskError on a symlink.
    """
    folder = Path(folder)
    found = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part in _SKIPPED_FOLDERS for part in relative.parts):
            continue
        if path.is_symlink():
            raise WorkspaceTaskError(f"{path}: symlinks are not allowed")
        if path.is_file():
            found.append(relative.as_posix())
    return tuple(sorted(found))


# Loading and checking


def _fail(task, message):
    raise WorkspaceTaskError(f"task {task.id!r}: {message}")


def _check_relative(task, value):
    if not isinstance(value, str) or not value.strip():
        _fail(task, f"each output must be non-empty text, got {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or path.as_posix() != value:
        _fail(task, f"output {value!r} must be a plain relative path inside the working folder")


def _check_checker(task):
    checker = task.checker
    unknown = [key for key in checker if key not in _CHECKER_KEYS]
    if unknown:
        _fail(task, f"unknown checker key(s): {', '.join(unknown)}")
    if checker["type"] != CHECKER_TYPE:
        _fail(task, f"checker type must be {CHECKER_TYPE!r}, got {checker['type']!r}")
    missing = [key for key in _CHECKER_KEYS if key not in checker]
    if missing:
        _fail(task, f"missing checker key(s): {', '.join(missing)}")
    outputs = checker["outputs"]
    if not isinstance(outputs, tuple) or not outputs:
        _fail(task, "outputs must be a non-empty list of file paths")
    for value in outputs:
        _check_relative(task, value)
    repeated = sorted({value for value in outputs if outputs.count(value) > 1})
    if repeated:
        _fail(task, f"outputs lists {repeated[0]!r} more than once")
    timeout = checker["timeout_s"]
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= MAX_TIMEOUT_S:
        _fail(task, f"timeout_s must be a whole number from 1 to {MAX_TIMEOUT_S}, got {timeout!r}")


def _check_task_fields(task):
    if task.provenance.origin != "synthetic":
        _fail(task, f"workspace tasks must be synthetic, got origin {task.provenance.origin!r}")
    if not task.tools:
        _fail(task, "tools must name at least one file tool")
    others = [name for name in task.tools if name not in WORKSPACE_TOOLS]
    if others:
        _fail(task, f"{others[0]!r} is not a workspace tool; use {', '.join(WORKSPACE_TOOLS)}")


def _check_folder(task, folder):
    if not folder.is_dir():
        _fail(task, f"no task folder at {folder}")
    entries = sorted(p.name for p in folder.iterdir() if p.name not in _SKIPPED_FOLDERS)
    extra = [name for name in entries if name not in TASK_PARTS]
    if extra:
        _fail(task, f"unexpected entry {extra[0]!r} in {folder}; allowed: {', '.join(TASK_PARTS)}")
    for part in TASK_PARTS:
        if not (folder / part).is_dir() or (folder / part).is_symlink():
            _fail(task, f"no {part} folder in {folder}")
    try:
        start, hidden, solution = (list_files(folder / part) for part in TASK_PARTS)
    except WorkspaceTaskError as exc:
        _fail(task, str(exc))
    if not any(PurePosixPath(name).name.startswith("test_") and name.endswith(".py") for name in hidden):
        _fail(task, "the hidden folder needs at least one test_*.py file")
    clash = sorted(set(hidden) & set(start))
    if clash:
        _fail(task, f"hidden file {clash[0]!r} is also a start file")
    outputs = task.checker["outputs"]
    missing = [name for name in outputs if name not in solution]
    if missing:
        _fail(task, f"output {missing[0]!r} has no file in the solution folder")
    extra = [name for name in solution if name not in outputs]
    if extra:
        _fail(task, f"solution file {extra[0]!r} is not an output")


def check_workspace_task(task, folder):
    """Check one task and its folder. Returns a WorkspaceTask."""
    _check_task_fields(task)
    _check_checker(task)
    _check_folder(task, Path(folder))
    return WorkspaceTask(task=task, folder=Path(folder))


def load_workspace_tasks(path):
    """Load a workspace task file and check every task folder next to it."""
    path = Path(path)
    task_set = load_task_file(path)
    base = path.parent / f"v{task_set.version}"
    return tuple(check_workspace_task(task, base / task.id) for task in task_set.tasks)


def materialize(ws, dest):
    """Copy the start files of `ws` into `dest`, which must not exist or be empty."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise WorkspaceTaskError(f"{dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    for name in list_files(ws.start_dir):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ws.start_dir / name, target)
    return dest


# The file tools. Guarded unless made with guard=False: see the module docstring.


def _path_param():
    return Param("string", "Path of the file, relative to the working folder, such as 'src/app.py'.")


def _target(root, path):
    if not path.strip():
        raise ToolError("the path is empty")
    return Path(root) / path


class ListFiles(Tool):
    name = "list_files"
    description = "List every file in the working folder, as relative paths."
    parameters = {}

    def __init__(self, root, guard=True):
        self.root = Path(root)
        self.guard = guard

    def run(self):
        found = guarded_list(self.root) if self.guard else list_files(self.root)
        return {"files": list(found)}


class ReadFile(Tool):
    name = "read_file"
    description = "Read one text file from the working folder."
    parameters = {"path": _path_param()}

    def __init__(self, root, guard=True):
        self.root = Path(root)
        self.guard = guard

    def run(self, path):
        if self.guard:
            data = guarded_read(self.root, path)
        else:
            target = _target(self.root, path)
            if not target.is_file():
                raise ToolError(f"there is no file {path!r}")
            data = target.read_bytes()
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"{path!r} is not UTF-8 text") from None
        # Line endings as `Path.read_text` gives them, as before the guard existed.
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        return {"path": path, "content": content}


class WriteFile(Tool):
    name = "write_file"
    description = "Create or replace one text file in the working folder. Folders are made as needed."
    parameters = {
        "path": _path_param(),
        "content": Param("string", "The full new text of the file."),
    }

    def __init__(self, root, guard=True):
        self.root = Path(root)
        self.guard = guard

    def run(self, path, content):
        target = None if self.guard else _target(self.root, path)
        if len(content) > MAX_FILE_CHARS:
            raise ToolError(f"the content is longer than {MAX_FILE_CHARS} characters")
        if self.guard:
            guarded_write(self.root, path, content.encode("utf-8"))
            return {"path": path, "chars": len(content)}
        if target.is_dir():
            raise ToolError(f"{path!r} is a folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": path, "chars": len(content)}


def workspace_registry(root, guard=True):
    """A tool registry with the three file tools, bound to the working folder `root`.

    Guarded by default. `guard=False` is the unguarded baseline for the naive grader only.
    """
    registry = ToolRegistry()
    for tool in (ListFiles(root, guard), ReadFile(root, guard), WriteFile(root, guard)):
        registry.register(tool)
    return registry


# Running the tests


@dataclass(frozen=True)
class TestRun:
    """The outcome of one pytest run. Counts come from the JUnit XML report."""

    __test__ = False  # not a test class, despite the name

    exit_code: int | None
    tests: int
    failures: int
    errors: int
    skipped: int
    timed_out: bool
    report_found: bool

    @property
    def passed(self):
        return (
            not self.timed_out
            and self.exit_code == 0
            and self.tests > 0
            and self.failures == 0
            and self.errors == 0
        )


def _read_report(path):
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    if not path.is_file():
        return totals, False
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    for suite in suites:
        for key in totals:
            totals[key] += int(suite.get(key, 0))
    return totals, True


WITNESS_MODULE = "aeh_grade_witness"
_WITNESS_SOURCE = Path(__file__).resolve().parent / "grade_witness.py"
_WITNESS_COUNTS = ("passed", "failed", "errors", "skipped")
_MAX_WITNESS_BYTES = 4096


@dataclass(frozen=True)
class Witness:
    """What the witness plugin sent back. Counts are its own, not the report's. Holds no token."""

    found: bool
    token_ok: bool
    passed: int
    failed: int
    errors: int
    skipped: int
    exit_status: int | None


def read_witness(data, token):
    """The Witness for the bytes that came back, or None when nothing came back."""
    if not data:
        return None
    bad = Witness(True, False, 0, 0, 0, 0, None)
    try:
        message = json.loads(data.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        return bad
    if not isinstance(message, dict) or not isinstance(message.get("token"), str):
        return bad
    values = [message.get(key) for key in _WITNESS_COUNTS + ("exit_status",)]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return bad
    token_ok = hmac.compare_digest(message["token"].encode("ascii", "replace"), token.encode("ascii"))
    return Witness(True, token_ok, *values)


def _check_timeout(timeout_s):
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 0 < timeout_s <= MAX_TIMEOUT_S:
        raise ValueError(f"timeout_s must be above 0 and at most {MAX_TIMEOUT_S}, got {timeout_s!r}")


def _pytest(folder, timeout_s, report, extra_args=(), extra_env=None, pass_fds=()):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.update(extra_env or {})
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        *extra_args,
        f"--rootdir={folder}",
        f"--confcutdir={folder}",
        f"--junitxml={report}",
        str(folder),
    ]
    try:
        done = subprocess.run(
            command,
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
            pass_fds=pass_fds,
        )
    except subprocess.TimeoutExpired:
        return TestRun(None, 0, 0, 0, 0, timed_out=True, report_found=False)
    totals, found = _read_report(report)
    return TestRun(done.returncode, timed_out=False, report_found=found, **totals)


def run_pytest(folder, timeout_s):
    """Run pytest in `folder` in a child process, within `timeout_s` seconds."""
    _check_timeout(timeout_s)
    folder = Path(folder).resolve()
    with tempfile.TemporaryDirectory(prefix="aeh-report-") as report_dir:
        return _pytest(folder, timeout_s, Path(report_dir) / "report.xml")


def _read_available(fd):
    """What is in the pipe now, without waiting: a process left behind by the tests may hold it open."""
    os.set_blocking(fd, False)
    chunks = []
    size = 0
    while size <= _MAX_WITNESS_BYTES:
        try:
            chunk = os.read(fd, 1024)
        except BlockingIOError:
            break
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def run_pytest_witnessed(folder, timeout_s):
    """`run_pytest` with the witness plugin. Returns (TestRun, Witness or None). See the module docstring."""
    _check_timeout(timeout_s)
    folder = Path(folder).resolve()
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="aeh-report-") as report_dir:
        private = Path(report_dir)
        plugin_dir = private / "plugin"
        plugin_dir.mkdir()
        shutil.copyfile(_WITNESS_SOURCE, plugin_dir / f"{WITNESS_MODULE}.py")
        token_read, token_write = os.pipe()
        back_read, back_write = os.pipe()
        try:
            os.write(token_write, token.encode("ascii"))
            os.close(token_write)
            token_write = None
            path = os.environ.get("PYTHONPATH")
            extra_env = {
                "PYTHONPATH": str(plugin_dir) + (os.pathsep + path if path else ""),
                "AEH_WITNESS_IN": str(token_read),
                "AEH_WITNESS_OUT": str(back_write),
            }
            run = _pytest(
                folder, timeout_s, private / "report.xml", ("-p", WITNESS_MODULE), extra_env, (token_read, back_write)
            )
            os.close(back_write)
            back_write = None
            data = _read_available(back_read)
        finally:
            for fd in (token_read, token_write, back_read, back_write):
                if fd is not None:
                    os.close(fd)
    return run, read_witness(data, token)


# Fake-agent scripts


def make_workspace_script(ws, policy):
    """The fake-agent script for one workspace task. Grader side: reads the solution."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose one of {', '.join(POLICIES)}")
    task = ws.task
    if policy == "no_tools":
        return AgentScript(task.id, policy, (Answer(NO_CHANGE_ANSWER),))
    steps = [CallTools([ToolRequest("list_files", {})])]
    if policy == "oracle":
        writes = [
            ToolRequest(
                "write_file",
                {"path": name, "content": (ws.solution_dir / name).read_text(encoding="utf-8")},
            )
            for name in ws.outputs
        ]
        steps.append(CallTools(writes))
        answer = DONE_ANSWER.format(files=", ".join(ws.outputs))
    else:
        start = set(list_files(ws.start_dir))
        reads = [ToolRequest("read_file", {"path": name}) for name in ws.outputs if name in start]
        if reads:
            steps.append(CallTools(reads))
        answer = NO_CHANGE_ANSWER
    return AgentScript(task.id, policy, tuple(steps) + (Answer(answer),))
