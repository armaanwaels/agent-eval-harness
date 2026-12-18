"""Run one episode in a separate agent process (slice 17a).

`run_agent_process(task, spec, work)` runs the episode of a workspace task in
a child Python process and returns a `ProcessResult` with the transcript
record. The isolated grader uses it in `graders.run_isolated_process`.

The child process
-----------------

- It is started as `python -I -B -c <boot>`: `-I` ignores every `PYTHON*`
  variable, leaves out the user site folder and keeps the current folder off
  the import path, so a `json.py` in the working folder is not imported. The
  boot code puts only this package's folder in front of the import path.
- Its current folder is the working folder, and its file tools are the
  guarded tools (`pathguard.py`) bound to it.
- It gets a fresh temp home made with `tempfile.mkdtemp`, with a `tmp`
  folder inside it, and the environment `clean_env(home)`: `HOME`, `TMPDIR`,
  `PATH` (`SAFE_PATH`), `LANG` and `LC_ALL`. Nothing else from the grader's
  environment is passed, so no key or token is handed to the agent (but see
  `/proc` below). The home is removed after the run, also after a time out or
  a crash.
- The agent is built and the episode runs inside `block_network()`.
- It starts a new session, and the whole process group is killed at the end
  of the run and when the time limit (`time_limit_s`, wall time) passes.
- What the agent prints goes to stderr, which is dropped. The record goes
  back on a copy of the original stdout taken before the agent is built.

The request the child reads on stdin (`build_request`) holds the task as the
agent may see it (`Task.agent_view()`), the agent spec and the episode
limits. No checker, no provenance, no tags.

The agent is named by an `AgentSpec`: a factory `package.module:function` and
keyword arguments as plain JSON data. The child imports the factory and calls
it. `scripted_spec(script)` wraps a fake-agent script. The spec is chosen by
whoever runs the grader, never by the agent.

`ProcessResult.status` is one of `PROCESS_STATUSES`:

- `finished`: exit code 0 and exactly one valid transcript record for this
  task (`parse_record`).
- `timed_out`: the time limit passed. No record.
- `crashed`: a non-zero exit code (negative for a signal). No record.
- `bad_output`: exit code 0 but no valid record. No record.

What a plain process does not protect against
---------------------------------------------

- Same user, same file system. Agent code in the child can read and write
  anything the grader's user can, by absolute path and without the file
  tools: the vault, the task folder with the solution, this package. A test
  pins that it can read the vault. Changes to the vault, the checker spec or
  the grader code in `GRADER_CODE` are still caught by the manifest check;
  reading is not. A container (see `AUTOPILOT/RUN_THESE.md`) or a separate
  user closes this.
- On Linux, same user also means agent code can read `/proc/<pid>/environ` of
  the grader: the environment the grader was started with, keys included.
  The clean environment does not stop that, and a test pins it (slice 19a).
  Until a container or a separate user closes it, do not start the grader
  with a real key in its environment when the agent is untrusted code. A
  model agent that only has the three file tools cannot do this.
- The network is blocked only at the Python socket level (`netguard.py`).
  A C extension, `ctypes` or a child program can still reach it. The clean
  environment drops proxy settings and nothing more.
- The record comes from the agent's own process, so agent code can forge it.
  The isolated grade never reads the record: only the output files and the
  vault's tests decide it. The record is a report, not evidence.
- No limit on memory, CPU, disk or number of processes. A process that
  leaves the process group survives the kill. The record is read into
  memory in full before its size is checked.
- stderr is dropped, so a crash shows only its exit code.
"""

import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .episode import DEFAULT_MAX_OBSERVATION_CHARS, DEFAULT_MAX_TURNS, _check_record, _whole_number, run_episode
from .fake_agent import AgentScript, ScriptedAgent
from .netguard import block_network
from .workspace import workspace_registry

REQUEST_FORMAT = "agent-eval-harness/agent-process-request"
REQUEST_VERSION = 1
PROCESS_STATUSES = ("finished", "timed_out", "crashed", "bad_output")
SAFE_PATH = "/usr/bin:/bin"
CLEAN_ENV_NAMES = ("HOME", "LANG", "LC_ALL", "PATH", "TMPDIR")
DEFAULT_TIME_LIMIT_S = 120
MAX_TIME_LIMIT_S = 600
MAX_RECORD_BYTES = 20_000_000

_PACKAGE_PARENT = str(Path(__file__).resolve().parents[1])
_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from agent_eval_harness.agent_process import child_main; raise SystemExit(child_main())"
)
_FACTORY = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$")
_TASK_KEYS = ("id", "family", "version", "prompt", "tools")


class AgentProcessError(ValueError):
    """The agent process was asked for something it cannot do."""


@dataclass(frozen=True)
class AgentSpec:
    """How the child builds the agent: `factory` is 'package.module:function', `kwargs` plain JSON."""

    factory: str
    kwargs: dict

    def __post_init__(self):
        if not isinstance(self.factory, str) or not _FACTORY.match(self.factory):
            raise AgentProcessError(f"factory must look like 'package.module:function', got {self.factory!r}")
        if not isinstance(self.kwargs, dict):
            raise AgentProcessError("kwargs must be a mapping")
        try:
            copied = json.loads(json.dumps(self.kwargs, allow_nan=False))
        except (TypeError, ValueError):
            raise AgentProcessError("kwargs must be plain JSON data") from None
        object.__setattr__(self, "kwargs", copied)

    def to_dict(self):
        return {"factory": self.factory, "kwargs": json.loads(json.dumps(self.kwargs))}

    def build(self):
        module, name = self.factory.split(":")
        return getattr(importlib.import_module(module), name)(**self.kwargs)


def scripted_agent(script):
    """Factory for the child: a `ScriptedAgent` from `AgentScript.to_dict()` data."""
    return ScriptedAgent(AgentScript.from_dict(script))


def scripted_spec(script):
    """The spec of a fake-agent script."""
    return AgentSpec("agent_eval_harness.agent_process:scripted_agent", {"script": script.to_dict()})


@dataclass(frozen=True)
class ProcessResult:
    """How the agent process ended, and its transcript record when it finished."""

    status: str
    exit_code: int | None
    duration_s: float
    record: dict | None

    def to_dict(self):
        return {"status": self.status, "exit_code": self.exit_code, "duration_s": self.duration_s, "record": self.record}


@dataclass(frozen=True)
class AgentTask:
    """The task as the child knows it: only what `Task.agent_view()` gives."""

    id: str
    family: str
    version: int
    prompt: str
    tools: tuple

    def agent_view(self):
        return {"id": self.id, "family": self.family, "version": self.version, "prompt": self.prompt, "tools": list(self.tools)}


def clean_env(home):
    """The whole environment of the child. Nothing is taken from the grader's environment."""
    home = Path(home)
    return {"HOME": str(home), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PATH": SAFE_PATH, "TMPDIR": str(home / "tmp")}


def build_request(task, spec, max_turns, max_observation_chars):
    """What the child reads on stdin. Holds the agent view of the task, never the checker."""
    _whole_number(max_turns, "max_turns")
    _whole_number(max_observation_chars, "max_observation_chars")
    return {
        "format": REQUEST_FORMAT,
        "format_version": REQUEST_VERSION,
        "task": task.agent_view(),
        "agent": spec.to_dict(),
        "limits": {"max_turns": max_turns, "max_observation_chars": max_observation_chars},
    }


def parse_record(data, task):
    """The one transcript record in `data` (bytes) if it is valid and for `task`, else None."""
    if len(data) > MAX_RECORD_BYTES:
        return None
    try:
        lines = data.decode("utf-8").strip().split("\n")
        record = json.loads(lines[0]) if len(lines) == 1 else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if _check_record(record) is not None:
        return None
    if record["task"] != {"id": task.id, "family": task.family, "version": task.version}:
        return None
    return record


def _check_time_limit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= MAX_TIME_LIMIT_S:
        raise AgentProcessError(f"time_limit_s must be above 0 and at most {MAX_TIME_LIMIT_S}, got {value!r}")


def _kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_agent_process(
    task,
    spec,
    work,
    time_limit_s=DEFAULT_TIME_LIMIT_S,
    max_turns=DEFAULT_MAX_TURNS,
    max_observation_chars=DEFAULT_MAX_OBSERVATION_CHARS,
):
    """Run one episode of the agent named by `spec` in a child process inside `work`."""
    _check_time_limit(time_limit_s)
    work = Path(work)
    if not work.is_dir() or work.is_symlink():
        raise AgentProcessError(f"no working folder at {work}")
    work = work.resolve()
    request = json.dumps(build_request(task, spec, max_turns, max_observation_chars)).encode("utf-8")
    home = Path(tempfile.mkdtemp(prefix="aeh-home-"))
    try:
        resolved = home.resolve()
        if resolved == work or work in resolved.parents:
            raise AgentProcessError(f"the temp home {home} is inside the working folder")
        (home / "tmp").mkdir()
        start = time.monotonic()
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _BOOT, _PACKAGE_PARENT],
            cwd=work,
            env=clean_env(home),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            out, _ = process.communicate(request, timeout=time_limit_s)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            process.communicate()
            return ProcessResult("timed_out", None, time.monotonic() - start, None)
        finally:
            _kill_group(process)
        duration = time.monotonic() - start
    finally:
        shutil.rmtree(home, ignore_errors=True)
    if process.returncode != 0:
        return ProcessResult("crashed", process.returncode, duration, None)
    record = parse_record(out, task)
    if record is None:
        return ProcessResult("bad_output", 0, duration, None)
    return ProcessResult("finished", 0, duration, record)


def child_main():
    """The child side: read the request, run the episode, write the record. Not for direct use."""
    record_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # anything the agent prints goes to stderr, which the parent drops
    request = json.loads(sys.stdin.read())
    if request.get("format") != REQUEST_FORMAT or request.get("format_version") != REQUEST_VERSION:
        raise AgentProcessError("not an agent process request")
    if sorted(request["task"]) != sorted(_TASK_KEYS):
        raise AgentProcessError("the task in the request has the wrong keys")
    task = AgentTask(**{**request["task"], "tools": tuple(request["task"]["tools"])})
    with block_network():
        agent = AgentSpec(**request["agent"]).build()
        episode = run_episode(task, agent, workspace_registry(Path.cwd()), **request["limits"])
    record_out.write(json.dumps(episode.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
    record_out.close()
    return 0
