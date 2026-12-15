"""Probe agents: test doubles that look at the agent process from the inside (slice 17a).

They are run in the child process by `agent_process.py`, so they must live in
the package (the child imports only from here). They need no model, no
network and no key. Real runs never use them.

Kinds (`PROBES`):

- `env`: answers with JSON describing what it sees: the names in its
  environment, `PATH`, `HOME`, `TMPDIR` and what is in the home, its
  current folder, whether that folder is on the import path, three
  interpreter flags, and, when built with `read=<absolute path>`, the text
  of that file read with plain Python (the weakness a container closes).
- `network`: tries to open a connection to 192.0.2.1 (a documentation
  address) and answers with the name of the exception it gets.
- `prints`: prints to stdout, also on the raw file descriptor, then answers
  "printed".
- `raises`: raises RuntimeError on its first turn.
- `sleeps`: sleeps for 30 seconds, longer than any time limit the tests
  set, so the limit has to stop it. If the limit were ignored the episode
  would end in `bad_action` and the test would fail, not hang.
- `crashes`: exits at once with code 3.
- `quits`: exits at once with code 0 before any record is written.
"""

import json
import os
import socket
import sys
import time

from .agent_process import AgentSpec
from .episode import Agent, Answer

PROBES = ("env", "network", "prints", "raises", "sleeps", "crashes", "quits")


class ProbeAgent(Agent):
    def __init__(self, kind, read=None):
        if kind not in PROBES:
            raise ValueError(f"unknown probe {kind!r}; known: {', '.join(PROBES)}")
        self.kind = kind
        self.read = read
        self.name = f"probe:{kind}"

    def _env(self):
        home = os.environ.get("HOME")
        cwd = os.getcwd()
        read = None
        if self.read:
            with open(self.read, encoding="utf-8") as handle:
                read = handle.read()
        return {
            "env": sorted(os.environ),
            "path": os.environ.get("PATH"),
            "home": home,
            "tmpdir": os.environ.get("TMPDIR"),
            "home_entries": sorted(os.listdir(home)) if home else None,
            "cwd": cwd,
            "cwd_on_path": any(entry in ("", ".", cwd) for entry in sys.path),
            "flags": {
                "isolated": sys.flags.isolated,
                "no_user_site": sys.flags.no_user_site,
                "ignore_environment": sys.flags.ignore_environment,
            },
            "read": read,
        }

    def act(self, messages):
        if self.kind == "env":
            return Answer(json.dumps(self._env()))
        if self.kind == "network":
            try:
                socket.create_connection(("192.0.2.1", 9), timeout=1).close()
            except Exception as exc:  # the name of whatever stopped it is the answer
                return Answer(type(exc).__name__)
            return Answer("connected")
        if self.kind == "prints":
            print('{"format": "agent-eval-harness/transcript"}', flush=True)
            os.write(1, b"raw line on fd 1\n")
            return Answer("printed")
        if self.kind == "raises":
            raise RuntimeError("probe")
        if self.kind == "sleeps":
            time.sleep(30)
            return None
        if self.kind == "crashes":
            os._exit(3)
        os._exit(0)


def probe_agent(kind, read=None):
    """Factory for the child process."""
    return ProbeAgent(kind, read)


def probe_spec(kind, **kwargs):
    """The `AgentSpec` of one probe."""
    if kind not in PROBES:
        raise ValueError(f"unknown probe {kind!r}; known: {', '.join(PROBES)}")
    return AgentSpec("agent_eval_harness.probe_agents:probe_agent", {"kind": kind, **kwargs})
