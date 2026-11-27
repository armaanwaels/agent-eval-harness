"""Smoke test: the package imports and the command line answers."""

import os
import re
import subprocess
import sys
from pathlib import Path

import agent_eval_harness
from agent_eval_harness.cli import main

SRC = Path(__file__).resolve().parents[1] / "src"


def run_module(*args):
    """Run `python -m agent_eval_harness` in a fresh process."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC)] + [p for p in [env.get("PYTHONPATH")] if p]
    )
    return subprocess.run(
        [sys.executable, "-m", "agent_eval_harness", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_version_is_a_plain_version_string():
    assert re.fullmatch(r"\d+\.\d+\.\d+", agent_eval_harness.__version__)


def test_module_prints_version():
    done = run_module("--version")
    assert done.returncode == 0
    assert done.stdout.strip() == f"agent-eval-harness {agent_eval_harness.__version__}"
    assert done.stderr == ""


def test_main_prints_version(capsys):
    assert main(["--version"]) == 0
    out = capsys.readouterr().out
    assert out.strip() == f"agent-eval-harness {agent_eval_harness.__version__}"


def test_main_without_arguments_prints_usage(capsys):
    assert main([]) == 0
    assert "usage: agent-eval-harness" in capsys.readouterr().out
