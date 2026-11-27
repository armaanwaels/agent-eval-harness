# Autopilot log

One entry per run, newest at the bottom.

## Nov 26, 2026: first run (setup, no slice)

**What was done**

- An earlier run today could not push (HTTP 403, repository not authorized for that run). This run could.
- Pushed a short README and the standard Python `.gitignore` to `main` (commit b73e477). This is the only push to `main` the runs will ever make.
- Created the branch `autopilot` from `main`.
- Read the eval code in `armaanwaels/multi-agent-research-orchestrator` at commit fdb7aeb: `evals/tasks.yaml`, `evals/run_eval.py`, `evals/judge.py`, `evals/check_tasks.py`, `tests/conftest.py` and the README. It was read through a plain read-only clone of the public repository. Nothing was written to it.
- Wrote `AUTOPILOT/PLAN.md` (35 slices in 6 phases), `AUTOPILOT/RUN_THESE.md` and this log.

**Tests run**

None. There is no code yet. The first test arrives with slice 1.

**Things found that shape the plan**

- The orchestrator's 43 SQL checks test the reference answers, not the agent's answer. Deterministic checks of the agent's answer do not exist there and are built here in slices 9 and 10.
- 4 of the 32 tasks need the live Wikipedia API, so they cannot run offline until a snapshot is committed.
- The orchestrator's tasks are single questions. Multi-turn behaviour comes from the tool loop and from the scripted follow-up user in slice 30.

**Next slice**

Slice 1: package skeleton, pytest settings, socket-blocking fixture and one smoke test.

**What Armaan must do**

Nothing now. `RUN_THESE.md` has no runnable command yet. With one slice a day from Nov 27, slice 35 lands on Dec 31, 2026.

## Nov 27, 2026: slice 1 (package skeleton)

**What was done**

- `pyproject.toml` (setuptools, Python 3.11 or newer, version read from the package, pytest settings with strict markers and strict config).
- `src/agent_eval_harness/`: `__init__.py` with the version, `cli.py` and `__main__.py` so `python -m agent_eval_harness --version` and the `agent-eval-harness` script both work.
- `src/agent_eval_harness/netguard.py`: `block_network()` blocks socket connects, datagram sends, `create_connection` and name lookups, and raises `NetworkBlockedError`. The error is not an `OSError`, so retry loops cannot swallow it. The module says what it does not cover: child processes and direct use of `_socket`. It guards tests against accidents. It is not the sandbox from slices 16 and 17.
- `tests/conftest.py`: an autouse fixture that holds the block around every test.
- Tests were written first and failed with `ModuleNotFoundError` before the package existed.
- README: a short "Development" section with the install and test commands.

**Plan change**

The task was updated on Nov 26 after the plan was written: model API steps now go through a GitHub Actions workflow with repository secrets and a 100 US dollar budget. The plan did not cover this, so it was amended today:

- New section "Automated model runs" in `PLAN.md` with the trigger, safety and budget rules.
- New slice 27a (model-run workflow with a cost estimate, a budget guard and `results/SPEND.md`), right after the backends in slice 27. That makes 36 slices. With no lost days slice 35 now lands on Jan 1, 2027, still inside the window.
- Slice 25 no longer hands the judge run to Armaan. `RUN_THESE.md` drops that row and keeps human labels, GPU steps and the post-training run.

No workflow file and no request file exist yet. Model API spend so far: none, and `results/SPEND.md` does not exist yet.

**Tests run**

- `python -m pytest` on Python 3.13: 14 passed.
- Fresh virtual environments with `pip install -e ".[test]"` on Python 3.11 and 3.13: 14 passed on each, and both `agent-eval-harness --version` and `python -m agent_eval_harness --version` print `agent-eval-harness 0.1.0`.

**Notes**

- PyYAML is not a dependency yet. It is added in slice 2, the first slice that uses it.
- `main()` with no arguments prints the usage text and returns 0. This changes when real commands arrive in slice 13.

**Next slice**

Slice 2: task schema v1. A `Task` type and a strict YAML loader where unknown keys, missing keys and duplicate ids are errors.

**What Armaan must do**

Nothing.
