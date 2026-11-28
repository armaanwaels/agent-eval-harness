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

## Nov 28, 2026: slice 2 (task schema v1)

**What was done**

- `src/agent_eval_harness/tasks.py`: the types `Task`, `Provenance` and `TaskSet`, and the loaders `parse_task_file` (text), `load_task_file` (one file) and `load_tasks` (several files).
- A task has: id, version, family, prompt, tools, checker spec, provenance and optional tags. Family and version are set once per file. Provenance can be set once per file and replaced per task. Every task must end up with one.
- The loader is strict. Each of these raises `TaskFormatError` with the file name and the task position: an unknown key, a missing key, the same id twice (in one file or across files loaded together), the same key twice in one YAML mapping (plain PyYAML keeps the last one and says nothing), and a wrong type or shape.
- The checker spec is grader-side data and can hold reference answers. `Task.agent_view()` returns only id, family, version, prompt and tools. The checker is also left out of `repr`, and it is read-only after loading. `Task.to_dict()` returns everything as plain JSON data for the grader side and for the content hash in slice 12.
- Inside a checker only data that JSON can hold is allowed: no dates, no numbers that are not finite, no keys that are not text, no structure that contains itself.
- `tasks/README.md` describes the format with one example. A test loads that example, so the notes cannot drift from the code.
- `pyproject.toml`: PyYAML 6 or newer is now a dependency. A test checks that it is declared.
- README: one line that points to `tasks/README.md`.

**Tests run**

- The new tests were written first and failed with `ModuleNotFoundError: No module named 'agent_eval_harness.tasks'`.
- `python -m pytest` on Python 3.13: 104 passed (14 from slice 1, 90 new).
- Fresh virtual environments with `pip install -e ".[test]"` on Python 3.11 and 3.13: 104 passed on each, with PyYAML 6.0.4.
- To check that the tests can fail, the loader was broken on purpose in 9 ways, one at a time (no duplicate key check, no unknown key check, no missing key check, no duplicate id check in a file, none across files, checker shown in `repr`, checker not frozen, checker added to the agent view, no plain data check). The suite failed each time. The file was put back and compared byte for byte with the original before the commit.

**Size of this slice**

On the large side: 451 lines in `tasks.py` and 507 lines of tests, most of them one-line cases in two tables. The quickest way to review it is to read `tasks/README.md` first (91 lines), then `parse_task_file` and `_task` at the bottom of `tasks.py`.

**Notes for the next slices**

- How the orchestrator keys map to this schema in slice 3: `question` becomes `prompt`, `sources` becomes `tools` plus `source:` tags, and `reference` and `checks` go inside `checker`. The checker type name for the imported tasks is chosen in slice 3.
- The id rule (up to 80 letters, digits, dots, dashes and underscores) was written without reading the 32 orchestrator ids again. Slice 3 checks them against it. If an id does not fit, the rule is widened there with a test. Ids are not renamed.
- The loader does not check that tools and checker types exist. The tool registry (slice 5) and the checker registry (slices 9 and 10) add those checks.
- YAML reads the bare words `on`, `off`, `yes` and `no` as true or false, also when used as keys. The loader reports such a key inside a checker and says to quote it.
- No workflow file and no request file exist yet. Model API spend so far: none, and `results/SPEND.md` does not exist yet.

**Next slice**

Slice 3: import the 32 orchestrator tasks into `tasks/energy/v1.yaml` with a script that records the source repository and commit. Test: 32 tasks, same ids, 43 SQL checks on 16 tasks.

**What Armaan must do**

Nothing.
