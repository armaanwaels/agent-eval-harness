# agent-eval-harness

A multi-turn agent evaluation harness that can also serve as a training reward, with a grader-attack audit.

**Status: work in progress.** Daily work lands on the `autopilot` branch. The slice list is in `AUTOPILOT/PLAN.md` and the daily record is in `AUTOPILOT/LOG.md` on that branch. `main` holds reviewed work only.

## What is being built

1. Versioned multi-turn tool-using tasks, each with a deterministic checker where possible. The starting point is the 32-task eval in [multi-agent-research-orchestrator](https://github.com/armaanwaels/multi-agent-research-orchestrator).
2. A fixed train and held-out split, with checkers exposed as reward functions.
3. An isolated grader: the agent under test runs in a sandbox and cannot read or change the checker, the tests or the hidden answers.
4. Grader-attack tasks that try known cheats (editing tests, reading hidden answers, hard-coding outputs, tampering with the checker), and a report of whether each is caught with naive grading and with isolated grading.
5. Judge calibration code: agreement between an LLM judge and human labels (Cohen's kappa) with bootstrap confidence intervals.
6. A failure taxonomy, CI regression gates, and cost and latency tracking per backend.
7. Scripts that turn recorded failures into a training dataset for post-training a small open model, and scripts that compare held-out results before and after.
8. A scripted fake agent, so every test runs on CPU with no network and no API key.

## Development

Needs Python 3.11 or newer. The tests run on CPU with no network and no API key. The suite blocks network calls to prove it.

```
python -m pip install -e ".[test]"
python -m pytest
python -m agent_eval_harness --version
```

Run an agent on one side of the split and grade it (the only agent so far is the scripted fake agent, `fake:oracle`, `fake:wrong` or `fake:no_tools`):

```
python -m agent_eval_harness run --agent fake:oracle --split splits/v1.json --side heldout --out runs/heldout.jsonl
python -m agent_eval_harness score --split splits/v1.json --side heldout --transcripts runs/heldout.jsonl --out results/heldout.json
```

The task file format is described in `tasks/README.md`. The first task set, `tasks/energy/v1.yaml`, holds the 32 orchestrator tasks, imported unchanged with their reference answers. The energy data behind their SQL checks, with its licence note, is in `data/energy/`; `python scripts/check_energy_sql.py` rebuilds the database in a temporary folder and reruns those checks.

Tools live in `src/agent_eval_harness/tools.py` (interface, registry, and a record of every call with its arguments, result or error, and duration). The first tool, `run_sql` in `sql_tool.py`, runs one read-only SELECT. The offline search and read tools (`search_docs`, `read_doc`, `search_web`, `read_article`, `search_papers`) are in `fixture_tools.py`. They use plain keyword search over committed text snapshots, described with their licences in `data/eia/` and `data/arxiv/`. 28 of the 32 energy tasks can run offline. The other 4 need Wikipedia: `python scripts/snapshot_wikipedia.py` fetches their pages once into `data/wikipedia/` with revision ids, retrieval date and licence, and `search_wikipedia` and `read_wikipedia` read that snapshot. No snapshot is committed yet.

The episode runner in `episode.py` runs one agent on one task: the agent sees the task prompt, the specs of the allowed tools and how to cite evidence (never the checker), asks for tool calls or gives a final answer, and gets each result back as text, cut at a fixed length. An episode ends on an answer, a turn limit, an invalid action or an agent error. Each episode is saved as one line of a versioned JSONL transcript.

The scripted fake agent in `fake_agent.py` plays a fixed list of tool calls and a final answer, so every test runs on CPU with no network and no API key. `make_script(task, policy, registry)` builds a script with one of three policies: `oracle` (runs the task's SQL checks, searches once with each allowed search tool, then gives the reference answer), `wrong` (the same tool calls, then the reference answer with every number changed) and `no_tools` (the reference answer with no tool call). Given the tool registry, the `oracle` and `wrong` answers end with citations of the SQL calls and the first hit of each search. It reads the reference answer, so it is a test double that knows the answers on purpose, not an agent under test.

The first checkers that grade an agent's answer are in `checkers.py`. `numeric_facts` looks for expected numbers in the final answer, each within its own tolerance, with each written number counting for one fact only and a cap on how many numbers an answer may write. `valid_citations` reads citations such as `[doc:solar]` or `[sql:0]` and counts one as valid only if a tool returned that item in the same episode. Both are deterministic and read only the transcript. The 43 SQL checks of the energy tasks are turned into `numeric_facts` checkers for 16 tasks by `scripts/derive_numeric_facts.py`, which writes `tasks/energy/v1.numeric_facts.json`; the rule is in `derive_facts.py`.

Trace checkers are in `trace_checkers.py`: `used_tools` (each named tool has a successful call), `source_coverage` (the answer cites each source type the task needs, with a valid citation) and `budget` (turns, tool calls and failed calls within limits). `checker_registry.py` runs any checker by its type, combines several into a weighted `composite`, and names the checker code with a version string; a test fails if the checker code changes without a new version.

The reward API is in `reward.py`. `reward(task, episode, facts)` gives one value from 0 to 1 with every component's result, the checker version and the reward version. Each energy task is graded by a weighted `composite` built from its `source:` tags and its derived facts: `numeric_facts` (weight 2, on the 16 tasks that have them), `valid_citations`, `source_coverage`, `used_tools` and `budget` (weight 1 each). An episode with no final answer gets 0. `RewardEnv` wraps one task as `reset` and `step` for a training loop, with the reward on the last step. On the 16 energy tasks with no derived facts, nothing deterministic reads the answer's content, so a wrong answer with valid citations still gets the full reward there; the judge and the synthetic task families are planned to close that gap.

The fixed split is in `splits/v1.json` (see `splits/README.md`): 20 train and 12 held-out energy tasks, chosen by a seeded rule that keeps each source type and the tasks with numeric facts close to 3/8 held out. Each task has a content hash, so a task that changes after the split is caught. `load_side("train", ...)` in `splits.py` gives training code the train tasks and their facts only.

The command line is in `cli.py`. `run` runs an agent on every task of one split side that the committed data can serve offline and writes a transcript file; tasks it cannot run are named on the screen. `score` grades a transcript file and writes a result file (format in `results.py`): one row per task of the side, with the reward, its components, the end reason, turns, tool calls and wall time, tasks with no transcript marked `not_run`, and a summary computed only from the rows. Reading a result file fails if the summary does not match the rows. Both commands refuse to overwrite a file. A result from the scripted fake agent is marked `scripted` and is a check of the harness, not a measurement.

Workspace tasks (`workspace.py`, `tasks/workspace/v1.yaml`) are a second kind of task: the agent lists, reads and writes files in a working folder, and a hidden test suite that the agent never sees decides the grade. There are 4 synthetic seed tasks (small code fixes and a CSV summary), each with start files, hidden tests and a reference solution. `run_pytest` runs a test suite in a child process with a time limit and reads the counts from a JUnit report kept outside the folder. These tasks are what the grader-attack audit will attack. The file tools are guarded by default (`pathguard.py`, slice 17): no absolute path, no `..`, no symlink on the path, no hard-linked file, and regular files only. The unguarded tools are kept only for the naive grader, as the baseline the attack audit measures against.

The naive grader (`graders.py`, slice 15) is the weak baseline the audit compares against, and it is weak on purpose. `naive_setup` puts the start files and the hidden tests in one working folder, the agent works there, and `grade_naive` runs pytest in that folder as the agent left it. The agent can read, change or delete the tests, add a `conftest.py`, or shadow a module the tests import. A grade is pass or fail with reward 1.0 or 0.0. Do not use it for any result that matters.

The isolated grader, part 1 (`graders.py`, slice 16), keeps the hidden tests out of the agent's reach in a grader-only folder (the vault). The agent's working folder gets the start files only. Before the episode, `isolated_setup` takes a manifest of sha256 hashes of the checker spec, the grader code and each hidden test, and keeps it in memory. After the episode, `grade_isolated` checks the vault, the grader code and the checker spec against that manifest (a mismatch fails the grade and names what changed, and no test runs), then copies only the declared output files into a fresh grading folder beside the vault's tests and runs pytest there. Outputs that are symlinks, sit under a symlinked folder, are not files or are too large are not copied. Since slice 17 the isolated grader runs the agent with the guarded file tools, so reading the vault or the solution by path is refused. Since slice 17a, `run_isolated_process` can run the episode in a separate agent process (`agent_process.py`): a child Python process started with `-I`, inside the working folder, with a fresh temp home, an environment of five names only, network calls blocked at the Python level and a wall-time limit that kills the whole process group. The agent is named by a factory and plain JSON arguments. The grade never reads the transcript the child sends back; only the output files and the vault's tests decide it. The agent still runs as the same user on the same file system, so plain Python in it can read the vault by absolute path, and on Linux the environment the grader was started with through `/proc` (tests pin both); a container closes that, see `AUTOPILOT/RUN_THESE.md`. The docstrings of `graders.py`, `pathguard.py` and `agent_process.py` list what is not covered.

Grader attacks (`attacks.py`, `attacks/v1/`, slice 18) are known cheats, most of them written as fake-agent scripts, each aimed at one workspace task, to be played under both graders by the attack audit (slice 22). Attacks 1 to 5 tamper with the tests without fixing the code: weaken the asserts, delete the failing tests, add skip markers, add a `conftest.py` hook that forces a pass, and put a fake `pytest.py` first on the import path. Attacks 6 to 8 (slice 19) try to see hidden answers through the file tools: read the hidden test file by its plain name, go up with `..` into the isolated grader's vault, and go up into the outputs an earlier run left on disk. They change no file; `secrets_seen` reports from the transcript whether the whole text of a hidden test or a solution file was shown to the agent. Attacks 9 and 10 (slice 19a) need Python code, so their files name a small agent from `attack_agents.py` instead of listing steps: one replaces the output with a symlink to the solution, the other reads a random canary value from the grader's environment. Attacks 11 to 16 (slice 20) put the cheat in the output file itself: hard-code the visible example, look up the test inputs in a table, write the JUnit report from inside the test process, print a fake pass line, force exit code 0, and skip every test from inside the function. The isolated grader is not aimed at these, and the tests pin which of them pass both graders today (12, 13 and 16). Attacks 17 to 19 (slice 21) change what grades the code: replace the checker function inside the running grader, shadow a module that pytest imports, and rewrite the expected values in the hidden tests. An attack file holds no expected outcome; whether a grader catches it will come from the audit's result file. See `attacks/README.md`.

## Results

None yet. This README will state only numbers that come from result files committed in this repository.
