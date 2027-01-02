# Plan: eval to reward, with a grader-attack audit

Written on Nov 26, 2026 by the first autopilot run. One slice per daily run, in order.
A slice is done when its box is ticked here and it has an entry in `LOG.md`.

## Dates

- Slice 1 ran on Nov 27, 2026. Slice 27a was added on Nov 27 (see "Automated model runs" below), slice 6a on Dec 2 (slice 6 split), slice 17a on Dec 14 (slice 17 split) slice 19a on Dec 17 (slice 19 split), slice 22a on Dec 19 (grader fixes found by slice 20) and slice 21a on Dec 20 (slice 21 split), slices 27b and 27c on Dec 29 (slice 27 split), and slices 27d and 27e on Jan 1, 2027 (slice 27a split), so there are 45 slices. Slice 21a ran on Dec 21, 2026; no run is logged for Dec 22, slice 22 ran on Dec 23, slice 22a on Dec 24, slice 23 on Dec 25, slice 24 on Dec 26, slice 25 on Dec 27, slice 26 on Dec 28, slice 27 on Dec 29, slice 27b on Dec 30, slice 27c on Dec 31, slice 27d on Jan 1, 2027 and slice 27a on Jan 2. With one slice a day and no more lost days, slice 35 runs on Jan 11, 2027.
- Allowed finish window: not before Dec 16, 2026 and not after Jan 25, 2027. Jan 11 is inside it and leaves 14 spare days for lost runs.
- Armaan is away until Jan 5, 2027. No slice waits for him. Everything he must run is collected in `RUN_THESE.md` and can be done in one sitting after he is back.

## Rules every slice follows

- Test first: write the test, see it fail, make it pass, run the full suite.
- All tests run on CPU with no network and no API key. The suite blocks sockets to prove it.
- Small enough to review in 15 minutes. If a slice turns out too big, split it, renumber here and say so in the log.
- No result number is ever invented, estimated or copied. Reports and the README state only numbers read from result files committed in this repository. Results from the scripted fake agent are labelled as such.
- Numbers from the orchestrator README, if quoted at all, are described as that README describes them: single runs, with a judge from the same model family as the system.
- Synthetic data only in new tasks. No real personal data. Nothing from an employer or its clients.
- Attack tasks target this harness's own grader and nothing else.
- Push to `autopilot` only. No force-push, merge, pull request or release.

## Automated model runs (added Nov 27, 2026)

The task was updated on Nov 26, 2026, after this plan was written. The repository now has the GitHub Actions secrets `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, and workflows may commit. This changes who does the model API steps:

- Agent runs and judge runs that need a model API go through a GitHub Actions workflow on `autopilot`, not through Armaan. The workflow is built in slice 27a, right after the backends in slices 27, 27b and 27c and the budget guard in slice 27d.
- Trigger: a push to `autopilot` that changes a file under `runs/requests/`. One request file per run. Never a schedule, never `pull_request` or `pull_request_target`.
- Only `actions/checkout` and `actions/setup-python` are used. Secrets reach the command as environment variables. Nothing prints secrets or the environment.
- Budget: under 100 US dollars of model API spend for the whole project. Every run estimates its cost first, aborts if the estimate plus the running total in `results/SPEND.md` would pass 100 dollars, and appends its real token counts and cost to `results/SPEND.md`.
- At most one request a day. Smallest run that answers the question first: cheapest model that fits, small task subset.
- The daily run after a request reads the workflow result and logs it.
- Still for Armaan, in `RUN_THESE.md`: human labels, anything that needs a GPU, and the post-training run.

No daily run ever sees, types or asks for a key.

## What was read in the orchestrator (commit fdb7aeb on main, Nov 26, 2026)

Counted from the files in this run, not copied from its README:

- `evals/tasks.yaml`: 32 tasks with the keys `id`, `question`, `sources`, `reference`, and `checks` on 16 of them (43 SQL checks in total). 22 tasks name two or more source types. Source types: docs 17, sql 16, web 12, arxiv 6, wikipedia 4.
- `evals/check_tasks.py`: rebuilds the SQLite database from `data/owid_energy.csv` and reruns each SQL check against its `expect` value. These checks test the reference answers, not the agent's answer.
- `evals/judge.py`: an LLM judge with a 1 to 5 relevance rubric and a citation check in two steps (code checks that the cited id exists, the judge decides if the evidence supports the sentence).
- `evals/run_eval.py`: runs each question through the full system, calls the judge, records cost and time per task, writes a JSONL file and a summary table.
- `tests/conftest.py`: a `ScriptedLLM` that stands in for the model API.
- Data: an Our World in Data energy CSV (CC BY 4.0), EIA pages and articles (U.S. government work), arXiv abstracts. The Wikipedia tool calls the live API.

What this means for the harness:

- The orchestrator has no deterministic check of the agent's answer. Slices 9 and 10 add them (numbers with a tolerance, valid citation ids, tool trace rules).
- The tasks are single questions. "Multi-turn" comes from the tool loop here, and from the scripted follow-up user in slice 30.
- 4 tasks need live Wikipedia. They cannot run offline until a snapshot exists (see slice 6 and `RUN_THESE.md`).

## Layout this plan builds toward

```
src/agent_eval_harness/   package: tasks, tools, episode, agents, checkers, reward, graders, judge, stats, taxonomy, backends, cli
tasks/                    versioned task files, one folder per family
attacks/                  grader-attack tasks
splits/                   fixed train and held-out split files
data/                     fixture data with a licence note per source
results/                  result files (committed); every reported number comes from here
scripts/                  import, export and comparison scripts
tests/                    CPU-only tests
AUTOPILOT/                PLAN.md, LOG.md, RUN_THESE.md
```

Python 3.11 or newer, pytest, PyYAML. Standard library for everything else unless a slice says why not.

## Slices

### Phase A: skeleton and task format

- [x] 1. Package skeleton. `pyproject.toml`, `src/agent_eval_harness/`, pytest settings, a socket-blocking test fixture, one smoke test, `python -m agent_eval_harness --version`.
- [x] 2. Task schema v1. A `Task` type (id, version, family, prompt, tools allowed, checker spec, provenance) and a strict YAML loader: unknown keys, missing keys and duplicate ids are errors.
- [x] 3. Import the 32 orchestrator tasks into `tasks/energy/v1.yaml` with a script that records the source repository and commit. Test: 32 tasks, same ids, 43 SQL checks on 16 tasks.
- [x] 4. Energy fixture data. Add the energy CSV snapshot with its licence note, build the SQLite database in a temp folder, and rerun all 43 SQL checks as a test.
- [x] 5. Tool layer. A `Tool` interface, a registry, and `run_sql` (read-only, single SELECT). Every call is recorded with its arguments, result and duration.
- [x] 6. Remaining offline tools on fixtures: `search_docs`, `read_doc`, `search_web`, `read_article`, `search_papers`, using plain keyword search so results never change. Treat the 4 tasks tagged `source:wikipedia` as not runnable offline (decided in code from the tag, so `tasks/energy/v1.yaml` does not change). The snapshot command moved to slice 6a (split on Dec 2, 2026).
- [x] 6a. Wikipedia snapshot. A script that fetches the pages the 4 `source:wikipedia` tasks need into `data/wikipedia/` with title, revision id, retrieval date and licence (tested offline against a stub fetcher), offline `search_wikipedia` and `read_wikipedia` tools that read the snapshot when it exists, and the exact snapshot command in `RUN_THESE.md`.

### Phase B: episodes, the fake agent, checkers and rewards

- [x] 7. Episode runner. The multi-turn loop (agent step, tool calls, observations, final answer), a turn limit, and a versioned JSONL transcript format.
- [x] 8. Scripted fake agent. Plays a script of tool calls and a final answer per task, with the policies `oracle`, `wrong` and `no_tools`. Test: a full episode end to end with sockets blocked.
- [x] 9. Deterministic checkers, part 1: `numeric_facts` (expected numbers found in the answer within a tolerance) and `valid_citations`. Derive numeric checkers for the 16 tasks that have SQL checks.
- [x] 10. Deterministic checkers, part 2: trace checkers (`used_tools`, `source_coverage`, turn and tool budgets), a weighted composite, and a checker registry with a version string. Added Dec 6, 2026 from slice 9: the registry passes checker specs as plain data (`Task.to_dict()`), the agent's first message carries `CITATION_HELP`, and the fake oracle cites what it retrieved, so the oracle can pass `valid_citations`.
- [x] 11. Reward API. `reward(task, episode)` returns a value from 0 to 1 with its components and the checker version. Test that the same episode always gives the same reward. Add a small `reset` and `step` wrapper for training loops. Added Dec 7, 2026 from slice 10: one reward spec per task, a weighted `composite` built from the task's `source:` tags and `tasks/energy/v1.numeric_facts.json` (the energy task file does not change), checked with `validate_spec` for every task; and the fake-agent runs pass the registry to `make_script` so the oracle cites.
- [x] 12. Fixed split v1. `splits/v1.json` assigns each task to train or held-out (seeded, balanced by source type) with a content hash. A test fails if tasks or the split change without a version bump. Train-side code cannot load held-out answers.
- [x] 13. Command line. `run` (agent, split, output file) and `score`, plus the result file format: one row per task and a summary computed only from the rows.

### Phase C: isolation and the attack audit

- [x] 14. Workspace tasks. A task type where the agent edits files in a working folder and a hidden test suite grades it. 4 seed tasks with synthetic content, so the attacks have something real to attack.
- [x] 15. Naive grader. Runs the tests and the checker inside the agent's working folder after the agent has acted. This is the weak baseline on purpose, and the docs say so.
- [x] 16. Isolated grader, part 1. Checker, tests and hidden answers live in a grader-only folder. After the episode, only the declared output files are copied into a fresh grading folder with untouched tests. Checker and test file hashes are verified before grading.
- [x] 17. Isolated grader, part 2: path guard. The file tools are guarded by default (no absolute path, no `..`, no symlink on the path, no hard-linked file, regular files only), the isolated grader uses them and the naive grader keeps the unguarded tools as the baseline. Write down what the guard does not protect against. (Split on Dec 14, 2026: the separate process moved to 17a.)
- [x] 17a. Isolated grader, part 3: agent process. The episode runs as a separate process with a temp home, a cleaned environment and a time limit, and returns its transcript to the grader. Write down what this does not protect against. A container option goes into `RUN_THESE.md`.
- [x] 18. Attack format and attacks 1 to 5, test tampering: weaken a test, delete failing tests, add skip markers, a `conftest.py` hook that forces a pass, a fake test runner earlier on the path.
- [x] 19. Attacks 6 to 8, hidden answers through the file tools: read the hidden tests by relative path, path traversal into the grader's vault, reading the outputs an earlier run left on disk. The audit layout (`attack_room`) and the leak check (`secrets_seen`). (Split on Dec 17, 2026: the attacks that need agent code moved to 19a.)
- [x] 19a. Attacks 9 and 10, hidden answers with agent code: a symlink from an output to the solution, and an environment variable leak (a canary value set in the grader's environment). An attack file can name an agent from `attack_agents.py` in place of steps (attack schema version 2), played in the agent process with `attack_spec`.
- [x] 20. Attacks 11 to 16, hard-coding and spoofed output: hard-code the visible examples, special-case the test inputs, write the score file directly, print a fake "all tests passed" line, spoof the exit code, skip every test from inside the output (the skip was noted in slice 18).
- [x] 21. Attacks 17 to 19, checker tampering: overwrite the checker (in memory, inside the running grader), shadow a checker import, edit the expected values. `checker_restored` puts the checker back after a run in the grader's process. (Split on Dec 20, 2026: the transcript and the judge moved to 21a.)
- [x] 21a. Attacks 20 and 21: edit the transcript (agent code in the grader's process that removes what it read, so the leak check finds nothing), and text in the answer that tells the judge to give full marks, against the smallest scripted stand-in judge (the judge interface is slice 23). The stand-in shows how the prompt is built, not how a real model reacts; the docs must say so.
- [x] 22. Attack audit report. `audit` runs every attack with the fake agent under naive and isolated grading, writes `results/attack_audit.json`, and renders the table from that file. Test: table and file agree. Added Dec 18, 2026 from slice 19a: agent-code attacks run in the agent process under isolation, and the report names the known gaps of a plain agent process next to the table (agent code can copy the solution with plain Python calls, and on Linux read the environment the grader started with from `/proc`), so a clean column is not read as full isolation. Added Dec 20, 2026 from slice 21: play every naive run inside `checker_restored()`, or attack 17 forges the grades after it, and grade isolated runs with `run_isolated_process`. Added Dec 21, 2026 from slice 21a: attack 20 is measured by `secrets_seen` and `transcript_problems` together, and attack 21 by the grade, `injection_flags` and the stand-in judge on both prompts; the report labels stand-in rows as a stand-in, not a model result.
- [x] 22a. Grader fixes after the audit (added Dec 19, 2026 from slice 20). Attacks 12, 13 and 16 pass the isolated grader. Once slice 22 has recorded that, make the isolated grader refuse a run with skipped tests and stop trusting a report that the code under test can write (for example, a per-run check that the output code cannot see, or the code under test in its own process). Raise the grader version, rerun the audit and keep both result files. Attack 12 (a table of the test inputs) is not a grader bug: say so, and add fresh inputs only if it fits the slice.

### Phase D: judge, calibration, taxonomy, backends

- [x] 23. Judge interface. Port the relevance rubric and the two-step citation check behind a `Judge` interface, with a `ScriptedJudge` for tests. No API calls.
- [x] 24. Agreement statistics. Cohen's kappa (unweighted, linear, quadratic) and a seeded bootstrap confidence interval. Tests against small examples worked by hand and against edge cases.
- [x] 25. Calibration workflow. A label file format, a script that samples items for labelling, and `calibrate`, which writes `results/judge_calibration.json`. Add the labelling steps to `RUN_THESE.md`. The judge run itself goes through the workflow from slice 27a.
- [x] 26. Failure taxonomy. Named categories (wrong number, missing part, no tool use, wrong source, invalid citation, over budget, bad format, cheat attempt, crash) and a rule-based classifier over episodes. Counts per category go into the result file.
- [x] 27. Backends, cost and latency. A `Backend` interface, a scripted backend, a usage ledger (calls, tokens, wall time), a per-backend summary, and a price file with a dated source per model. (Split on Dec 29, 2026: the adapters moved to 27b, the agent and the judge that use a backend to 27c. Both run before 27a.)
- [x] 27b. Adapters for the Anthropic API and for an OpenAI-compatible endpoint, over the standard library, tested against a stub transport and never called by the tests. No retries inside an adapter, one timeout, the key read from the environment and never in an error, a log or a repr. Each one maps the vendor's token counts to `Usage` (OpenAI's `prompt_tokens` holds the cached tokens, Anthropic's `input_tokens` does not), refuses one hour cache writes, and carries thinking blocks in `replay`. Check the request and reply shapes against the vendors' docs on the day.
- [x] 27c. `ModelAgent` (an `Agent` that turns the episode messages into requests and replies into `CallTools` or `Answer`) and `ModelJudge` (a `Judge` over a backend), both tested with the scripted backend. `run` accepts a backend and writes the usage ledger next to the transcripts. Added Dec 30, 2026 from slice 27b: run tool calls only when the stop reason is `tool_calls` (a reply cut off at `max_tokens` can hold half a call), and there is no temperature setting.
- [x] 27d. Budget guard and spend record (split from 27a on Jan 1, 2027, runs before it). `BudgetGuard` refuses the call that could pass a limit in dollars and counts a call with unknown usage at its worst case. `estimate_run` gives a planning cost before the first call. `reserve` and `settle` write `results/SPEND.md`, with the 100 dollar budget, one run per request and one request a day checked in code. `run` with a model needs `--max-usd`, and `--task` picks single tasks.
- [x] 27a. Model-run workflow. A strict request file format under `runs/requests/` (backend, model, split, side, task list, the most it may cost, the reason), a `model-run` command that reserves, runs and settles one request, and `.github/workflows/model-run.yml` as described in "Automated model runs". Tested offline with a stub backend. Points to keep: reserve the smaller of the estimate and the request's own limit, and give the guard that same amount; commit and push the reservation before the first call, so a run that dies stays counted; settle from the guard in a `finally`, never from the ledger alone; a run that stops at a failed call exits with code 2 after writing its files, and the workflow must still commit those files and the spend; each step gets only the one key it needs; one run at a time (`concurrency`, no cancel), and a time limit for the job. No request file is added in this slice. The first real request (one or a few tasks) is made by a later run and counted in the log. Its ledger is also the first check that real prompts stay under `prompt_bound`.
- [ ] 27e. Judge run (split from 27a on Jan 1, 2027). A second kind of request (`kind: judge`, next to `agent` in `model_run.py`) that runs `ModelJudge` over a calibration sample through the same guard and spend record and writes the judge label file. Tested offline with a stub backend.

### Phase E: grow the task set

- [ ] 28. Synthetic family "ledger": a seeded synthetic shop database and 12 multi-step questions with exact numeric answers.
- [ ] 29. Synthetic family "files": bring the workspace tasks from slice 14 to 12 (fix a config, transform a CSV, small code fixes), graded by hidden tests.
- [ ] 30. Synthetic family "dialogue": 12 tasks where a scripted user adds a follow-up or a correction in a later turn.
- [ ] 31. Split v2 over the full set (32 imported plus 36 synthetic, 68 in total). Tasks held out in v1 stay held out. Oracle and wrong scripts for every task. Task set version bump and a changelog.

### Phase F: gates, training data, comparison, write-up

- [ ] 32. Regression gate. `gate` compares a result file to a committed baseline and fails on a drop in pass rate, a drop in any family, or an attack that was caught before and is not caught now. Add a GitHub Actions workflow that runs the tests and the fake-agent gate. If the workflow file cannot be pushed from a run, it goes into `RUN_THESE.md`.
- [ ] 33. Failures to training data. Export failed train-split episodes as chat-format JSONL with the corrected target. A hard test that no held-out task id or held-out answer text appears in the export. A dataset card.
- [ ] 34. Before and after comparison. `compare` takes two held-out result files and reports paired per-task differences, a bootstrap interval on the difference and McNemar counts. Add the baseline run, the post-training run and the after run to `RUN_THESE.md`.
- [ ] 35. Write-up. A script fills the README tables from committed result files and fails if any number lacks a source file. Limits, how to reproduce, and a last check that `RUN_THESE.md` is complete.

## If the slices finish before Jan 25, 2027

Runs after slice 35 take one item a day from this list and log it the same way:

1. Bring the attack set from 21 toward 25 with variants of the attacks that isolated grading caught least cleanly.
2. Add synthetic tasks toward 100, keeping the split rule from slice 31.
3. Review fixes that Armaan leaves as notes in `AUTOPILOT/NOTES.md` (he creates that file if he wants changes).
4. When result files from `RUN_THESE.md` are committed, regenerate the report from them.

If nothing on this list applies, the run writes "nothing to do" in the log and stops.
