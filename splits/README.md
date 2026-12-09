# Splits

One file per split version: `splits/v<version>.json`. A split puts every task on one side:

- `train`: failures may become training data, and rewards may be used in a training loop.
- `heldout`: used only to measure, before and after training.

A committed split file never changes. A changed task, a new task or a changed rule means a new
split version in a new file. Tasks held out in one version stay held out in the next (from split v2,
slice 31).

## Split v1

`v1.json` covers the 32 tasks of `tasks/energy/v1.yaml`: 20 train and 12 held out. It is written by
`scripts/make_split.py` (rule in `src/agent_eval_harness/splits.py`), and the test suite makes it again
and checks that the bytes match. The rule, in short:

1. Strata: each `source:<type>` tag, and `numeric_facts` for the 16 tasks with derived facts.
2. 12 tasks (3/8 of 32) are held out.
3. 1000 candidate splits, candidate k ordering the tasks by sha256 of `"12:<k>:<task id>"` and holding
   out the first 12. The candidate with the smallest total distance from 3/8 of each stratum wins.

The counts per stratum are in the file under `strata`. The 4 `source:wikipedia` tasks are split 2 and 2,
so 2 held-out tasks cannot run offline until the Wikipedia snapshot is committed (step 1 in
`AUTOPILOT/RUN_THESE.md`).

## Content hashes

Each task row has `content_sha256`: the sha256 of the task's full data (prompt, tools, checker with the
reference answer, provenance, tags) and its derived `numeric_facts` checker, as canonical JSON.
`content_sha256` at the top covers every row's id, side and hash. If a task or its facts change, loading
the split fails and names the task.

## Loading one side

`load_side("train", "splits/v1.json", root)` checks the split against the task and facts files it names,
then returns only the train tasks and their facts. It holds no held-out id (the other side's ids are kept
only as hashes, so a held-out task asked for by name is refused with a clear message). Training code
should get its tasks this way.

This is a boundary in code, not a security boundary: the held-out answers are in this repository, so
anything with the repository can read them. Keeping the agent under test away from them is the job of
the isolated grader (slices 16 and 17).
