# Task files

One folder per task family, one file per version: `tasks/<family>/v<version>.yaml`.
A changed task means a new version file. Old versions stay as they are.

## Task files so far

| File | Tasks | Origin | Checker type |
|---|---|---|---|
| `energy/v1.yaml` | 32 | imported from the orchestrator, commit `fdb7aeb` | `reference_answer` |

`energy/v1.yaml` is written by `scripts/import_orchestrator_tasks.py` from the source copy in
`data/orchestrator/` (see the README there). Do not edit it by hand. The test suite rebuilds it
and checks that the bytes match.

How the orchestrator keys were mapped:

| Orchestrator key | Here |
|---|---|
| `question` | `prompt`, unchanged |
| `sources` | `tools` (below) and one `source:<type>` tag per source, in the same order |
| `reference` | `checker.reference` |
| `checks` (`sql`, `expect`) | `checker.sql_checks`, an empty list when there are none |

| Source type | Tools |
|---|---|
| `sql` | `run_sql` |
| `docs` | `search_docs`, `read_doc` |
| `web` | `search_web`, `read_article` |
| `arxiv` | `search_papers` |
| `wikipedia` | `search_wikipedia`, `read_wikipedia` |

The checker type `reference_answer` holds the reference answer and the SQL checks. It grades
nothing. The SQL checks test the reference answers against the data, not an agent's answer.

`energy/v1.numeric_facts.json` turns those SQL checks into `numeric_facts` checkers that do grade
an agent's answer: 43 facts on the 16 tasks that have SQL checks, each with its value, tolerance,
the SQL it came from and the number as the reference states it. It is written by
`scripts/derive_numeric_facts.py` (rule in `src/agent_eval_harness/derive_facts.py`) and records the
sha256 of `energy/v1.yaml`. The test suite derives it again and checks that the bytes match.
Slice 10 combines these with citation and trace checkers in a new version of the task file.

## Checkers that grade an answer

In `src/agent_eval_harness/checkers.py`. Each returns a score from 0 to 1, passed or not, and details.

| Type | Settings | Passes when |
|---|---|---|
| `numeric_facts` | `facts`: list of `{value, tolerance}` (optional `label`, `stated_as`); `max_numbers` (default 40) | every fact has its own number in the final answer within its tolerance, and the answer has at most `max_numbers` numbers |
| `valid_citations` | `min_citations` (default 1) | the final answer has at least `min_citations` citations such as `[doc:solar]` or `[sql:0]`, and each names an item a tool returned in this episode |

## Format (schema version 1)

```yaml
schema_version: 1
family: example
version: 1
provenance:            # default for every task in this file
  origin: synthetic
  note: Written by hand as a format example.
tasks:
  - id: example-001
    prompt: How many orders were placed in March?
    tools: [run_sql]
    checker:
      type: numeric_facts
      facts: [{value: 42, tolerance: 0}]
  - id: example-002
    prompt: Which region grew fastest, and by how much?
    tools: [run_sql, search_docs]
    checker:
      type: numeric_facts
      facts: [{value: 12.5, tolerance: 0.05, label: "growth of the fastest region, in percent"}]
    tags: ["source:sql", "source:docs"]
    provenance:        # replaces the file default for this task
      origin: imported
      repository: example-owner/example-repo
      commit: "0123abc"
      path: evals/tasks.yaml
```

The example above is loaded by a test, so it cannot drift from the code.

## Keys

File level:

| Key | Needed | Meaning |
|---|---|---|
| `schema_version` | yes | Must be `1`. |
| `family` | yes | Family name. Lower case letters, digits and underscores. |
| `version` | yes | Version of this task set. A whole number, 1 or more. |
| `provenance` | no | Default provenance for every task in the file. |
| `tasks` | yes | A list with at least one task. |

Each task:

| Key | Needed | Meaning |
|---|---|---|
| `id` | yes | Unique id. Up to 80 letters, digits, dots, dashes and underscores. Safe to use as a file name. |
| `prompt` | yes | The text the agent sees. Kept exactly as written. |
| `tools` | yes | Names of the tools the agent may call. May be an empty list. |
| `checker` | yes | A mapping with `type` and the settings of that checker. Grader side only. |
| `tags` | no | Short labels such as `source:sql`. Not shown to the agent. |
| `provenance` | no | Replaces the file default. Every task must end up with one. |

Provenance:

| Key | Needed | Meaning |
|---|---|---|
| `origin` | yes | `synthetic` or `imported`. |
| `repository` | if imported | Where the task was read from. Not allowed for synthetic tasks. |
| `commit` | if imported | The commit it was read at, 7 to 40 hex digits, in quotes. Not allowed for synthetic tasks. |
| `path` | no | File path inside that repository. |
| `note` | no | Free text. |

## What the loader refuses

The loader is `agent_eval_harness.tasks`. It stops at the first problem and names the file and the task.

- A key that is not in the tables above. A typo such as `promt` is an error, not a task without a prompt.
- A missing key.
- The same id twice, in one file or across files loaded together.
- The same key twice in one YAML mapping. Plain YAML would keep the last one without a word.
- Wrong types. YAML reads `id: 001` and `commit: 1234567` as numbers, so put them in quotes.
- Inside `checker`: dates, numbers that are not finite and keys that are not text. Only data that JSON can hold is allowed, so tasks can be hashed and stored.

## What the loader does not check yet

- That each tool exists. The tool registry arrives with slice 5.
- That the checker type exists and accepts its settings. Each checker checks its own settings when it runs (slice 9); the checker registry that checks them at load time arrives with slice 10.

## Who may see what

The checker can hold reference answers. `Task.agent_view()` returns the id, family, version, prompt and tools, and nothing else. That is the only form of a task an agent may be given. `Task.to_dict()` holds everything and is for the grader side.
