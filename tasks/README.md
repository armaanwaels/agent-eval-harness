# Task files

One folder per task family, one file per version: `tasks/<family>/v<version>.yaml`.
A changed task means a new version file. Old versions stay as they are.

No task files are here yet. The 32 imported tasks arrive with slice 3 of `AUTOPILOT/PLAN.md`.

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
      expected: [42]
  - id: example-002
    prompt: Which region grew fastest, and by how much?
    tools: [run_sql, search_docs]
    checker:
      type: numeric_facts
      expected: [12.5]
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
- That the checker type exists and accepts its settings. The checker registry arrives with slices 9 and 10.

## Who may see what

The checker can hold reference answers. `Task.agent_view()` returns the id, family, version, prompt and tools, and nothing else. That is the only form of a task an agent may be given. `Task.to_dict()` holds everything and is for the grader side.
