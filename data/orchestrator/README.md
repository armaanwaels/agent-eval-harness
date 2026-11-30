# Orchestrator task file (source copy)

`tasks_fdb7aeb.yaml` is an unchanged copy of `evals/tasks.yaml` from
[armaanwaels/multi-agent-research-orchestrator](https://github.com/armaanwaels/multi-agent-research-orchestrator)
at commit `fdb7aeb737dd4f2755e6163f50142f5ec0e8e7fb`.

- sha256: `bf6f5e7092ebb6496d35e04ac91f25e8fc0c26e133ac9c8f71584bc5e7743fec`
- Licence: MIT, copyright 2026 Armaan Waels (the `LICENSE` file of that repository).
- The reference answers in it quote figures from Our World in Data (CC BY 4.0) and the
  U.S. Energy Information Administration (U.S. government work), as described in that
  repository. The energy CSV that the SQL checks run against is in `data/energy/`.

It is kept here so that `tasks/energy/v1.yaml` can be rebuilt and checked offline:

```
python scripts/import_orchestrator_tasks.py \
    --source data/orchestrator/tasks_fdb7aeb.yaml \
    --repository armaanwaels/multi-agent-research-orchestrator \
    --commit fdb7aeb737dd4f2755e6163f50142f5ec0e8e7fb \
    --source-path evals/tasks.yaml \
    --out tasks/energy/v1.yaml --check
```

The test suite runs the same check. Do not edit this copy. A newer source means a new
copy with its own commit in the file name and a new task file version.
