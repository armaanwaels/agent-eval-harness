"""Import the orchestrator eval tasks into tasks/energy/v1.yaml.

Usage, from the repository root:

    python scripts/import_orchestrator_tasks.py \
        --source data/orchestrator/tasks_fdb7aeb.yaml \
        --repository armaanwaels/multi-agent-research-orchestrator \
        --commit fdb7aeb737dd4f2755e6163f50142f5ec0e8e7fb \
        --source-path evals/tasks.yaml \
        --out tasks/energy/v1.yaml --check

The work is done by agent_eval_harness.import_orchestrator.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_eval_harness.import_orchestrator import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
