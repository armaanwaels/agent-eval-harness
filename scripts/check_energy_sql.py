"""Build the energy database in a temporary folder and rerun every SQL check.

Usage, from anywhere:

    python scripts/check_energy_sql.py

With no arguments it checks data/energy/owid_energy.csv against tasks/energy/v1.yaml.
It prints one line per failed check and a summary, and exits 0 when every check
passes, 1 when a check fails and 2 when the snapshot or a task file is wrong.

The work is done by agent_eval_harness.energy_data.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_eval_harness.energy_data import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(root=ROOT))
