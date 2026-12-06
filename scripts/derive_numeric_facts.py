"""Derive numeric_facts checkers from the SQL checks of the energy tasks.

Usage, from anywhere:

    python scripts/derive_numeric_facts.py           # write tasks/energy/v1.numeric_facts.json
    python scripts/derive_numeric_facts.py --check   # compare the committed file, write nothing

Exits 0 when the file was written or is up to date, 1 when --check finds it
missing or different, and 2 when a fact cannot be derived.

The work and the rule are in agent_eval_harness.derive_facts.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_eval_harness.derive_facts import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(root=ROOT))
