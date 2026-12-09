"""Write or check the fixed train and held-out split.

Usage, from anywhere:

    python scripts/make_split.py           # write splits/v1.json if it does not exist
    python scripts/make_split.py --check   # compare the committed file, write nothing

Exits 0 when the file was written or is up to date, 1 when --check finds it
missing or different, and 2 on an error, including when splits/v1.json
already exists (a committed split is never rewritten).

The rule is in agent_eval_harness.splits.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_eval_harness.splits import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(root=ROOT))
