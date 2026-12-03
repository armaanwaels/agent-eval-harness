"""Fetch the Wikipedia pages the 4 Wikipedia energy tasks need into data/wikipedia/.

Usage, from the repository root, on a machine with network access:

    python scripts/snapshot_wikipedia.py

It writes one JSON file per page and a SHA256SUMS file, and prints each page's
revision id and the licence the API states. It exits 0 on success and 1 on
any error, and then writes nothing. It never writes into a folder that
already has files; pass --out to write somewhere else.

The work is done by agent_eval_harness.wikipedia.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_eval_harness.wikipedia import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(root=ROOT))
