"""Command line entry point.

Only `--version` exists so far. The `run`, `score` and later commands are
added by the slices listed in AUTOPILOT/PLAN.md.
"""

import argparse

from agent_eval_harness import __version__

PROG = "agent-eval-harness"


def build_parser():
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Multi-turn agent evaluation harness.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit",
    )
    return parser


def main(argv=None):
    """Run the command line. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"{PROG} {__version__}")
        return 0
    parser.print_help()
    return 0
