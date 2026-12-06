"""Derive `numeric_facts` checkers from the SQL checks of the imported energy tasks.

16 of the 32 imported tasks have SQL checks: a query and the value it must
return. Each SQL check becomes one fact of a `numeric_facts` checker for
that task, so the agent's answer is graded on the same numbers the reference
answer was checked against. 43 SQL checks give 43 facts.

The rule for one SQL check with expected value e:

1. Find the numbers written in the reference answer that e rounds to: a
   number r written with d decimal places where |r - e| <= 0.5 * 10^-d.
   "17.4" is a rounding of 17.363, "0.1" of 0.113, "4,520" of 4519.79.
2. Take the closest one (the first one on a tie). Call it `stated_as`. If
   there is none, the reference does not state the number and derivation
   stops with an error, so a fact never asks for more than the reference
   gives.
3. tolerance = max(0.5 * 10^-d, REL_TOL * |e|), with REL_TOL = 0.5%. The
   first term accepts an answer as precise as the reference. The second
   lets a precise value be rounded a little: 785 TWh for 784.78.

Last, the reference answer must pass the checker derived from it, or
derivation stops with an error. This catches two facts that would need the
same written number.

The result is committed as `tasks/energy/v1.numeric_facts.json` with the
path and sha256 of the task file it came from, so it can be reviewed fact by
fact. `scripts/derive_numeric_facts.py` writes it; `--check` compares it with
a fresh derivation and the test suite does the same. The task file itself is
not changed.
"""

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

from .checkers import (
    DEFAULT_MAX_NUMBERS,
    CheckerSpecError,
    check_numeric_facts,
    extract_numbers,
    strip_citations,
    validate_numeric_facts,
)
from .tasks import load_task_file

DERIVED_FORMAT = "agent-eval-harness/derived-checkers"
DERIVED_VERSION = 1
REL_TOL = Decimal("0.005")
TASK_FILE = Path("tasks") / "energy" / "v1.yaml"
OUTPUT_FILE = Path("tasks") / "energy" / "v1.numeric_facts.json"
RULE = (
    "One fact per SQL check. stated_as is the number in the reference answer closest to the expected value "
    "among those the value rounds to. tolerance = max(half a unit in the last place of stated_as, "
    "0.5% of the expected value). The reference answer passes every derived checker."
)

_FILE_KEYS = ("format", "format_version", "source", "rule", "checkers")
_SOURCE_KEYS = ("task_file", "sha256")


class DerivationError(ValueError):
    """A task's SQL checks cannot be turned into facts by the rule."""


class DerivedFileError(ValueError):
    """A derived checker file is not valid."""


def _half_unit(token):
    plain = token.replace(",", "")
    places = len(plain.split(".", 1)[1]) if "." in plain else 0
    return Decimal(5) / Decimal(10) ** (places + 1)


def _decimal_to_json(value):
    return float(value)


def derive_numeric_facts(task):
    """The numeric_facts spec for one task, or None when it has no SQL checks."""
    checks = task.checker.get("sql_checks") or []
    if not checks:
        return None
    reference = task.checker["reference"]
    written = extract_numbers(strip_citations(reference), with_text=True)
    facts = []
    for check in checks:
        expect = Decimal(str(check["expect"]))
        roundings = [
            (abs(number - expect), position, token)
            for position, (number, token) in enumerate(written)
            if abs(number - expect) <= _half_unit(token)
        ]
        if not roundings:
            raise DerivationError(
                f"{task.id}: the reference states no number that {check['expect']} rounds to ({check['sql']})"
            )
        _, _, token = min(roundings)
        tolerance = max(_half_unit(token), REL_TOL * abs(expect))
        facts.append(
            {
                "value": check["expect"],
                "tolerance": _decimal_to_json(tolerance),
                "label": check["sql"],
                "stated_as": token,
            }
        )
    spec = {"type": "numeric_facts", "facts": facts, "max_numbers": DEFAULT_MAX_NUMBERS}
    reference_episode = {"final_answer": reference, "tool_calls": [], "end_reason": "answered"}
    if not check_numeric_facts(spec, reference_episode).passed:
        raise DerivationError(f"{task.id}: the reference does not pass its own derived facts")
    return spec


def derive_file_data(task_file, root):
    """The derived checker file for one task file, as plain data."""
    task_file, root = Path(task_file), Path(root)
    checkers = {}
    for task in load_task_file(task_file).tasks:
        spec = derive_numeric_facts(task)
        if spec is not None:
            checkers[task.id] = spec
    return {
        "format": DERIVED_FORMAT,
        "format_version": DERIVED_VERSION,
        "source": {
            "task_file": task_file.resolve().relative_to(root.resolve()).as_posix(),
            "sha256": hashlib.sha256(task_file.read_bytes()).hexdigest(),
        },
        "rule": RULE,
        "checkers": checkers,
    }


def render(data):
    """The file text: indented JSON with a final newline."""
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _keys(mapping, keys, where):
    if not isinstance(mapping, dict):
        raise DerivedFileError(f"{where} must be a mapping")
    unknown = sorted(str(k) for k in mapping if k not in keys)
    if unknown:
        raise DerivedFileError(f"{where}: unknown key(s) {', '.join(unknown)}")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise DerivedFileError(f"{where}: missing key(s) {', '.join(missing)}")


def load_derived_checkers(path):
    """Read a derived checker file. Returns {task id: spec}, every spec checked."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DerivedFileError(f"{path}: not JSON ({exc.msg})") from exc
    _keys(data, _FILE_KEYS, str(path))
    if data["format"] != DERIVED_FORMAT:
        raise DerivedFileError(f"{path}: format must be {DERIVED_FORMAT!r}, got {data['format']!r}")
    version = data["format_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != DERIVED_VERSION:
        raise DerivedFileError(f"{path}: format_version must be {DERIVED_VERSION}, got {version!r}")
    _keys(data["source"], _SOURCE_KEYS, f"{path}: source")
    if not isinstance(data["checkers"], dict):
        raise DerivedFileError(f"{path}: checkers must be a mapping of task id to spec")
    for task_id, spec in data["checkers"].items():
        try:
            validate_numeric_facts(spec)
        except CheckerSpecError as exc:
            raise DerivedFileError(f"{path}: {task_id}: {exc}") from exc
    return data["checkers"]


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(description="Derive numeric_facts checkers from the energy SQL checks.")
    parser.add_argument("--check", action="store_true", help="compare the committed file, write nothing")
    args = parser.parse_args(argv)
    root = Path(root) if root else Path.cwd()
    output = root / OUTPUT_FILE
    try:
        text = render(derive_file_data(root / TASK_FILE, root))
    except (DerivationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    count = text.count('"stated_as"')
    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT_FILE.as_posix()} is missing or out of date; run scripts/derive_numeric_facts.py")
            return 1
        print(f"{OUTPUT_FILE.as_posix()} is up to date ({count} facts)")
        return 0
    output.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT_FILE.as_posix()} ({count} facts)")
    return 0
