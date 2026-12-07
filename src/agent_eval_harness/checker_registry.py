"""The checker registry: one place that knows every deterministic checker, and its version.

`run_checker(spec, episode)` picks the checker by `spec["type"]`, checks the
settings and returns its `CheckResult`. `check_task(task, episode)` does the
same with the task's own checker. `validate_spec(spec)` checks settings
without an episode, so task files can be checked when they are loaded.

Specs are plain data: a dict, with lists inside. `Task.checker` is a
read-only copy (mapping proxies and tuples), so `check_task` passes
`Task.to_dict()["checker"]`, and `run_checker` refuses anything that is not
a dict.

`reference_answer`, the type of the imported energy tasks, is not here. It
holds a reference text for the judge (slice 23); the deterministic parts of
those tasks are the derived `numeric_facts` and the trace checkers.

`composite`

    {"type": "composite",
     "components": [{"weight": 2, "check": {"type": "numeric_facts", ...}},
                    {"weight": 1, "check": {"type": "valid_citations"}}]}

Score: the weighted mean of the component scores, weights finite and above
0. Passed: every component passed. A composite cannot hold another
composite, which keeps specs flat and easy to read. The details list every
component with its checker, weight, score, passed and details.

`CHECKER_VERSION` names the checker code. Rewards with the same version
come from the same code: a test hashes `CHECKER_SOURCES` and fails when they
change without a new version.
"""

import math

from .checkers import (
    CheckerSpecError,
    CheckResult,
    _keys,
    _type,
    check_numeric_facts,
    check_valid_citations,
    validate_numeric_facts,
    validate_valid_citations,
)
from .trace_checkers import (
    check_budget,
    check_source_coverage,
    check_used_tools,
    validate_budget,
    validate_source_coverage,
    validate_used_tools,
)

CHECKER_VERSION = "1"
CHECKER_SOURCES = ("checkers.py", "trace_checkers.py", "checker_registry.py")

NOT_DETERMINISTIC = {
    "reference_answer": "reference_answer is graded by the judge (slice 23), not by a deterministic checker",
}

_COMPOSITE_KEYS = (("type", "components"), ())
_COMPONENT_KEYS = (("weight", "check"), ())


def _validate_composite(spec):
    _keys(spec, _COMPOSITE_KEYS, "composite spec")
    _type(spec, "composite")
    components = spec["components"]
    if not isinstance(components, list):
        raise CheckerSpecError(f"components must be a list, got {type(components).__name__}")
    if not components:
        raise CheckerSpecError("components must hold at least one component")
    for number, component in enumerate(components, start=1):
        where = f"component {number}"
        _keys(component, _COMPONENT_KEYS, where)
        weight = component["weight"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise CheckerSpecError(f"{where}: weight must be a finite number above 0, got {weight!r}")
        check = component["check"]
        if isinstance(check, dict) and check.get("type") == "composite":
            raise CheckerSpecError(f"{where}: a composite cannot be inside a composite")
        try:
            validate_spec(check)
        except CheckerSpecError as exc:
            raise CheckerSpecError(f"{where}: {exc}") from None


def _check_composite(spec, episode):
    _validate_composite(spec)
    parts = []
    for component in spec["components"]:
        result = run_checker(component["check"], episode)
        parts.append(
            {
                "checker": result.checker,
                "weight": component["weight"],
                "score": result.score,
                "passed": result.passed,
                "details": result.details,
            }
        )
    total = sum(p["weight"] for p in parts)
    score = min(1.0, max(0.0, sum(p["weight"] * p["score"] for p in parts) / total))
    passed = all(p["passed"] for p in parts)
    return CheckResult("composite", score, passed, {"components": parts})


CHECKERS = {
    "numeric_facts": (validate_numeric_facts, check_numeric_facts),
    "valid_citations": (validate_valid_citations, check_valid_citations),
    "used_tools": (validate_used_tools, check_used_tools),
    "source_coverage": (validate_source_coverage, check_source_coverage),
    "budget": (validate_budget, check_budget),
    "composite": (_validate_composite, _check_composite),
}


def _entry(spec):
    if not isinstance(spec, dict):
        raise CheckerSpecError(
            f"a checker spec must be plain data (a dict), got {type(spec).__name__}; "
            "for a task use Task.to_dict()['checker']"
        )
    kind = spec.get("type")
    if not isinstance(kind, str):
        raise CheckerSpecError(f"a checker spec needs a text type, got {kind!r}")
    if kind in NOT_DETERMINISTIC:
        raise CheckerSpecError(NOT_DETERMINISTIC[kind])
    if kind not in CHECKERS:
        raise CheckerSpecError(f"unknown checker type {kind!r}; known types: {', '.join(sorted(CHECKERS))}")
    return CHECKERS[kind]


def validate_spec(spec):
    """Raise CheckerSpecError unless `spec` is a valid spec of a registered checker."""
    validate, _ = _entry(spec)
    validate(spec)


def run_checker(spec, episode):
    """Run the checker that `spec["type"]` names on one episode."""
    _, check = _entry(spec)
    return check(spec, episode)


def check_task(task, episode):
    """Run a task's own checker on one episode, with the spec as plain data."""
    return run_checker(task.to_dict()["checker"], episode)
