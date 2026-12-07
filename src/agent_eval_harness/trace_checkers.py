"""Deterministic checkers, part 2: trace checkers `used_tools`, `source_coverage` and `budget`.

Same contract as `checkers.py`: a spec and an episode (an `Episode` or a
transcript record) in, a `CheckResult` out, same input same result.

`used_tools`

    {"type": "used_tools", "tools": ["run_sql", "search_docs"], "min_calls": 1}

Each named tool needs at least `min_calls` (default 1) successful calls in
the episode. Failed calls do not count. Score: tools used / tools named.
Passed: every tool used. This grades the trace, not the answer, so it does
not need a final answer.

`source_coverage`

    {"type": "source_coverage", "sources": ["sql", "docs"]}

A source is covered when the final answer holds at least one valid citation
of that source's kind (see `valid_citations` in `checkers.py`):
sql `[sql:...]`, docs `[doc:...]`, web `[web:...]`, arxiv `[paper:...]`,
wikipedia `[wiki:...]`. Retrieving from a source without citing it does not
count, and neither does citing an item this episode never retrieved. Score:
sources covered / sources named. Passed: every source covered. Needs an
answer (`end_reason` "answered"). `task_sources(task)` reads the sources
from a task's `source:<name>` tags.

`budget`

    {"type": "budget", "max_turns": 6, "max_tool_calls": 10, "max_failed_calls": 0}

At least one of the three limits. Turns are the record's `turns`; tool calls
and failed calls are counted from its tool call records. Score 1 when the
episode is within every limit given, else 0. A limit of 0 is allowed for
tool calls and failed calls. Does not need an answer.
"""

from .checkers import (
    CheckerSpecError,
    CheckResult,
    _final_answer,
    _keys,
    _record,
    _type,
    _whole,
    find_citations,
    retrieved_sources,
)

SOURCE_CITATION_KINDS = {"sql": "sql", "docs": "doc", "web": "web", "arxiv": "paper", "wikipedia": "wiki"}
BUDGET_LIMITS = ("max_turns", "max_tool_calls", "max_failed_calls")

_USED_TOOLS_KEYS = (("type", "tools"), ("min_calls",))
_COVERAGE_KEYS = (("type", "sources"), ())
_BUDGET_KEYS = (("type",), BUDGET_LIMITS)


def task_sources(task):
    """The source names in a task's `source:<name>` tags, in tag order."""
    return [tag.split(":", 1)[1] for tag in task.tags if tag.startswith("source:")]


def _name_list(spec, key, what):
    names = spec[key]
    if not isinstance(names, list):
        raise CheckerSpecError(f"{key} must be a list, got {type(names).__name__}")
    if not names:
        raise CheckerSpecError(f"{key} must hold at least one {what}")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise CheckerSpecError(f"{key}: each {what} must be non-empty text, got {name!r}")
    seen = set()
    for name in names:
        if name in seen:
            raise CheckerSpecError(f"{key}: {name!r} is named twice")
        seen.add(name)


def _successful_calls(record):
    calls = record.get("tool_calls") or []
    return [c for c in calls if isinstance(c, dict) and c.get("ok") is True and isinstance(c.get("tool"), str)]


# Spec checks


def validate_used_tools(spec):
    """Raise CheckerSpecError unless `spec` is a valid used_tools spec."""
    _keys(spec, _USED_TOOLS_KEYS, "used_tools spec")
    _type(spec, "used_tools")
    _name_list(spec, "tools", "tool name")
    if "min_calls" in spec and not _whole(spec["min_calls"], 1):
        raise CheckerSpecError(f"min_calls must be a whole number, 1 or more, got {spec['min_calls']!r}")


def validate_source_coverage(spec):
    """Raise CheckerSpecError unless `spec` is a valid source_coverage spec."""
    _keys(spec, _COVERAGE_KEYS, "source_coverage spec")
    _type(spec, "source_coverage")
    _name_list(spec, "sources", "source")
    for name in spec["sources"]:
        if name not in SOURCE_CITATION_KINDS:
            known = ", ".join(SOURCE_CITATION_KINDS)
            raise CheckerSpecError(f"sources: unknown source {name!r}; known sources: {known}")


def validate_budget(spec):
    """Raise CheckerSpecError unless `spec` is a valid budget spec."""
    _keys(spec, _BUDGET_KEYS, "budget spec")
    _type(spec, "budget")
    if not any(key in spec for key in BUDGET_LIMITS):
        raise CheckerSpecError(f"a budget spec needs at least one of {', '.join(BUDGET_LIMITS)}")
    for key in BUDGET_LIMITS:
        minimum = 1 if key == "max_turns" else 0
        if key in spec and not _whole(spec[key], minimum):
            raise CheckerSpecError(f"{key} must be a whole number, {minimum} or more, got {spec[key]!r}")


# The checkers


def check_used_tools(spec, episode):
    """Score the named tools that have enough successful calls."""
    validate_used_tools(spec)
    record = _record(episode)
    minimum = spec.get("min_calls", 1)
    calls = _successful_calls(record)
    tools = []
    for name in spec["tools"]:
        count = sum(1 for c in calls if c["tool"] == name)
        tools.append({"tool": name, "calls": count, "used": count >= minimum})
    used = sum(t["used"] for t in tools)
    return CheckResult("used_tools", used / len(tools), used == len(tools), {"tools": tools})


def check_source_coverage(spec, episode):
    """Score the named sources that the final answer cites with a valid citation."""
    validate_source_coverage(spec)
    record = _record(episode)
    answer = _final_answer(record)
    if answer is None:
        return CheckResult("source_coverage", 0.0, False, {"reason": "no_final_answer"})
    retrieved = retrieved_sources(record.get("tool_calls") or [])
    cited = {(kind, ident) for kind, ident in find_citations(answer) if ident in retrieved[kind]}
    sources = []
    for name in spec["sources"]:
        kind = SOURCE_CITATION_KINDS[name]
        sources.append({"source": name, "kind": kind, "covered": any(k == kind for k, _ in cited)})
    covered = sum(s["covered"] for s in sources)
    return CheckResult("source_coverage", covered / len(sources), covered == len(sources), {"sources": sources})


def check_budget(spec, episode):
    """1 when the episode is within every limit given, else 0."""
    validate_budget(spec)
    record = _record(episode)
    turns = record.get("turns")
    if not _whole(turns, 0):
        return CheckResult("budget", 0.0, False, {"reason": "bad_record"})
    calls = [c for c in record.get("tool_calls") or [] if isinstance(c, dict)]
    used = {
        "max_turns": turns,
        "max_tool_calls": len(calls),
        "max_failed_calls": sum(1 for c in calls if c.get("ok") is not True),
    }
    limits = [
        {"limit": key, "max": spec[key], "used": used[key], "within": used[key] <= spec[key]}
        for key in BUDGET_LIMITS
        if key in spec
    ]
    within = all(limit["within"] for limit in limits)
    return CheckResult("budget", 1.0 if within else 0.0, within, {"limits": limits})
