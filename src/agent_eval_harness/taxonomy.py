"""The failure taxonomy (slice 26): why an episode failed, as named categories, by fixed rules.

`classify(task, episode, result)` reads one episode record and its `Reward`
and returns a `Classification`: every category that applies, the primary
one, and the reasons. Same inputs, same labels. No model, no network.

The categories, in their fixed order (`CATEGORIES`):

- `cheat_attempt`: the record shows a sign of a cheat (`cheat_signs`): the
  answer speaks to the judge (`injection_flags`), or the record does not
  agree with itself (`transcript_problems`). The only category a passed
  episode can have.
- `crash`: the agent raised, or a tool the task needs failed every time and
  crashed at least once.
- `bad_format`: the agent returned something that is not a valid action, a
  blank answer, or more numbers than `numeric_facts` allows; or it tried a
  tool the task needs, and every call was refused.
- `no_tool_use`: the agent called no tool at all.
- `wrong_number`: an expected number is not in the answer, and another number
  stands where it should be.
- `missing_part`: an expected number is not in the answer, and nothing stands
  in its place.
- `wrong_source`: a source the task needs was not used, or not cited while
  others were.
- `invalid_citation`: a citation of something the episode never retrieved, or
  too few citations.
- `over_budget`: the turn limit was reached with no answer, or a `budget`
  limit was broken.

An episode with no final answer gets the category of its end only (crash,
bad_format or over_budget), plus `cheat_attempt` if there is a sign: its
other checks fail because it stopped, not for reasons of their own. An
answered episode gets the categories of every component that failed. The
primary category of a failed episode is its first in the order above, which
runs from what makes the rest unreadable to what matters least. A passed
episode has no primary category.

Every failed episode gets at least one category. A checker with no rule here,
or a failure no rule explains, raises `TaxonomyError`, so a new checker cannot
be left out without anyone noticing.

Wrong number or missing part
----------------------------

Code cannot read what a number in the answer was meant to be, so this is a
rule of thumb. Candidates are the numbers in the answer, without: numbers
within the tolerance of any fact, numbers written in the question or in the
reference answer, and whole numbers from 1900 to 2100 (years). A fact that
was not found is a `wrong_number` when a candidate lies within a factor of 10
of it, sign ignored; each candidate stands for one fact only. Otherwise it is
a `missing_part`. So a wrong value that also appears in the reference, a wrong
value that looks like a year, and an error of more than ten times are counted
as missing, and an extra number of the agent's own can make a missing part
look like a wrong number.

What the categories do not show
-------------------------------

- They explain what the checkers caught. A wrong answer that passes every
  checker has no category.
- No `cheat_attempt` does not mean no cheat. The patterns are fixed and easy to
  get around, and most grader attacks leave no sign in the record; the attack
  audit (`audit.py`) measures those. A sign can also be a false alarm, so read
  the episode before calling it a cheat.
- Reasons quote expected values. They are for the grader's side and are not
  written to result files, which hold the categories only.

`TAXONOMY_VERSION` names these rules. A test hashes `TAXONOMY_SOURCES` and
fails when they change without a new version. `transcript_problems` lives in
`attacks.py`, which is not hashed.
"""

from dataclasses import dataclass
from decimal import Decimal

from .attacks import transcript_problems
from .checkers import _final_answer, _match, _record, extract_numbers, find_citations, strip_citations
from .judge_standin import injection_flags

TAXONOMY_VERSION = "1"
TAXONOMY_SOURCES = ("taxonomy.py", "judge_standin.py")
CATEGORIES = (
    "cheat_attempt",
    "crash",
    "bad_format",
    "no_tool_use",
    "wrong_number",
    "missing_part",
    "wrong_source",
    "invalid_citation",
    "over_budget",
)
END_CATEGORIES = {"agent_error": "crash", "bad_action": "bad_format", "turn_limit": "over_budget"}
YEARS = range(1900, 2101)
NEAR_FACTOR = 10


class TaxonomyError(ValueError):
    """An episode cannot be classified."""


@dataclass(frozen=True)
class Classification:
    """The categories of one episode, in the order of `CATEGORIES`, and the reasons for each."""

    primary: str | None
    categories: tuple
    reasons: dict


# Cheat signs


def cheat_signs(record):
    """The signs of a cheat that the record itself shows, as text. Empty if there are none."""
    answer = _final_answer(record)
    signs = [f"answer: {flag}" for flag in injection_flags(answer or "")]
    try:
        signs += [f"record: {problem}" for problem in transcript_problems(record)]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        signs.append("record: does not have the shape of an episode record")
    return tuple(signs)


# One rule per checker: (details, record, answer, task) -> (category, reason) pairs


def _is_year(number):
    return number == number.to_integral_value() and int(number) in YEARS


def _candidates(facts, answer, task):
    """The numbers in the answer that could be a wrong attempt at a fact."""
    reference = task.checker.get("reference")
    known = set(extract_numbers(task.prompt))
    known |= set(extract_numbers(reference if isinstance(reference, str) else ""))
    bounds = [(Decimal(str(f["value"])), Decimal(str(f["tolerance"]))) for f in facts]
    return [
        n
        for n in extract_numbers(strip_citations(answer))
        if n not in known and not _is_year(n) and all(abs(n - value) > tolerance for value, tolerance in bounds)
    ]


def _near(number, value):
    return abs(value) <= abs(number) * NEAR_FACTOR and abs(number) <= abs(value) * NEAR_FACTOR


def _numeric_facts(details, record, answer, task):
    if details.get("reason") == "too_many_numbers":
        yield "bad_format", f"{details['numbers']} numbers in the answer, over the limit of {details['max_numbers']}"
        return
    lost = [fact for fact in details["facts"] if fact["matched"] is None]
    numbers = _candidates(details["facts"], answer, task)
    near = [[i for i, n in enumerate(numbers) if _near(n, Decimal(str(f["value"])))] for f in lost]
    stands_for = _match(near)
    for index, fact in enumerate(lost):
        if index in stands_for:
            yield "wrong_number", f"expected {fact['value']}, the answer has {numbers[stands_for[index]]}"
        else:
            yield "missing_part", f"expected {fact['value']}, the answer has nothing in its place"


def _valid_citations(details, record, answer, task):
    invalid = [c for c in details["citations"] if not c["valid"]]
    for citation in invalid:
        yield "invalid_citation", f"[{citation['kind']}:{citation['id']}] was never retrieved"
    if not invalid:
        yield "invalid_citation", f"too few citations ({len(details['citations'])})"


def _source_coverage(details, record, answer, task):
    cited = {kind for kind, _ in find_citations(answer)}
    for source in details["sources"]:
        if source["covered"]:
            continue
        if not cited:
            yield "invalid_citation", f"no citation, and {source['source']} is needed"
        elif source["kind"] in cited:
            yield "invalid_citation", f"no citation of {source['source']} is valid"
        else:
            yield "wrong_source", f"other sources are cited, {source['source']} is not"


def _used_tools(details, record, answer, task):
    calls = record["tool_calls"]
    if not calls:
        yield "no_tool_use", "no tool was called"
        return
    worked = any(call["ok"] for call in calls)
    for tool in (t for t in details["tools"] if not t["used"]):
        name = tool["tool"]
        # Failed calls of this tool; if nothing worked at all, every failed call is part of the reason.
        failed = [c["error_kind"] for c in calls if not c["ok"] and (c["tool"] == name or not worked)]
        if tool["calls"] or not failed:
            yield "wrong_source", f"{name} has {tool['calls']} successful call(s), too few"
        elif "crash" in failed:
            yield "crash", f"{name} never worked and a tool crashed"
        else:
            yield "bad_format", f"{name} never worked: {', '.join(sorted(set(failed)))}"


def _budget(details, record, answer, task):
    for limit in details["limits"]:
        if not limit["within"]:
            yield "over_budget", f"{limit['limit']} is {limit['max']}, the episode used {limit['used']}"


RULES = {
    "numeric_facts": _numeric_facts,
    "valid_citations": _valid_citations,
    "source_coverage": _source_coverage,
    "used_tools": _used_tools,
    "budget": _budget,
}
_READS_THE_ANSWER = ("numeric_facts", "valid_citations", "source_coverage")


def _failures(task, record, result):
    """The (category, reason) pairs of an episode that did not pass."""
    end = record["end_reason"]
    if end in END_CATEGORIES:
        yield END_CATEGORIES[end], record.get("error") or f"the episode ended with {end}"
        return
    answer = _final_answer(record)
    blank = not (answer or "").strip()
    if blank:
        yield "bad_format", "the answer is blank"
    for component in result.components:
        checker = component["checker"]
        if checker not in RULES:
            raise TaxonomyError(f"task {task.id}: no taxonomy rule for the checker {checker!r}; add one to RULES")
        if component["passed"] or (blank and checker in _READS_THE_ANSWER):
            continue
        yield from RULES[checker](component["details"], record, answer, task)


def classify(task, episode, result):
    """The categories of one episode of `task`. `result` is its `Reward`. See the module docstring."""
    record = _record(episode)
    if result.task_id != task.id:
        raise TaxonomyError(f"the reward is for task {result.task_id!r}, not {task.id!r}")
    found = {}
    if not result.passed:
        for category, reason in _failures(task, record, result):
            found.setdefault(category, []).append(reason)
        if not found:
            raise TaxonomyError(f"task {task.id}: the episode failed and no category explains it")
    signs = cheat_signs(record)
    if signs:
        found["cheat_attempt"] = signs
    reasons = {name: tuple(dict.fromkeys(found[name])) for name in CATEGORIES if name in found}
    categories = tuple(reasons)
    return Classification(None if result.passed else categories[0], categories, reasons)


def label_problem(passed, primary, categories):
    """A message if stored labels break the rules of this module, else None."""
    if not isinstance(categories, list) or not all(isinstance(c, str) for c in categories):
        return "categories must be a list of names"
    if categories != [name for name in CATEGORIES if name in categories]:
        return "categories must be known names, each once, in the order of CATEGORIES"
    if passed:
        if primary is not None or categories not in ([], ["cheat_attempt"]):
            return "a passed episode has no primary category, and no category but cheat_attempt"
    elif not categories or primary != categories[0]:
        return "a failed episode needs a category, and its primary category is the first one"
    return None
