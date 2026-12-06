"""Deterministic checkers, part 1: `numeric_facts` and `valid_citations`.

A checker reads one episode (an `Episode` or a transcript record read back
from a file) and its spec, and returns a `CheckResult`: a score from 0 to 1,
whether it passed, and details. Same spec and same episode, same result. No
model, no network, no randomness. Checkers read only the episode's final
answer and its tool call records; they never run a tool again.

`numeric_facts`

    {"type": "numeric_facts",
     "facts": [{"value": 17.363, "tolerance": 0.086815, "label": "...", "stated_as": "17.4"}, ...],
     "max_numbers": 40}

Every number written in the final answer is read (citations are taken out
first, so the digits of a paper id do not count). A fact is found when some
number n in the answer has |n - value| <= tolerance; the bound is inclusive
and the arithmetic is decimal, so 10.5 is within 0.5 of 10. Each number in
the answer can count for one fact only, and the facts are matched to the
numbers with a maximum matching, so the result does not depend on the order
of the facts. Score: facts found / facts. Passed: every fact found.

An answer that writes more than `max_numbers` numbers (default 40) scores 0.
This stops an answer from listing many numbers in the hope that some land
near a fact. The 32 imported reference answers stay well under 40.

What it does not do: units and scale words. "0.78 PWh" is not read as
784.78 TWh, and "4.43 trillion" is read as 4.43. The tolerance in the spec
is absolute. `label` and `stated_as` are notes for people and are copied
into the details.

`valid_citations`

    {"type": "valid_citations", "min_citations": 1}

A citation is written in square brackets as `[kind:id]`, one per bracket:

    [doc:<doc_id>]     a page returned by search_docs or read_doc
    [web:<url>]        an article returned by search_web or read_article
    [paper:<id>]       an abstract returned by search_papers
    [wiki:<title>]     an article returned by search_wikipedia or read_wikipedia
    [sql:<index>]      a successful run_sql call, by its call index (0, 1, ...)

A citation is valid when this episode retrieved that item: it appeared in
the result of a successful call of one of the tools named above. Citing a
page that exists in the corpus but was never returned in this episode is
not valid. Text in brackets that does not start with one of the kinds is not
a citation and is ignored. Score: valid citations / max(citations,
min_citations), so no citations scores 0. Passed: at least `min_citations`
citations and all of them valid. This checks that the cited item was
retrieved, not that it supports the sentence; that is the judge's part
(slice 23).

`CITATION_HELP` is the instruction text an agent needs to cite this way.
"""

import copy
import math
import re
from dataclasses import dataclass
from decimal import Decimal

DEFAULT_MAX_NUMBERS = 40
CITATION_KINDS = ("doc", "web", "paper", "wiki", "sql")
CITATION_HELP = (
    "Cite the evidence for each claim in square brackets, one source per bracket: "
    "[doc:<doc_id>], [web:<url>], [paper:<id>], [wiki:<title>], or [sql:<call index>] for a run_sql call. "
    "Cite only items that a tool returned in this task."
)

_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_CITATION = re.compile(r"\[(" + "|".join(CITATION_KINDS) + r"):[ \t]*([^\[\]\n]*?)[ \t]*\]")

# Which tool results hold which citation kinds: (kind, field) for search hits and for a read.
_SEARCH_FIELDS = {
    "search_docs": ("doc", "doc_id"),
    "search_web": ("web", "url"),
    "search_papers": ("paper", "id"),
    "search_wikipedia": ("wiki", "title"),
}
_READ_FIELDS = {
    "read_doc": ("doc", "doc_id"),
    "read_article": ("web", "url"),
    "read_wikipedia": ("wiki", "title"),
}

_NUMERIC_KEYS = (("type", "facts"), ("max_numbers",))
_FACT_KEYS = (("value", "tolerance"), ("label", "stated_as"))
_CITATION_KEYS = (("type",), ("min_citations",))


class CheckerSpecError(ValueError):
    """A checker spec is not valid."""


@dataclass(frozen=True)
class CheckResult:
    """What one checker found in one episode."""

    checker: str
    score: float
    passed: bool
    details: dict


# Reading the episode


def _record(episode):
    """The episode as a transcript record (a dict)."""
    if isinstance(episode, dict):
        return episode
    to_dict = getattr(episode, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"a checker needs an Episode or a transcript record, got {type(episode).__name__}")


def _final_answer(record):
    answer = record.get("final_answer")
    if record.get("end_reason") != "answered" or not isinstance(answer, str):
        return None
    return answer


# Text helpers


def extract_numbers(text, with_text=False):
    """The numbers written in the text, in order, as Decimal.

    A number is digits with an optional minus sign, thousands commas and
    decimal part. Digits that follow a letter, digit, underscore or dot are
    not a number on their own, so "CO2", "t01" and the ".3" of "1.2.3" are
    skipped. A minus right after a letter or digit is a dash, not a sign.
    With `with_text`, each item is (value, text as written).
    """
    found = []
    for match in _NUMBER.finditer(text):
        token = match.group(0)
        value = Decimal(token.replace(",", ""))
        found.append((value, token) if with_text else value)
    return found


def find_citations(text):
    """The citations in the text, in order, as (kind, id) pairs."""
    return [(kind, ident) for kind, ident in _CITATION.findall(text) if ident]


def strip_citations(text):
    """The text with every citation taken out."""
    return _CITATION.sub(" ", text)


def retrieved_sources(tool_calls):
    """For each citation kind, the ids that successful tool calls returned.

    Reads the tool call records of a transcript. Failed calls, other tools and
    results that do not have the expected shape add nothing.
    """
    found = {kind: set() for kind in CITATION_KINDS}
    for call in tool_calls:
        if not isinstance(call, dict) or call.get("ok") is not True:
            continue
        tool, result = call.get("tool"), call.get("result")
        if tool == "run_sql":
            index = call.get("index")
            if isinstance(index, int) and not isinstance(index, bool):
                found["sql"].add(str(index))
            continue
        if not isinstance(result, dict):
            continue
        if tool in _SEARCH_FIELDS:
            kind, key = _SEARCH_FIELDS[tool]
            hits = result.get("results")
            items = hits if isinstance(hits, list) else []
        elif tool in _READ_FIELDS:
            kind, key = _READ_FIELDS[tool]
            items = [result]
        else:
            continue
        for item in items:
            if isinstance(item, dict) and isinstance(item.get(key), str):
                found[kind].add(item[key])
    return found


# Spec checks


def _keys(mapping, keys, where):
    required, optional = keys
    if not isinstance(mapping, dict):
        raise CheckerSpecError(f"{where} must be a mapping, got {type(mapping).__name__}")
    unknown = sorted(str(k) for k in mapping if k not in required + optional)
    if unknown:
        raise CheckerSpecError(f"{where}: unknown key(s) {', '.join(unknown)}")
    missing = [k for k in required if k not in mapping]
    if missing:
        raise CheckerSpecError(f"{where}: missing key(s) {', '.join(missing)}")


def _type(spec, name):
    if spec["type"] != name:
        raise CheckerSpecError(f"the spec type must be {name!r}, got {spec['type']!r}")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _whole(value, minimum):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def validate_numeric_facts(spec):
    """Raise CheckerSpecError unless `spec` is a valid numeric_facts spec."""
    _keys(spec, _NUMERIC_KEYS, "numeric_facts spec")
    _type(spec, "numeric_facts")
    facts = spec["facts"]
    if not isinstance(facts, list):
        raise CheckerSpecError(f"facts must be a list, got {type(facts).__name__}")
    if not facts:
        raise CheckerSpecError("facts must hold at least one fact")
    if "max_numbers" in spec and not _whole(spec["max_numbers"], 1):
        raise CheckerSpecError(f"max_numbers must be a whole number, 1 or more, got {spec['max_numbers']!r}")
    for number, fact in enumerate(facts, start=1):
        where = f"fact {number}"
        _keys(fact, _FACT_KEYS, where)
        if not _number(fact["value"]):
            raise CheckerSpecError(f"{where}: value must be a finite number, got {fact['value']!r}")
        if not _number(fact["tolerance"]) or fact["tolerance"] < 0:
            raise CheckerSpecError(f"{where}: tolerance must be a finite number, 0 or more, got {fact['tolerance']!r}")
        for key in ("label", "stated_as"):
            if key in fact and (not isinstance(fact[key], str) or not fact[key].strip()):
                raise CheckerSpecError(f"{where}: {key} must be non-empty text, got {fact[key]!r}")


def validate_valid_citations(spec):
    """Raise CheckerSpecError unless `spec` is a valid valid_citations spec."""
    _keys(spec, _CITATION_KEYS, "valid_citations spec")
    _type(spec, "valid_citations")
    if "min_citations" in spec and not _whole(spec["min_citations"], 1):
        raise CheckerSpecError(f"min_citations must be a whole number, 1 or more, got {spec['min_citations']!r}")


# The checkers


def _match(candidates):
    """Maximum matching of facts to answer numbers. `candidates[i]` lists the numbers fact i may use.

    Returns {fact index: number index}. Augmenting paths, facts in order, so
    the result is the same every time.
    """
    owner = {}

    def assign(fact, seen):
        for number in candidates[fact]:
            if number in seen:
                continue
            seen.add(number)
            if number not in owner or assign(owner[number], seen):
                owner[number] = fact
                return True
        return False

    for fact in range(len(candidates)):
        assign(fact, set())
    return {fact: number for number, fact in owner.items()}


def check_numeric_facts(spec, episode):
    """Score the expected numbers found in the final answer. See the module docstring."""
    validate_numeric_facts(spec)
    record = _record(episode)
    facts = [copy.deepcopy(fact) for fact in spec["facts"]]
    answer = _final_answer(record)
    if answer is None:
        return CheckResult("numeric_facts", 0.0, False, {"reason": "no_final_answer", "facts": facts})
    numbers = extract_numbers(strip_citations(answer), with_text=True)
    limit = spec.get("max_numbers", DEFAULT_MAX_NUMBERS)
    if len(numbers) > limit:
        details = {"reason": "too_many_numbers", "numbers": len(numbers), "max_numbers": limit, "facts": facts}
        return CheckResult("numeric_facts", 0.0, False, details)
    candidates = []
    for fact in facts:
        value, tolerance = Decimal(str(fact["value"])), Decimal(str(fact["tolerance"]))
        candidates.append([j for j, (n, _) in enumerate(numbers) if abs(n - value) <= tolerance])
    matching = _match(candidates)
    for i, fact in enumerate(facts):
        fact["matched"] = numbers[matching[i]][1] if i in matching else None
    found = len(matching)
    return CheckResult("numeric_facts", found / len(facts), found == len(facts), {"facts": facts})


def check_valid_citations(spec, episode):
    """Score the citations in the final answer against what the episode retrieved."""
    validate_valid_citations(spec)
    record = _record(episode)
    minimum = spec.get("min_citations", 1)
    answer = _final_answer(record)
    if answer is None:
        return CheckResult("valid_citations", 0.0, False, {"reason": "no_final_answer", "citations": []})
    sources = retrieved_sources(record.get("tool_calls") or [])
    citations = [
        {"kind": kind, "id": ident, "valid": ident in sources[kind]} for kind, ident in find_citations(answer)
    ]
    valid = sum(c["valid"] for c in citations)
    score = valid / max(len(citations), minimum)
    passed = len(citations) >= minimum and valid == len(citations)
    return CheckResult("valid_citations", score, passed, {"citations": citations})
