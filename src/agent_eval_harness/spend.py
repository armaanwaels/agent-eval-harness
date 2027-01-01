"""The budget guard, the cost estimate of a run, and results/SPEND.md (slice 27d).

The guard
---------

`BudgetGuard(backend, prices, limit)` is a backend that keeps a run under a
limit in dollars. Before each call it works out what the call could cost at
most (`worst_case`) and refuses it with `BudgetExceeded` when that and the
money already counted would pass the limit. A refused call is never sent. Put
the guard outside the `MeteredBackend`, so it is not in the ledger either.

- The prompt length is not known before a call. `prompt_bound` takes one token
  per byte of everything that is sent, plus `PROMPT_OVERHEAD` for what the
  vendor adds around tools. Real text has fewer tokens than bytes. This has not
  been checked against a live API yet; the first ledger will show it.
- The whole prompt counts at the dearest prompt price, and the output at
  `max_output_tokens`, in the dearest price tier the call can land in.
- After the call its real cost is counted. A call with unknown usage (an
  error, a timeout, an interrupt) counts at its worst case, since it may be
  billed.
- A model with any unknown price is refused when the guard is made.

Not covered: a call billed above the standard price (an adapter stops the run
there, but that one call may cost more than its worst case here), and another
program that spends on the same key.

The estimate
------------

`estimate_run` is the planning number for a run, made before its first call.
It takes each task's real first request and assumes the episode uses every
turn, every reply reaches the output limit, and the agent makes the tool calls
its budget allows, all in the first turn with full results. It is high for a
normal run, and not a bound: the runner does not stop an agent that calls more
tools. The guard is the bound.

results/SPEND.md
----------------

One table for the whole project. A run has two lines:

- `reserved`, written before the run starts (`reserve`), with the most the run
  may cost. It is refused when the running total and this amount would pass
  `PROJECT_BUDGET`, when the request was reserved before, or when another
  request was reserved on the same day.
- `settled`, written after the run (`settle`), with the calls, the tokens and
  the money counted by the guard.

A reservation counts in full until it is settled, so a run that dies, or whose
ledger was cut off, can only make the total too high. Lines are only added. A
settlement is never refused for being too high, because the money is gone.
`No usage` is the number of calls that gave no token counts. They are in `USD`
at their worst case and in no token column. `Total` is the running total after
the line.

`read_spend` checks the whole file, totals included, and refuses one that was
changed by hand, so a broken file stops all later runs until a person looks.
"""

import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path

from .backends import BackendError
from .episode import DEFAULT_MAX_OBSERVATION_CHARS, DEFAULT_MAX_TURNS
from .reward import BUDGET
from .usage import PER_TOKENS, PRICE_OF, TOKEN_KINDS, PriceError, Usage, call_cost

PROJECT_BUDGET = Decimal(100)
PROMPT_OVERHEAD = 2000  # tokens
COUNTS = ("calls", "no_usage", *TOKEN_KINDS)
HEADER = """# Model API spend

Written by the code in `src/agent_eval_harness/spend.py`, which explains the columns. Do not edit it: a changed file is \
refused and stops all model runs. A reserved line counts in full until the same request has a settled line. \
The last total is the spend of the whole project so far, in US dollars, and may not pass 100.

| Date | Request | Entry | Model | Calls | No usage | Input | Cache write | Cache read | Output | USD | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
_MODEL = re.compile(r"[^\s|/]+/[^\s|]+")
_USD = re.compile(r"[0-9]+(\.[0-9]+)?")


class SpendError(ValueError):
    """The spend file is wrong, or a run may not start."""


class BudgetExceeded(BackendError):
    """The next call could pass the limit. It was not sent."""


def usd(amount):
    """A Decimal as plain text, with no exponent and no zeros at the end."""
    return f"{amount.normalize():f}"


def _is_amount(value):
    return isinstance(value, Decimal) and value.is_finite() and value >= 0


# The guard and the estimate


def prompt_bound(request):
    """A number of tokens that the prompt of `request` stays under."""
    sent = json.dumps([request.system, request.messages, request.tools, request.schema])  # ASCII, so bytes = length
    return len(sent) + PROMPT_OVERHEAD


def worst_case(prices, backend, model, prompt_tokens, output_tokens):
    """The most a call can cost with a prompt up to `prompt_tokens` and a reply up to `output_tokens`."""
    if (backend, model) not in prices:
        raise PriceError(f"no price for {backend}/{model} in the price file")
    costs = []
    for limit, rates in prices[(backend, model)].tiers:
        missing = [name for name in PRICE_OF.values() if rates[name] is None]
        if missing:
            raise PriceError(f"the {missing[0]} price of {backend}/{model} is not known, so a run has no upper limit")
        prompt_rate = max(rates["input"], rates["cache_write"], rates["cache_read"])
        costs.append(prompt_tokens * prompt_rate + output_tokens * rates["output"])
        if limit is not None and prompt_tokens <= limit:
            break
    return max(costs) / PER_TOKENS


class BudgetGuard:
    """A backend that refuses the call that could pass `limit`. `spent` is the money counted so far."""

    def __init__(self, backend, prices, limit):
        if not _is_amount(limit) or limit == 0:
            raise ValueError("the limit must be an amount in dollars above 0")
        self.name = backend.name
        self.model = backend.model
        self.limit = limit
        self.spent = Decimal(0)
        self._backend = backend
        self._prices = prices
        worst_case(prices, self.name, self.model, 0, 0)  # an unknown price shows up here, not in the middle of a run

    def complete(self, request):
        worst = worst_case(self._prices, self.name, self.model, prompt_bound(request), request.max_output_tokens)
        if self.spent + worst > self.limit:
            raise BudgetExceeded(f"the next call could cost {usd(worst)} USD and {usd(self.limit - self.spent)} USD of the "
                                 f"{usd(self.limit)} USD limit is left")
        usage = None
        try:
            reply = self._backend.complete(request)
            usage = reply.usage
            return reply
        except BackendError as error:
            usage = error.usage
            raise
        finally:  # an interrupted call may be billed too
            self.spent += worst if usage is None else call_cost(self._prices, self.name, self.model, usage)


def estimate_run(first_requests, prices, backend, model, max_turns=DEFAULT_MAX_TURNS,
                 tool_calls=BUDGET["max_tool_calls"], result_chars=DEFAULT_MAX_OBSERVATION_CHARS):
    """The planning cost of one episode per first request, in dollars. See the module docstring."""
    if not first_requests:
        raise ValueError("no request to estimate")
    total = Decimal(0)
    for request in first_requests:
        prompt = prompt_bound(request)
        for turn in range(max_turns):
            total += worst_case(prices, backend, model, prompt, request.max_output_tokens)
            prompt += request.max_output_tokens + (tool_calls * result_chars if turn == 0 else 0)
    return total


# results/SPEND.md


def _add(rows, row):
    """Add `row` to `rows`, or raise when it cannot follow them."""
    last_day = rows[-1]["day"] if rows else row["day"]
    if row["day"] < last_day:
        raise SpendError(f"{row['day']} is before the last line of the spend file, {last_day}")
    same = [old for old in rows if old["request"] == row["request"]]
    if row["entry"] == "reserved":
        if same:
            raise SpendError(f"request {row['request']} is already in the spend file; a request runs once")
        if any(old["entry"] == "reserved" and old["day"] == row["day"] for old in rows):
            raise SpendError(f"another request was reserved on {row['day']}; one request a day")
    elif [old["entry"] for old in same] != ["reserved"]:
        raise SpendError(f"request {row['request']} has no open reservation")
    elif same[0]["model"] != row["model"]:
        raise SpendError(f"request {row['request']} was reserved for {same[0]['model']}, not {row['model']}")
    rows.append(row)


def spend_total(rows):
    """Dollars spent so far: every settled run, and every open reservation in full."""
    settled = {row["request"] for row in rows if row["entry"] == "settled"}
    return sum((row["usd"] for row in rows if row["entry"] == "settled" or row["request"] not in settled), Decimal(0))


def _line(row, total):
    counts = ["-"] * len(COUNTS) if row["counts"] is None else [str(row["counts"][key]) for key in COUNTS]
    cells = [row["day"].isoformat(), row["request"], row["entry"], row["model"], *counts, usd(row["usd"]), usd(total)]
    return f"| {' | '.join(cells)} |"


def _parse_line(line):
    cells = line.removeprefix("| ").removesuffix(" |").split(" | ")
    if len(cells) != len(COUNTS) + 6:
        raise SpendError("not a line of the table")
    day, request, entry, model, *counts, amount, _ = cells
    if entry not in ("reserved", "settled") or not _NAME.fullmatch(request) or not _MODEL.fullmatch(model):
        raise SpendError("the request, the entry or the model is not valid")
    if entry == "reserved":
        counts = None
    elif all(re.fullmatch("[0-9]+", count) for count in counts):
        counts = dict(zip(COUNTS, map(int, counts), strict=True))
        if counts["no_usage"] > counts["calls"]:
            raise SpendError("more calls without usage than calls")
    else:
        raise SpendError("a settled line needs its counts")
    if not _USD.fullmatch(amount):
        raise SpendError("USD is not an amount")
    try:
        day = date.fromisoformat(day)
    except ValueError:
        raise SpendError("the date is not valid") from None
    return {"day": day, "request": request, "entry": entry, "model": model, "counts": counts, "usd": Decimal(amount)}


def read_spend(path):
    """Read and check the spend file. Returns its rows, none when there is no file."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_bytes().decode("utf-8")
    if not text.startswith(HEADER) or not text.endswith("\n"):
        raise SpendError(f"{path}: the head of the file was changed, or its last line is cut off")
    rows = []
    for number, line in enumerate(text[len(HEADER):].splitlines(), 1):
        try:
            _add(rows, _parse_line(line))
            if line != _line(rows[-1], spend_total(rows)):
                raise SpendError("the total or the layout is not what the code writes")
        except SpendError as error:
            raise SpendError(f"{path}: table line {number}: {error}") from None
    return rows


def _append(path, rows, row):
    _add(rows, row)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = "" if path.exists() else HEADER
    with path.open("a", encoding="utf-8", newline="\n") as out:
        out.write(start + _line(row, spend_total(rows)) + "\n")


def reserve(path, day, request, backend, model, amount):
    """Write down the most a run may cost, before it starts. Raises SpendError when it may not start."""
    if not _NAME.fullmatch(request):
        raise SpendError(f"the request name {request!r} must be lower case letters, digits, dots, dashes or underscores")
    if not _MODEL.fullmatch(f"{backend}/{model}"):
        raise SpendError("the backend and the model must be names without spaces")
    if not _is_amount(amount) or amount == 0:
        raise SpendError("the amount must be in dollars, above 0")
    rows = read_spend(path)
    total = spend_total(rows)
    if total + amount > PROJECT_BUDGET:
        raise SpendError(f"{usd(total)} USD are counted so far, and {usd(amount)} more would pass the budget of "
                         f"{usd(PROJECT_BUDGET)} USD")
    _append(path, rows, {"day": day, "request": request, "entry": "reserved", "model": f"{backend}/{model}",
                         "counts": None, "usd": amount})


def settle(path, day, request, entries, spent):
    """Write down what a reserved run used: its ledger `entries` and the `spent` of its guard."""
    if not _is_amount(spent):
        raise SpendError("the amount must be in dollars, 0 or more")
    rows = read_spend(path)
    model = next((row["model"] for row in rows if row["request"] == request), None)
    if model is None:
        raise SpendError(f"request {request} has no open reservation")
    other = {f"{entry['backend']}/{entry['model']}" for entry in entries} - {model}
    if other:
        raise SpendError(f"request {request} was reserved for {model}, not {', '.join(sorted(other))}")
    known = [Usage(**entry["usage"]) for entry in entries if entry["usage"] is not None]
    counts = {"calls": len(entries), "no_usage": len(entries) - len(known),
              **{kind: sum(getattr(usage, kind) for usage in known) for kind in TOKEN_KINDS}}
    _append(path, rows, {"day": day, "request": request, "entry": "settled", "model": model, "counts": counts, "usd": spent})
