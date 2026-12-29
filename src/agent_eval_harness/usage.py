"""Token usage, prices, the usage ledger and the per-backend summary (slice 27).

Usage
-----

`Usage` holds the token counts of one model call in four kinds that never
overlap: `input_tokens` (not cached), `cache_write_tokens`,
`cache_read_tokens` and `output_tokens` (reasoning tokens included, vendors
bill them as output). The prompt length is the sum of the first three.
Vendors count differently: Anthropic's `input_tokens` leaves cached tokens
out, OpenAI's `prompt_tokens` holds them. Each adapter turns its vendor's
numbers into these four.

Prices
------

`config/prices.yaml` lists models by backend and model name, each with the
URL and date its prices were read. A model has one or more tiers, by the
prompt length of the single call: the first tier whose `up_to_prompt_tokens`
is not below the prompt length prices the whole call. The last tier has no
limit (null). Tiers are needed because some models charge more for long
prompts, so cost has to be worked out call by call and not from token totals.

`call_cost` returns an exact `Decimal` in dollars. A model that is not in the
file, or a token kind with a null price, raises `PriceError`: an unknown price
is never counted as free. Not covered: batch discounts, regional uplifts, one
hour cache writes, and fees that are not per token.

The ledger
----------

`UsageLedger(path)` records one entry per model call and writes it to a new
JSONL file before the next call starts, so a run that dies still shows what
it spent. An entry (`LEDGER_KEYS`) holds the backend, the model asked for,
the model that answered, the role of the request, whether it worked, the
exception type if not, the usage and the wall time. No request or reply text
and no error message is kept.

`usage` is null when the call gave none. That means unknown, not zero: a call
that timed out may still be billed.

The summary
-----------

`summarize_usage(entries, prices)` gives one row per backend and model:

- `calls`, `failed`, `calls_without_usage`, `tokens` per kind.
- `wall_time_s`: the sum over all calls. `latency_s`: p50, p95 (nearest rank)
  and max over the calls that worked, null when none did.
- `cost_usd`: the exact sum as text, failed calls with known usage included,
  or null when a call has no price (`cost_problem` says why).
- `cost_complete`: true only when every call has a usage and a price. When it
  is false and there is a cost, that cost is a lower bound.
"""

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from .tasks import _StrictLoader

PRICES_FORMAT = "agent-eval-harness/prices"
PRICES_VERSION = 1
PER_TOKENS = 1_000_000
LEDGER_FORMAT = "agent-eval-harness/usage"
LEDGER_VERSION = 1
TOKEN_KINDS = ("input_tokens", "cache_write_tokens", "cache_read_tokens", "output_tokens")
PRICE_OF = {
    "input_tokens": "input",
    "cache_write_tokens": "cache_write",
    "cache_read_tokens": "cache_read",
    "output_tokens": "output",
}
LEDGER_KEYS = ("format", "format_version", "index", "backend", "model", "served_model", "role", "ok", "error",
               "usage", "duration_s")
_FILE_KEYS = ("format", "format_version", "currency", "per_tokens", "models")
_MODEL_KEYS = ("backend", "model", "source", "read_on", "read_by", "tiers")
_TIER_KEYS = ("up_to_prompt_tokens", *PRICE_OF.values())


class PriceError(ValueError):
    """The price file is wrong, or a call has no known price."""


class LedgerError(ValueError):
    """A usage ledger does not follow the format."""


def _is_whole(value, least=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _is_text(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Usage:
    """Token counts of one call. The four kinds do not overlap."""

    input_tokens: int
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        for kind in TOKEN_KINDS:
            if not _is_whole(getattr(self, kind)):
                raise ValueError(f"{kind} must be a whole number, 0 or more, got {getattr(self, kind)!r}")

    @property
    def prompt_tokens(self):
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens

    def to_dict(self):
        return asdict(self)


# Prices


@dataclass(frozen=True)
class ModelPrices:
    """The prices of one model. `tiers` is ((limit or None, {price name: Decimal or None}), ...)."""

    source: str
    read_on: date
    read_by: str
    tiers: tuple


def _exact_keys(value, keys, where):
    if not isinstance(value, dict):
        raise PriceError(f"{where} must be a mapping")
    wrong = sorted(map(str, set(value) ^ set(keys)))
    if wrong:
        raise PriceError(f"{where}: missing or unknown key(s): {', '.join(wrong)}")


def _price(value, where):
    if value is None:
        return None
    try:
        price = Decimal(str(value))
    except InvalidOperation:
        price = None
    if price is None or not price.is_finite() or price < 0:
        raise PriceError(f"{where} must be a price of 0 or more, or null, got {value!r}")
    return price


def _tiers(value, where):
    if not isinstance(value, list) or not value:
        raise PriceError(f"{where}: tiers must be a non-empty list")
    tiers, below = [], 0
    for number, tier in enumerate(value, 1):
        at = f"{where} tier {number}"
        _exact_keys(tier, _TIER_KEYS, at)
        limit = tier["up_to_prompt_tokens"]
        if (limit is None) != (number == len(value)):
            raise PriceError(f"{at}: up_to_prompt_tokens must be null in the last tier and only there")
        if limit is not None:
            if not _is_whole(limit, 1):
                raise PriceError(f"{at}: up_to_prompt_tokens must be a whole number, 1 or more")
            if limit <= below:
                raise PriceError(f"{at}: the limits must rise from tier to tier")
            below = limit
        tiers.append((limit, {name: _price(tier[name], f"{at}: {name}") for name in PRICE_OF.values()}))
    return tuple(tiers)


def parse_prices(text, source="<prices>"):
    """{(backend, model): ModelPrices} from the text of a price file."""
    try:
        data = yaml.load(text, Loader=_StrictLoader)
    except (yaml.YAMLError, ValueError) as error:
        raise PriceError(f"{source}: invalid YAML: {error}") from error
    _exact_keys(data, _FILE_KEYS, source)
    expected = {"format": PRICES_FORMAT, "format_version": PRICES_VERSION, "currency": "USD", "per_tokens": PER_TOKENS}
    for key, value in expected.items():
        if type(data[key]) is not type(value) or data[key] != value:
            raise PriceError(f"{source}: {key} must be {value!r}, got {data[key]!r}")
    if not isinstance(data["models"], list) or not data["models"]:
        raise PriceError(f"{source}: models must be a non-empty list")
    prices = {}
    for number, entry in enumerate(data["models"], 1):
        where = f"{source}: model {number}"
        _exact_keys(entry, _MODEL_KEYS, where)
        for key in ("backend", "model", "read_by"):
            if not _is_text(entry[key]):
                raise PriceError(f"{where}: {key} must be non-empty text")
        if not _is_text(entry["source"]) or not entry["source"].startswith("https://"):
            raise PriceError(f"{where}: source must be the https URL of the price page")
        if not isinstance(entry["read_on"], date) or isinstance(entry["read_on"], datetime):
            raise PriceError(f"{where}: read_on must be a date such as 2026-12-29")
        key = (entry["backend"], entry["model"])
        if key in prices:
            raise PriceError(f"{where}: {'/'.join(key)} is listed twice")
        prices[key] = ModelPrices(entry["source"], entry["read_on"], entry["read_by"], _tiers(entry["tiers"], where))
    return prices


def read_prices(path):
    """Read and check a price file."""
    return parse_prices(Path(path).read_text(encoding="utf-8"), str(path))


def call_cost(prices, backend, model, usage):
    """The exact cost of one call in dollars, a Decimal. Raises PriceError when a price it needs is unknown."""
    if (backend, model) not in prices:
        raise PriceError(f"no price for {backend}/{model} in the price file")
    tiers = prices[(backend, model)].tiers
    tier = next(rates for limit, rates in tiers if limit is None or usage.prompt_tokens <= limit)
    total = Decimal(0)
    for kind, name in PRICE_OF.items():
        tokens = getattr(usage, kind)
        if not tokens:
            continue
        if tier[name] is None:
            raise PriceError(f"the {name} price of {backend}/{model} is not known")
        total += tokens * tier[name]
    return total / PER_TOKENS


# The ledger


def _entry_problem(entry, index):
    """A message if a ledger entry is not valid, else None."""
    if not isinstance(entry, dict) or tuple(entry) != LEDGER_KEYS:
        return f"must be an object with the keys {', '.join(LEDGER_KEYS)} in that order"
    if entry["format"] != LEDGER_FORMAT or entry["format_version"] != LEDGER_VERSION:
        return f"not a usage ledger of format version {LEDGER_VERSION}"
    if not _is_whole(entry["index"]) or entry["index"] != index:
        return f"index must be {index}, got {entry['index']!r}"
    for key in ("backend", "model", "role"):
        if not _is_text(entry[key]):
            return f"{key} must be non-empty text"
    for key in ("served_model", "error"):
        if entry[key] is not None and not _is_text(entry[key]):
            return f"{key} must be null or non-empty text"
    if entry["ok"] is not (entry["error"] is None):
        return "ok must be true with no error, or false with one"
    if entry["usage"] is not None:
        if not isinstance(entry["usage"], dict) or tuple(entry["usage"]) != TOKEN_KINDS:
            return f"usage must be null or hold {', '.join(TOKEN_KINDS)}"
        if not all(_is_whole(count) for count in entry["usage"].values()):
            return "usage must hold whole numbers, 0 or more"
    seconds = entry["duration_s"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        return "duration_s must be a number, 0 or more"
    return None


class UsageLedger:
    """The record of every model call of one run. With a path, each entry is on disk before `record` returns."""

    def __init__(self, path=None):
        self._path = None if path is None else Path(path)
        self._lines = []
        if self._path is not None:
            self._path.open("x", encoding="utf-8").close()

    @property
    def entries(self):
        """Fresh copies of the entries, in call order."""
        return [json.loads(line) for line in self._lines]

    def record(self, backend, model, served_model, role, usage, duration_s, error=None):
        """Add one call. `usage` is a Usage, or None when it is not known. `error` is the exception type or None."""
        values = (LEDGER_FORMAT, LEDGER_VERSION, len(self._lines), backend, model, served_model, role, error is None,
                  error, None if usage is None else usage.to_dict(), duration_s)
        entry = dict(zip(LEDGER_KEYS, values, strict=True))
        problem = _entry_problem(entry, len(self._lines))
        if problem:
            raise LedgerError(problem)
        line = json.dumps(entry, allow_nan=False)
        self._lines.append(line)
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as out:
                out.write(line + "\n")


def read_ledger(path):
    """Read and check a ledger file. Returns the entries, in call order."""
    entries = []
    for index, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise LedgerError(f"{path}: line {index + 1}: not JSON ({error.msg})") from error
        problem = _entry_problem(entry, index)
        if problem:
            raise LedgerError(f"{path}: line {index + 1}: {problem}")
        entries.append(entry)
    return entries


# The summary


def _rank(ordered, percent):
    """Nearest-rank percentile of a sorted list, None when it is empty."""
    return ordered[math.ceil(percent * len(ordered) / 100) - 1] if ordered else None


def _summary_row(backend, model, entries, prices):
    known = [Usage(**e["usage"]) for e in entries if e["usage"] is not None]
    times = sorted(e["duration_s"] for e in entries if e["ok"])
    cost, problem = None, None
    try:
        cost = sum((call_cost(prices, backend, model, usage) for usage in known), Decimal(0))
    except PriceError as error:
        problem = str(error)
    return {
        "backend": backend,
        "model": model,
        "calls": len(entries),
        "failed": sum(not e["ok"] for e in entries),
        "calls_without_usage": len(entries) - len(known),
        "tokens": {kind: sum(getattr(usage, kind) for usage in known) for kind in TOKEN_KINDS},
        "wall_time_s": math.fsum(e["duration_s"] for e in entries),
        "latency_s": {"p50": _rank(times, 50), "p95": _rank(times, 95), "max": times[-1] if times else None},
        "cost_usd": None if cost is None else f"{cost.normalize():f}",
        "cost_complete": cost is not None and len(known) == len(entries),
        "cost_problem": problem,
    }


def summarize_usage(entries, prices):
    """One row per backend and model, sorted by name. Reads nothing but the entries and the prices."""
    groups = {}
    for entry in entries:
        groups.setdefault((entry["backend"], entry["model"]), []).append(entry)
    return [_summary_row(*key, groups[key], prices) for key in sorted(groups)]


def _seconds(value):
    return "n/a" if value is None else f"{value:.2f} s"


def render_usage(rows):
    """Lines for the terminal, all read from the summary rows."""
    lines = []
    for row in rows:
        if row["cost_usd"] is None:
            cost = f"cost unknown ({row['cost_problem']})"
        elif row["cost_complete"]:
            cost = f"cost {row['cost_usd']} USD"
        else:
            cost = f"cost at least {row['cost_usd']} USD, {row['calls_without_usage']} call(s) gave no usage"
        tokens = ", ".join(f"{kind.removesuffix('_tokens')} {count}" for kind, count in row["tokens"].items())
        latency = row["latency_s"]
        lines += [
            f"{row['backend']}/{row['model']}: {row['calls']} calls, {row['failed']} failed, {cost}",
            f"  tokens: {tokens}",
            f"  time: {_seconds(row['wall_time_s'])} in all, p50 {_seconds(latency['p50'])}, "
            f"p95 {_seconds(latency['p95'])}, max {_seconds(latency['max'])}",
        ]
    return "\n".join(lines) or "no model calls"
