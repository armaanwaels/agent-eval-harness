"""Tests for token usage, the price file, the usage ledger and the per-backend summary."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from agent_eval_harness import usage as usage_module
from agent_eval_harness.usage import (
    LEDGER_KEYS,
    TOKEN_KINDS,
    LedgerError,
    PriceError,
    Usage,
    UsageLedger,
    call_cost,
    parse_prices,
    read_ledger,
    read_prices,
    render_usage,
    summarize_usage,
)

ROOT = Path(__file__).resolve().parents[1]

# Invented prices, chosen so the arithmetic can be done by hand.
PRICES = """\
format: agent-eval-harness/prices
format_version: 1
currency: USD
per_tokens: 1000000
models:
  - backend: made-up
    model: tiered
    source: https://example.com/prices
    read_on: 2026-12-29
    read_by: test
    tiers:
      - {up_to_prompt_tokens: 1000, input: "1", cache_write: "1.25", cache_read: "0.1", output: "5"}
      - {up_to_prompt_tokens: null, input: "2", cache_write: "2.5", cache_read: "0.2", output: "10"}
  - backend: made-up
    model: flat
    source: https://example.com/prices
    read_on: 2026-12-29
    read_by: test
    tiers:
      - {up_to_prompt_tokens: null, input: 0.3, cache_write: null, cache_read: 0.03, output: 3}
"""


def _prices(text=PRICES):
    return parse_prices(text, "prices")


# Usage


def test_prompt_tokens_adds_the_three_input_kinds():
    assert Usage(10, 20, 30, 40).prompt_tokens == 60
    assert Usage(input_tokens=1, output_tokens=2).to_dict() == {
        "input_tokens": 1, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 2,
    }
    assert tuple(Usage(1, 2, 3, 4).to_dict()) == TOKEN_KINDS


@pytest.mark.parametrize("bad", [-1, 1.0, True, None, "3"])
@pytest.mark.parametrize("kind", TOKEN_KINDS)
def test_usage_refuses_a_count_that_is_not_a_whole_number(kind, bad):
    counts = {"input_tokens": 1, "output_tokens": 1, kind: bad}
    with pytest.raises(ValueError, match=kind):
        Usage(**counts)


# Prices


def test_cost_by_hand():
    # 100*1 + 200*1.25 + 300*0.1 + 400*5 = 2380 dollars per million
    assert call_cost(_prices(), "made-up", "tiered", Usage(100, 200, 300, 400)) == Decimal("0.00238")


@pytest.mark.parametrize("usage, cost", [
    (Usage(input_tokens=1000, output_tokens=0), "0.001"),
    (Usage(input_tokens=1001, output_tokens=0), "0.002002"),
    # cached tokens count towards the prompt length, and the whole call pays the higher tier
    (Usage(1, 500, 500, 10), "0.001452"),
    # output tokens do not
    (Usage(input_tokens=1000, output_tokens=5000), "0.026"),
])
def test_the_tier_is_chosen_by_the_prompt_of_the_call(usage, cost):
    assert call_cost(_prices(), "made-up", "tiered", usage) == Decimal(cost)


def test_a_price_written_as_a_plain_number_is_exact():
    assert call_cost(_prices(), "made-up", "flat", Usage(input_tokens=3, output_tokens=0)) == Decimal("0.0000009")


def test_an_unknown_price_is_an_error_and_never_free():
    prices = _prices()
    with pytest.raises(PriceError, match="cache_write"):
        call_cost(prices, "made-up", "flat", Usage(1, 1, 0, 1))
    assert call_cost(prices, "made-up", "flat", Usage(1, 0, 0, 1)) > 0
    with pytest.raises(PriceError, match="no price for other/flat"):
        call_cost(prices, "other", "flat", Usage(1, 0, 0, 1))
    with pytest.raises(PriceError, match="no price for made-up/unknown"):
        call_cost(prices, "made-up", "unknown", Usage(1, 0, 0, 1))


@pytest.mark.parametrize("old, new, message", [
    ("format_version: 1", "format_version: 2", "format_version"),
    ("format_version: 1", "format_version: true", "format_version"),
    ("currency: USD", "currency: EUR", "currency"),
    ("per_tokens: 1000000", "per_tokens: 1000", "per_tokens"),
    ("currency: USD\n", "currency: USD\nextra: 1\n", "extra"),
    ("currency: USD\n", "", "currency"),
    ("    source: https://example.com/prices\n", "", "source"),
    ("source: https://example.com/prices", "source: a friend", "source"),
    ("read_on: 2026-12-29", "read_on: last week", "read_on"),
    ("read_by: test", "read_by: ''", "read_by"),
    ("model: flat", "model: tiered", "twice"),
    ('input: "1"', 'input: "-1"', "input"),
    ('input: "1"', 'input: "NaN"', "input"),
    ('input: "1"', "input: true", "input"),
    ('input: "1"', "input: cheap", "input"),
    ('input: "1", ', "", "input"),
    ("up_to_prompt_tokens: 1000", "up_to_prompt_tokens: 0", "up_to_prompt_tokens"),
    ("up_to_prompt_tokens: 1000", "up_to_prompt_tokens: null", "last tier"),
    ("up_to_prompt_tokens: null, input: 0.3", "up_to_prompt_tokens: 9, input: 0.3", "last tier"),
    ("format_version: 1", "format_version: 1\nformat_version: 1", "duplicate key"),
])
def test_a_bad_price_file_is_refused(old, new, message):
    assert old in PRICES
    with pytest.raises(PriceError, match=message):
        _prices(PRICES.replace(old, new, 1))


def test_tiers_must_rise():
    third = '      - {up_to_prompt_tokens: 1000, input: "1", cache_write: "1", cache_read: "1", output: "1"}\n'
    first = PRICES.index("      - {up_to_prompt_tokens: 1000")
    with pytest.raises(PriceError, match="rise"):
        _prices(PRICES[:first] + third + PRICES[first:])


def test_the_committed_price_file_reads_and_names_a_dated_source():
    prices = read_prices(ROOT / "config" / "prices.yaml")
    assert prices
    for entry in prices.values():
        assert entry.source.startswith("https://")
        assert entry.read_on.isoformat() >= "2026-12-29"


# The ledger


def _record(ledger, model="tiered", usage=Usage(100, 0, 0, 10), duration=1.0, role="agent", error=None):
    return ledger.record("made-up", model, model + "-served", role, usage, duration, error)


def test_the_ledger_file_is_written_call_by_call(tmp_path):
    path = tmp_path / "u.jsonl"
    ledger = UsageLedger(path)
    assert read_ledger(path) == []
    _record(ledger)
    assert len(read_ledger(path)) == 1  # on disk before the next call starts
    _record(ledger, usage=None, error="BackendError")
    entries = read_ledger(path)
    assert entries == ledger.entries
    assert [e["index"] for e in entries] == [0, 1]
    assert [e["ok"] for e in entries] == [True, False]
    assert tuple(entries[0]) == LEDGER_KEYS
    assert entries[0]["usage"] == Usage(100, 0, 0, 10).to_dict()
    assert entries[1]["usage"] is None and entries[1]["error"] == "BackendError"


def test_the_ledger_does_not_overwrite(tmp_path):
    path = tmp_path / "u.jsonl"
    path.write_text("keep")
    with pytest.raises(FileExistsError):
        UsageLedger(path)
    assert path.read_text() == "keep"


def test_entries_cannot_be_changed_from_outside():
    ledger = UsageLedger()
    _record(ledger)
    ledger.entries[0]["usage"]["input_tokens"] = 0
    assert ledger.entries[0]["usage"]["input_tokens"] == 100


@pytest.mark.parametrize("change", [
    {"format": "x"}, {"format_version": 2}, {"index": 1}, {"backend": ""}, {"model": None}, {"served_model": 3},
    {"role": ""}, {"ok": False}, {"error": "boom"}, {"usage": {"input_tokens": 1}},
    {"usage": {"input_tokens": -1, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0}},
    {"duration_s": -1}, {"duration_s": None}, {"extra": 1},
])
def test_a_changed_ledger_line_is_refused(tmp_path, change):
    path = tmp_path / "u.jsonl"
    _record(UsageLedger(path))
    path.write_text(json.dumps(json.loads(path.read_text()) | change) + "\n")
    with pytest.raises(LedgerError, match="line 1"):
        read_ledger(path)


def test_a_cut_off_line_is_refused(tmp_path):
    path = tmp_path / "u.jsonl"
    _record(UsageLedger(path))
    path.write_text(path.read_text()[:40])
    with pytest.raises(LedgerError, match="line 1: not JSON"):
        read_ledger(path)


# The summary


def test_summary_has_one_row_per_backend_and_model():
    ledger = UsageLedger()
    for duration in (3.0, 1.0, 2.0, 4.0):
        _record(ledger, duration=duration)
    _record(ledger, model="flat", usage=Usage(10, 0, 0, 1), duration=0.5, role="judge.relevance")
    rows = summarize_usage(ledger.entries, _prices())
    assert [(r["backend"], r["model"]) for r in rows] == [("made-up", "flat"), ("made-up", "tiered")]
    assert rows[1] == {
        "backend": "made-up",
        "model": "tiered",
        "calls": 4,
        "failed": 0,
        "calls_without_usage": 0,
        "tokens": {"input_tokens": 400, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 40},
        "wall_time_s": 10.0,
        "latency_s": {"p50": 2.0, "p95": 4.0, "max": 4.0},
        "cost_usd": "0.0006",
        "cost_complete": True,
        "cost_problem": None,
    }
    assert rows[0]["cost_usd"] == "0.000006"


def test_cost_is_added_call_by_call_so_small_calls_stay_in_the_low_tier():
    ledger = UsageLedger()
    for _ in range(2):
        _record(ledger, usage=Usage(input_tokens=600, output_tokens=0))
    assert summarize_usage(ledger.entries, _prices())[0]["cost_usd"] == "0.0012"  # not 0.0024


def test_a_call_with_no_usage_makes_the_cost_incomplete():
    ledger = UsageLedger()
    _record(ledger, duration=1.0)
    _record(ledger, usage=None, duration=60.0, error="TimeoutError")
    row = summarize_usage(ledger.entries, _prices())[0]
    assert (row["calls"], row["failed"], row["calls_without_usage"]) == (2, 1, 1)
    assert row["cost_usd"] == "0.00015" and row["cost_complete"] is False
    assert row["wall_time_s"] == 61.0
    assert row["latency_s"] == {"p50": 1.0, "p95": 1.0, "max": 1.0}  # calls that worked only


def test_a_failed_call_with_usage_is_still_paid_for():
    ledger = UsageLedger()
    _record(ledger, error="BackendError")
    row = summarize_usage(ledger.entries, _prices())[0]
    assert row["cost_usd"] == "0.00015" and row["cost_complete"] is True
    assert row["latency_s"] == {"p50": None, "p95": None, "max": None}


def test_no_price_gives_no_cost_and_not_zero():
    ledger = UsageLedger()
    _record(ledger, model="unknown")
    row = summarize_usage(ledger.entries, _prices())[0]
    assert row["cost_usd"] is None and row["cost_complete"] is False
    assert "no price for made-up/unknown" in row["cost_problem"]


def test_render_says_when_the_cost_is_missing_or_a_lower_bound():
    ledger = UsageLedger()
    _record(ledger)
    _record(ledger, usage=None, error="TimeoutError")
    _record(ledger, model="unknown")
    text = render_usage(summarize_usage(ledger.entries, _prices()))
    assert "at least 0.00015 USD" in text
    assert "cost unknown (no price for made-up/unknown" in text
    ledger = UsageLedger()
    _record(ledger)
    assert "cost 0.00015 USD" in render_usage(summarize_usage(ledger.entries, _prices()))
    assert render_usage([]) == "no model calls"


def test_no_long_dashes_in_the_new_files():
    for path in (Path(usage_module.__file__), ROOT / "config" / "prices.yaml"):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text
