"""Tests for the budget guard, the run estimate and results/SPEND.md. Prices are invented. No model is called."""

from datetime import date
from decimal import Decimal

import pytest

from agent_eval_harness.backends import BackendError, MeteredBackend, ModelReply, ModelRequest, ScriptedBackend
from agent_eval_harness.spend import (
    PROJECT_BUDGET,
    PROMPT_OVERHEAD,
    BudgetExceeded,
    BudgetGuard,
    SpendError,
    estimate_run,
    prompt_bound,
    read_spend,
    reserve,
    settle,
    spend_total,
    worst_case,
)
from agent_eval_harness.usage import PriceError, Usage, UsageLedger, parse_prices

# One dollar per token kind unit, so the sums can be checked by hand. "tiered" costs more up to 10,000 tokens.
PRICES = parse_prices("""
format: agent-eval-harness/prices
format_version: 1
currency: USD
per_tokens: 1000000
models:
  - backend: scripted
    model: flat
    source: https://example.com/prices
    read_on: 2027-01-01
    read_by: test
    tiers:
      - {up_to_prompt_tokens: null, input: 1, cache_write: 2, cache_read: "0.1", output: 10}
  - backend: scripted
    model: tiered
    source: https://example.com/prices
    read_on: 2027-01-01
    read_by: test
    tiers:
      - {up_to_prompt_tokens: 10000, input: 5, cache_write: 1, cache_read: 1, output: 20}
      - {up_to_prompt_tokens: 20000, input: 1, cache_write: 1, cache_read: 1, output: 1}
      - {up_to_prompt_tokens: null, input: 50, cache_write: 1, cache_read: 1, output: 100}
  - backend: scripted
    model: gap
    source: https://example.com/prices
    read_on: 2027-01-01
    read_by: test
    tiers:
      - {up_to_prompt_tokens: null, input: 1, cache_write: null, cache_read: 1, output: 1}
""")
MILLION = 1_000_000


def _request(text="hello", output=1000, **more):
    return ModelRequest(role="agent", system="s", messages=[{"role": "user", "text": text}], max_output_tokens=output, **more)


def _reply(usage):
    return ModelReply(text="ok", stop_reason="end", usage=usage, served_model="m-1")


def _guard(limit, *replies, model="flat", ledger=None):
    backend = ScriptedBackend(replies)
    backend.model = model
    inner = backend if ledger is None else MeteredBackend(backend, ledger)
    return BudgetGuard(inner, PRICES, Decimal(limit)), backend


# The worst case of one call


def test_the_worst_case_takes_the_dearest_prompt_price():
    assert worst_case(PRICES, "scripted", "flat", MILLION, MILLION) == Decimal(2 + 10)


@pytest.mark.parametrize("prompt, cost", [
    (10_000, 10_000 * 5 + 20),
    (10_001, 10_001 * 5 + 20),  # a shorter real prompt may land in the dearer first tier
    (20_000, 20_000 * 5 + 20),  # the limit itself is still in the middle tier
    (20_001, 20_001 * 50 + 100),
])
def test_the_worst_case_looks_at_every_tier_the_call_can_land_in(prompt, cost):
    assert worst_case(PRICES, "scripted", "tiered", prompt, 1) == Decimal(cost) / MILLION


@pytest.mark.parametrize("model", ["gap", "nobody"])
def test_no_worst_case_without_every_price(model):
    with pytest.raises(PriceError, match=model):
        worst_case(PRICES, "scripted", model, 1, 1)


def test_the_prompt_bound_counts_everything_that_is_sent():
    plain = prompt_bound(_request("a"))
    assert plain > PROMPT_OVERHEAD
    assert prompt_bound(_request("a" * 101)) == plain + 100
    assert prompt_bound(_request("a", schema={"type": "object"})) > plain
    assert prompt_bound(_request("a", tools=[{"name": "t"}])) > plain
    assert prompt_bound(_request("\u00e9\U0001f600")) >= plain + len("\u00e9\U0001f600".encode()) - 1
    replayed = ModelRequest(role="agent", system="s", max_output_tokens=1, messages=[
        {"role": "user", "text": "a"},
        {"role": "assistant", "text": "", "tool_calls": [], "replay": {"messages": "z" * 500}},
        {"role": "user", "text": "b"}])
    assert prompt_bound(replayed) > plain + 500


# The guard


def test_the_guard_passes_a_call_on_and_counts_its_real_cost():
    guard, backend = _guard("1", _reply(Usage(input_tokens=100, output_tokens=10)))
    request = _request()
    assert guard.complete(request).text == "ok"
    assert backend.requests == [request]
    assert (guard.name, guard.model) == ("scripted", "flat")
    assert guard.spent == Decimal(100 + 100) / MILLION


def test_the_guard_refuses_a_call_that_could_pass_the_limit():
    worst = worst_case(PRICES, "scripted", "flat", prompt_bound(_request()), 1000)
    usage = Usage(input_tokens=100, output_tokens=10)
    spent = Decimal(200) / MILLION
    guard, backend = _guard(worst + spent, _reply(usage), _reply(usage), _reply(usage))
    guard.complete(_request())
    guard.complete(_request())  # exactly at the limit is allowed
    with pytest.raises(BudgetExceeded, match="limit") as exc:
        guard.complete(_request())
    assert isinstance(exc.value, BackendError)
    assert len(backend.requests) == 2
    assert guard.spent == 2 * spent


def test_a_refused_call_is_not_in_the_ledger():
    ledger = UsageLedger()
    guard, backend = _guard("0.000001", _reply(None), ledger=ledger)
    with pytest.raises(BudgetExceeded):
        guard.complete(_request())
    assert (ledger.entries, backend.requests, guard.spent) == ([], [], 0)


@pytest.mark.parametrize("outcome", [
    _reply(None), BackendError("no reply"), RuntimeError("bug"), KeyboardInterrupt(), "not a reply"])
def test_a_call_with_unknown_usage_counts_at_its_worst_case(outcome):
    guard, _ = _guard("1", outcome)
    try:
        guard.complete(_request())
    except BaseException as error:
        assert error is outcome or outcome == "not a reply"
    assert guard.spent == worst_case(PRICES, "scripted", "flat", prompt_bound(_request()), 1000)


def test_a_failed_call_with_known_usage_counts_what_it_used():
    guard, _ = _guard("1", BackendError("bad shape", Usage(input_tokens=7)))
    with pytest.raises(BackendError, match="bad shape"):
        guard.complete(_request())
    assert guard.spent == Decimal(7) / MILLION


@pytest.mark.parametrize("limit", ["0", "-1", "nan", "inf"])
def test_the_guard_needs_a_real_limit(limit):
    with pytest.raises(ValueError, match="limit"):
        _guard(limit)


def test_the_guard_refuses_a_model_without_prices_at_once():
    with pytest.raises(PriceError):
        _guard("1", model="gap")


# The estimate


def test_the_estimate_adds_up_the_turns_of_every_task():
    request = _request(output=100)
    first = prompt_bound(request)
    # Turn 1: the first prompt. Turn 2: all 2 results of 50 characters, and one earlier reply at the output limit.
    prompts = first + (first + 2 * 50 + 100) + (first + 2 * 50 + 200)
    one = Decimal(prompts * 2 + 3 * 100 * 10) / MILLION
    asked = {"max_turns": 3, "tool_calls": 2, "result_chars": 50}
    assert estimate_run([request], PRICES, "scripted", "flat", **asked) == one
    assert estimate_run([request, request], PRICES, "scripted", "flat", **asked) == 2 * one


def test_an_estimate_needs_a_request():
    with pytest.raises(ValueError, match="no request"):
        estimate_run([], PRICES, "scripted", "flat")


# results/SPEND.md


DAY = date(2027, 1, 3)
NEXT = date(2027, 1, 4)


def _entries(*usages):
    ledger = UsageLedger()
    for usage in usages:
        ledger.record("scripted", "flat", "m-1", "agent", usage, 0.5, None if usage else "BackendError")
    return ledger.entries


def _reserve(path, day=DAY, request="first", usd="2.50"):
    return reserve(path, day, request, "scripted", "flat", Decimal(usd))


def test_the_project_budget_is_100_dollars():
    assert PROJECT_BUDGET == 100


def test_no_file_means_nothing_spent(tmp_path):
    assert read_spend(tmp_path / "SPEND.md") == []
    assert spend_total([]) == 0


def test_a_reservation_counts_until_it_is_settled(tmp_path):
    path = tmp_path / "SPEND.md"
    _reserve(path)
    assert spend_total(read_spend(path)) == Decimal("2.50")
    used = _entries(Usage(1, 2, 3, 4), Usage(10, 20, 30, 40), None)
    settle(path, DAY, "first", used, Decimal("0.75"))
    rows = read_spend(path)
    assert spend_total(rows) == Decimal("0.75")
    assert [row["entry"] for row in rows] == ["reserved", "settled"]
    assert rows[0]["counts"] is None
    assert rows[1] == {"day": DAY, "request": "first", "entry": "settled", "model": "scripted/flat",
                       "counts": {"calls": 3, "no_usage": 1, "input_tokens": 11, "cache_write_tokens": 22,
                                  "cache_read_tokens": 33, "output_tokens": 44}, "usd": Decimal("0.75")}


def test_the_file_is_a_table_a_person_can_read(tmp_path):
    path = tmp_path / "results" / "SPEND.md"
    _reserve(path)
    settle(path, DAY, "first", _entries(Usage(1, 2, 3, 4)), Decimal("0.75"))
    _reserve(path, NEXT, "second", "1")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Model API spend\n")
    assert text.splitlines()[-3:] == [
        "| 2027-01-03 | first | reserved | scripted/flat | - | - | - | - | - | - | 2.5 | 2.5 |",
        "| 2027-01-03 | first | settled | scripted/flat | 1 | 0 | 1 | 2 | 3 | 4 | 0.75 | 0.75 |",
        "| 2027-01-04 | second | reserved | scripted/flat | - | - | - | - | - | - | 1 | 1.75 |",
    ]


def test_earlier_lines_never_change(tmp_path):
    path = tmp_path / "SPEND.md"
    _reserve(path)
    before = path.read_bytes()
    settle(path, DAY, "first", [], Decimal(0))
    assert path.read_bytes().startswith(before)
    assert spend_total(read_spend(path)) == 0


def test_a_run_that_could_pass_the_budget_is_refused(tmp_path):
    path = tmp_path / "SPEND.md"
    _reserve(path, usd="60")
    before = path.read_bytes()
    with pytest.raises(SpendError, match="100"):
        _reserve(path, NEXT, "second", "40.01")
    assert path.read_bytes() == before
    _reserve(path, NEXT, "second", "40")
    assert spend_total(read_spend(path)) == 100


def test_what_was_spent_is_written_down_also_past_the_reservation(tmp_path):
    path = tmp_path / "SPEND.md"
    _reserve(path)
    settle(path, DAY, "first", _entries(Usage(1)), Decimal("101"))
    assert spend_total(read_spend(path)) == 101
    with pytest.raises(SpendError, match="100"):
        _reserve(path, NEXT, "second", "0.01")


def test_a_request_runs_once_and_one_request_a_day(tmp_path):
    path = tmp_path / "SPEND.md"
    _reserve(path)
    settle(path, DAY, "first", [], Decimal(0))
    with pytest.raises(SpendError, match="already"):
        _reserve(path, NEXT, "first")
    with pytest.raises(SpendError, match="one request a day"):
        _reserve(path, DAY, "second")
    with pytest.raises(SpendError, match="before"):
        _reserve(path, date(2027, 1, 2), "second")


def test_a_run_settled_after_midnight_does_not_take_the_next_day(tmp_path):
    path = tmp_path / "SPEND.md"
    _reserve(path)
    settle(path, NEXT, "first", [], Decimal(0))
    _reserve(path, NEXT, "second")
    assert [row["day"] for row in read_spend(path)] == [DAY, NEXT, NEXT]


@pytest.mark.parametrize("usd", ["0", "-1", "nan", "inf"])
def test_a_reservation_needs_a_real_amount(tmp_path, usd):
    with pytest.raises(SpendError, match="amount"):
        _reserve(tmp_path / "SPEND.md", usd=usd)
    assert not (tmp_path / "SPEND.md").exists()


@pytest.mark.parametrize("name", ["", "a b", "a|b", "../x", "A", "x\n"])
def test_a_request_name_is_plain(tmp_path, name):
    with pytest.raises(SpendError, match="name"):
        _reserve(tmp_path / "SPEND.md", request=name)


def test_only_an_open_reservation_can_be_settled(tmp_path):
    path = tmp_path / "SPEND.md"
    with pytest.raises(SpendError, match="reserv"):
        settle(path, DAY, "first", [], Decimal(0))
    _reserve(path)
    settle(path, DAY, "first", [], Decimal(0))
    with pytest.raises(SpendError, match="reserv"):
        settle(path, DAY, "first", [], Decimal(0))


def test_a_settlement_is_for_the_model_that_was_reserved(tmp_path):
    path = tmp_path / "SPEND.md"
    reserve(path, DAY, "first", "scripted", "other", Decimal(1))
    with pytest.raises(SpendError, match="scripted/other"):
        settle(path, DAY, "first", _entries(Usage(1)), Decimal(0))


@pytest.mark.parametrize("old, new", [
    ("# Model API spend", "# Spend"),
    ("may not pass 100.", "may not pass 900."),
    ("settled | scripted/flat", "settled | scripted/other"),
    ("| 2.5 | 2.5 |", "| 1.5 | 2.5 |"),
    ("| 0.75 | 0.75 |", "| 0.75 | 0.5 |"),
    ("| settled |", "| dropped |"),
    ("| 1 | 0 | 1 | 2 |", "| - | - | - | - |"),
    ("| 1 | 0 | 1 | 2 |", "| 1 | 2 | 1 | 2 |"),
    ("2027-01-03 | first | settled", "2027-01-02 | first | settled"),
    ("2027-01-03 | first | settled", "2027-13-03 | first | settled"),
    ("first | reserved", "other | reserved"),
    ("| 0.75 | 0.75 |\n", "| 0.75 | 0.75 |"),
    ("| 0.75 | 0.75 |\n", "| 0.75 | 0.75 |\nspent more, see mail\n"),
    ("| 0.75 | 0.75 |\n", "| 0.7"),
])
def test_a_changed_file_is_refused(tmp_path, old, new):
    path = tmp_path / "SPEND.md"
    _reserve(path)
    settle(path, DAY, "first", _entries(Usage(1, 2, 3, 4)), Decimal("0.75"))
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(SpendError):
        read_spend(path)
    with pytest.raises(SpendError):
        _reserve(path, NEXT, "second")
