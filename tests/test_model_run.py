"""Tests for the request file and the `model-run` command. A stub takes the place of the vendor; no model is called."""

from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from agent_eval_harness import model_run
from agent_eval_harness.backends import BackendError, ModelReply, ScriptedBackend
from agent_eval_harness.cli import main
from agent_eval_harness.episode import read_transcripts
from agent_eval_harness.model_run import MODEL_BACKENDS, RequestError, read_request, waiting_request
from agent_eval_harness.spend import read_spend, reserve, settle, spend_total
from agent_eval_harness.usage import Usage, read_ledger, read_prices, summarize_usage

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-haiku-5-5"
TASKS = ["t01-us-nuclear-share", "t03-battery-growth"]


def _fields(**changes):
    fields = {
        "format": "agent-eval-harness/run-request",
        "format_version": 1,
        "kind": "agent",
        "backend": "anthropic",
        "model": MODEL,
        "split": "splits/v1.json",
        "side": "train",
        "tasks": list(TASKS),
        "max_usd": "0.50",
        "reason": "A test.",
    }
    fields.update(changes)
    return {key: value for key, value in fields.items() if value is not ...}


@pytest.fixture
def root(tmp_path):
    """A repository folder with the real inputs and no runs, results or requests of its own."""
    folder = tmp_path / "repo"
    folder.mkdir()
    for name in ("config", "data", "splits", "tasks"):
        (folder / name).symlink_to(ROOT / name, target_is_directory=True)
    return folder


def _write(root, name="first", suffix=".yaml", **changes):
    path = root / "runs" / "requests" / f"{name}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(_fields(**changes), sort_keys=False), encoding="utf-8")
    return path


def _reserve(root, *more):
    return main(["model-run", "reserve", "--root", str(root), *more])


def _play(root, name="first"):
    return main(["model-run", "play", "--request", name, "--root", str(root)])


def _answer(request):
    return ModelReply(text="42", stop_reason="end", usage=Usage(input_tokens=1000, output_tokens=100), served_model="m-1")


@pytest.fixture
def vendor(monkeypatch):
    """Put a stub in place of the vendor. `made` lists the backends, `rule` is the answer to every call."""

    class Vendor:
        made = []
        rule = staticmethod(_answer)

    def make(model):
        backend = ScriptedBackend(rule=lambda request: Vendor.rule(request))
        backend.name, backend.model = "anthropic", model
        Vendor.made.append(backend)
        return backend

    Vendor.made = []
    monkeypatch.setitem(MODEL_BACKENDS, "anthropic", make)
    return Vendor


def _rows(root):
    return read_spend(root / "results" / "SPEND.md")


# The request file


def test_a_request_is_named_after_its_file(root):
    request = read_request(_write(root, "2027-01-03.first"))
    assert request.name == "2027-01-03.first"
    assert (request.backend, request.model, request.side) == ("anthropic", MODEL, "train")
    assert request.tasks == tuple(TASKS)
    assert request.max_usd == Decimal("0.50")


@pytest.mark.parametrize("changes, problem", [
    ({"format": "other"}, "format"),
    ({"format_version": 2}, "format_version"),
    ({"format_version": True}, "format_version"),
    ({"kind": "judge"}, "kind"),
    ({"backend": "fake"}, "backend"),
    ({"backend": ["anthropic"]}, "backend"),
    ({"model": "two words"}, "model"),
    ({"model": 5}, "model"),
    ({"split": "../other/v1.json"}, "split"),
    ({"split": "/splits/v1.json"}, "split"),
    ({"side": "both"}, "side"),
    ({"side": ["train"]}, "side"),
    ({"tasks": []}, "tasks"),
    ({"tasks": "t01-us-nuclear-share"}, "tasks"),
    ({"tasks": ["t01-us-nuclear-share", 5]}, "tasks"),
    ({"max_usd": 0.5}, "max_usd"),
    ({"max_usd": "0"}, "max_usd"),
    ({"max_usd": "-1"}, "max_usd"),
    ({"max_usd": "nan"}, "max_usd"),
    ({"max_usd": "100.01"}, "max_usd"),
    ({"max_usd": "lots"}, "max_usd"),
    ({"reason": "  "}, "reason"),
    ({"reason": ...}, "reason"),
    ({"extra": 1}, "extra"),
])
def test_a_request_with_a_wrong_field_is_refused(root, changes, problem):
    with pytest.raises(RequestError, match=problem):
        read_request(_write(root, **changes))


@pytest.mark.parametrize("name, text", [
    ("first", "- a list"), ("first", "a: 1\na: 2\n"), ("first", "a: [\n"), ("first", ""), ("Upper", None), ("a b", None),
])
def test_a_request_that_is_no_request_is_refused(root, name, text):
    path = _write(root, name)
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(RequestError):
        read_request(path)


# Which request is waiting


def test_the_waiting_request_is_the_one_not_in_the_spend_file(root):
    assert waiting_request(root) is None
    _write(root, "old")
    day = model_run.utc_today()
    reserve(root / "results" / "SPEND.md", day, "old", "anthropic", MODEL, Decimal(1))
    assert waiting_request(root) is None  # reserved and never settled: it may have been paid, so it does not run again
    settle(root / "results" / "SPEND.md", day, "old", [], Decimal(0))
    assert waiting_request(root) is None
    _write(root, "new")
    assert waiting_request(root).name == "new"


def test_two_waiting_requests_are_refused(root, capsys):
    _write(root, "one")
    _write(root, "two")
    assert _reserve(root) == 2
    assert "one.yaml, two.yaml" in capsys.readouterr().err
    assert _rows(root) == []


@pytest.mark.parametrize("name, suffix", [("first", ".yml"), ("README", ".md")])
def test_any_other_file_among_the_requests_is_refused(root, name, suffix):
    _write(root, name, suffix)
    with pytest.raises(RequestError, match=name + suffix):
        waiting_request(root)


# reserve


def test_reserve_takes_the_smaller_of_the_estimate_and_the_limit(root, vendor, tmp_path, capsys):
    outputs = tmp_path / "outputs"
    outputs.write_text("earlier=1\n", encoding="utf-8")
    _write(root, max_usd="0.25")
    assert _reserve(root, "--outputs", str(outputs)) == 0
    (row,) = _rows(root)
    assert (row["request"], row["entry"], row["model"]) == ("first", "reserved", f"anthropic/{MODEL}")
    assert row["usd"] == Decimal("0.25")
    assert row["day"] == model_run.utc_today()
    assert outputs.read_text(encoding="utf-8") == "earlier=1\nrequest=first\nbackend=anthropic\n"
    assert "estimate" in capsys.readouterr().out
    assert vendor.made == []  # no key is needed to reserve


def test_reserve_takes_the_estimate_when_the_limit_is_higher(root, monkeypatch):
    monkeypatch.setattr(model_run, "estimate_run", lambda *args: Decimal("0.75"))
    _write(root, max_usd="90")
    assert _reserve(root) == 0
    assert _rows(root)[0]["usd"] == Decimal("0.75")


def test_reserve_estimates_the_tasks_asked_for(root, monkeypatch):
    seen = []

    def estimate(requests, prices, backend, model):
        seen.extend(request.messages[0]["text"] for request in requests)
        assert (backend, model) == ("anthropic", MODEL)
        return Decimal(1)

    monkeypatch.setattr(model_run, "estimate_run", estimate)
    _write(root)
    assert _reserve(root) == 0
    with model_run.open_tasks(root, root / "splits" / "v1.json", "train", TASKS) as (_, tasks, _):
        assert seen == [task.prompt for task in tasks]
    assert len(seen) == 2


def test_an_estimate_that_could_pass_the_budget_is_refused_also_with_a_low_limit(root, monkeypatch, capsys):
    spend = root / "results" / "SPEND.md"
    day = model_run.utc_today().replace(year=2026)
    reserve(spend, day, "old", "anthropic", MODEL, Decimal(95))
    before = spend.read_bytes()
    monkeypatch.setattr(model_run, "estimate_run", lambda *args: Decimal("5.01"))
    _write(root, max_usd="1")
    assert _reserve(root) == 2
    assert "100" in capsys.readouterr().err
    assert spend.read_bytes() == before
    monkeypatch.setattr(model_run, "estimate_run", lambda *args: Decimal(5))
    assert _reserve(root) == 0


def test_nothing_waiting_is_not_an_error(root, tmp_path, capsys):
    outputs = tmp_path / "outputs"
    assert _reserve(root, "--outputs", str(outputs)) == 0
    assert "no request is waiting" in capsys.readouterr().out
    assert not outputs.exists()
    assert not (root / "results").exists()


@pytest.mark.parametrize("changes", [
    {"tasks": ["no-such-task"]}, {"tasks": [TASKS[0], TASKS[0]]}, {"side": "heldout"}, {"model": "unpriced"},
    {"split": "splits/v9.json"},
])
def test_a_request_that_cannot_run_is_refused_before_it_is_reserved(root, capsys, changes):
    _write(root, **changes)
    assert _reserve(root) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert _rows(root) == []


# play


def test_play_runs_the_tasks_and_settles_what_they_cost(root, vendor, capsys):
    _write(root)
    _reserve(root)
    assert _play(root) == 0
    records = read_transcripts(root / "runs" / "first.jsonl")
    assert sorted(record["task"]["id"] for record in records) == TASKS
    entries = read_ledger(root / "runs" / "first.usage.jsonl")
    assert len(entries) == len(vendor.made[0].requests) == 2
    reserved, settled = _rows(root)
    cost = summarize_usage(entries, read_prices(ROOT / "config" / "prices.yaml"))[0]["cost_usd"]
    assert settled["entry"] == "settled"
    assert settled["usd"] == Decimal(cost) < reserved["usd"]
    assert settled["counts"]["calls"] == 2
    assert settled["counts"]["output_tokens"] == 200
    printed = capsys.readouterr().out
    assert f"cost {cost} USD" in printed
    assert "ran 2 tasks of request first" in printed


def test_play_is_held_to_the_reserved_amount(root, vendor, capsys):
    vendor.rule = lambda request: ModelReply(
        text="42", stop_reason="end", usage=Usage(input_tokens=90_000), served_model="m-1")  # 0.009 USD
    _write(root, max_usd="0.012")
    _reserve(root)
    _write(root, max_usd="5")  # too late: the reservation counts
    assert _play(root) == 2
    assert len(vendor.made[0].requests) == 1
    assert "0.012 USD limit" in capsys.readouterr().err
    assert _rows(root)[1]["usd"] == Decimal("0.009")
    assert len(read_transcripts(root / "runs" / "first.jsonl")) == 1


def test_play_needs_an_open_reservation(root, vendor, capsys):
    _write(root)
    assert _play(root) == 2
    assert "no open reservation" in capsys.readouterr().err
    _reserve(root)
    assert _play(root) == 0
    for name in ("first.jsonl", "first.usage.jsonl"):
        (root / "runs" / name).unlink()
    capsys.readouterr()
    assert _play(root) == 2
    assert "no open reservation" in capsys.readouterr().err
    assert len(vendor.made) == 1
    assert len(_rows(root)) == 2


def test_play_refuses_a_request_changed_to_another_model(root, vendor, capsys):
    _write(root)
    _reserve(root)
    _write(root, model="other")
    assert _play(root) == 2
    assert f"reserved for anthropic/{MODEL}" in capsys.readouterr().err
    assert vendor.made == []
    assert len(_rows(root)) == 1


@pytest.mark.parametrize("name", ["../requests/first", "missing"])
def test_play_takes_the_plain_name_of_a_request(root, vendor, name):
    _write(root)
    _reserve(root)
    assert _play(root, name) == 2
    assert vendor.made == []
    assert len(_rows(root)) == 1


def test_a_failed_call_keeps_the_files_and_settles(root, vendor, capsys):
    def rule(request):
        if len(vendor.made[0].requests) == 2:
            raise BackendError("the anthropic API answered with status 529")
        return _answer(request)

    vendor.rule = rule
    _write(root)
    _reserve(root)
    assert _play(root) == 2
    assert "status 529" in capsys.readouterr().err
    assert len(read_transcripts(root / "runs" / "first.jsonl")) == 1
    assert [entry["ok"] for entry in read_ledger(root / "runs" / "first.usage.jsonl")] == [True, False]
    settled = _rows(root)[1]
    assert (settled["counts"]["calls"], settled["counts"]["no_usage"]) == (2, 1)
    known = Decimal("0.00015")  # 1000 tokens in and 100 out
    assert settled["usd"] > known  # the failed call counts at its worst case


def test_an_interrupted_run_is_settled(root, vendor):
    def rule(request):
        raise KeyboardInterrupt

    vendor.rule = rule
    _write(root)
    _reserve(root)
    with pytest.raises(KeyboardInterrupt):
        _play(root)
    settled = _rows(root)[1]
    assert settled["counts"]["no_usage"] == 1
    assert settled["usd"] > 0


def test_a_run_that_never_called_settles_at_nothing(root, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _write(root)
    _reserve(root)
    assert _play(root) == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
    assert _rows(root)[1]["counts"]["calls"] == 0
    assert spend_total(_rows(root)) == 0
    assert [path.name for path in (root / "runs").iterdir()] == ["requests"]


@pytest.mark.parametrize("taken", ["first.jsonl", "first.usage.jsonl"])
def test_play_never_overwrites(root, vendor, capsys, taken):
    _write(root)
    _reserve(root)
    (root / "runs" / taken).write_text("keep", encoding="utf-8")
    assert _play(root) == 2
    assert "already exists" in capsys.readouterr().err
    assert vendor.made == []
    assert (root / "runs" / taken).read_text(encoding="utf-8") == "keep"
    assert spend_total(_rows(root)) == 0
