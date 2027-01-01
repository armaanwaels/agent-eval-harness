"""Tests for the `run` and `score` commands."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from agent_eval_harness.backends import BackendError, ModelReply, ScriptedBackend
from agent_eval_harness.cli import MODEL_BACKENDS, main
from agent_eval_harness.episode import read_transcripts
from agent_eval_harness.fixture_tools import offline_sources, runnable_offline
from agent_eval_harness.results import read_result, summarize
from agent_eval_harness.splits import load_side
from agent_eval_harness.usage import Usage, read_ledger, read_prices, summarize_usage

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "splits" / "v1.json"


def _runnable(side):
    sources = offline_sources(ROOT / "data")
    side = load_side(side, SPLIT, ROOT)
    return [t.id for t in side.tasks if runnable_offline(t, sources)], [t.id for t in side.tasks]


def _run(tmp_path, side="heldout", policy="oracle", name="t.jsonl"):
    out = tmp_path / name
    code = main(["run", "--agent", f"fake:{policy}", "--split", str(SPLIT), "--side", side,
                 "--out", str(out), "--root", str(ROOT)])
    return code, out


def _score(tmp_path, transcripts, side="heldout", name="r.json"):
    out = tmp_path / name
    code = main(["score", "--split", str(SPLIT), "--side", side, "--transcripts", str(transcripts),
                 "--out", str(out), "--root", str(ROOT)])
    return code, out


def test_run_writes_one_transcript_per_runnable_task(tmp_path, capsys):
    code, out = _run(tmp_path)
    assert code == 0
    runnable, every = _runnable("heldout")
    records = read_transcripts(out)
    assert [r["task"]["id"] for r in records] == runnable
    assert {r["agent"] for r in records} == {"scripted:oracle"}
    printed = capsys.readouterr().out
    assert f"ran {len(runnable)} of {len(every)} tasks" in printed
    for task_id in set(every) - set(runnable):
        assert task_id in printed


def test_run_then_score_oracle(tmp_path, capsys):
    _, transcripts = _run(tmp_path)
    code, out = _score(tmp_path, transcripts)
    assert code == 0
    result = read_result(out)
    runnable, every = _runnable("heldout")
    assert [row["task_id"] for row in result["rows"]] == every
    assert result["summary"] == summarize(result["rows"])
    assert result["summary"]["passed"] == len(runnable)
    assert result["summary"]["not_run"] == len(every) - len(runnable)
    assert result["transcripts"]["sha256"] == hashlib.sha256(transcripts.read_bytes()).hexdigest()
    assert result["split"]["side"] == "heldout"
    printed = capsys.readouterr().out
    assert f"passed {len(runnable)} of {len(every)} tasks" in printed


def test_run_then_score_wrong_on_train(tmp_path):
    _, transcripts = _run(tmp_path, side="train", policy="wrong")
    code, out = _score(tmp_path, transcripts, side="train")
    assert code == 0
    result = read_result(out)
    train = load_side("train", SPLIT, ROOT)
    failed = {row["task_id"] for row in result["rows"] if row["status"] == "scored" and not row["passed"]}
    scored = {row["task_id"] for row in result["rows"] if row["status"] == "scored"}
    assert failed == scored & set(train.facts)
    assert result["agent"]["name"] == "scripted:wrong"


def test_score_twice_gives_the_same_bytes(tmp_path):
    _, transcripts = _run(tmp_path)
    _score(tmp_path, transcripts, name="a.json")
    _score(tmp_path, transcripts, name="b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_score_refuses_transcripts_from_the_other_side(tmp_path, capsys):
    _, transcripts = _run(tmp_path, side="train")
    capsys.readouterr()
    code, out = _score(tmp_path, transcripts, side="heldout")
    assert code == 2
    assert not out.exists()
    assert "error:" in capsys.readouterr().err


def test_run_refuses_to_overwrite(tmp_path, capsys):
    out = tmp_path / "t.jsonl"
    out.write_text("keep", encoding="utf-8")
    code, _ = _run(tmp_path)
    assert code == 2
    assert out.read_text(encoding="utf-8") == "keep"
    assert "already exists" in capsys.readouterr().err  # refused before any episode runs


def test_score_refuses_to_overwrite(tmp_path, capsys):
    _, transcripts = _run(tmp_path)
    out = tmp_path / "r.json"
    out.write_text("keep", encoding="utf-8")
    code, _ = _score(tmp_path, transcripts)
    assert code == 2
    assert out.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("agent", ["oracle", "fake:", "fake:best", "claude:oracle", "anthropic:", "anthropic"])
def test_run_refuses_an_unknown_agent(tmp_path, capsys, agent):
    out = tmp_path / "t.jsonl"
    code = main(["run", "--agent", agent, "--split", str(SPLIT), "--side", "heldout",
                 "--out", str(out), "--root", str(ROOT)])
    assert code == 2
    assert not out.exists()
    assert "agent" in capsys.readouterr().err


def test_run_needs_a_side(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--agent", "fake:oracle", "--split", str(SPLIT), "--out", str(tmp_path / "t.jsonl")])
    assert exc.value.code == 2


def test_score_refuses_a_bad_transcript_file(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"format": "other"}) + "\n", encoding="utf-8")
    code, out = _score(tmp_path, bad)
    assert code == 2
    assert not out.exists()


def test_run_and_score_report_a_missing_split(tmp_path, capsys):
    out = tmp_path / "t.jsonl"
    code = main(["run", "--agent", "fake:oracle", "--split", str(tmp_path / "none.json"), "--side", "heldout",
                 "--out", str(out), "--root", str(ROOT)])
    assert code == 2
    assert not out.exists()
    assert "error:" in capsys.readouterr().err


# run with a model backend. A stub takes the place of the vendor; no model is called.


MODEL = "claude-haiku-5-5"


def _model_run(tmp_path, monkeypatch, rule, model=MODEL, name="m.jsonl", more=("--max-usd", "5")):
    made = []

    def make(asked_for):
        backend = ScriptedBackend(rule=rule)
        backend.name, backend.model = "anthropic", asked_for
        made.append(backend)
        return backend

    monkeypatch.setitem(MODEL_BACKENDS, "anthropic", make)
    out = tmp_path / name
    code = main(["run", "--agent", f"anthropic:{model}", "--split", str(SPLIT), "--side", "heldout",
                 "--out", str(out), "--root", str(ROOT), *more])
    return code, out, tmp_path / "m.usage.jsonl", made


def _answer(request):
    return ModelReply(text="42", stop_reason="end", usage=Usage(input_tokens=1000, output_tokens=100), served_model="m-1")


def test_run_with_a_model_writes_transcripts_and_the_ledger(tmp_path, monkeypatch, capsys):
    code, out, usage, made = _model_run(tmp_path, monkeypatch, _answer)
    assert code == 0
    runnable, _ = _runnable("heldout")
    records = read_transcripts(out)
    assert [r["task"]["id"] for r in records] == runnable
    assert {r["agent"] for r in records} == {f"anthropic:{MODEL} prompt-1"}
    entries = read_ledger(usage)
    assert len(entries) == len(made[0].requests) == len(runnable)
    printed = capsys.readouterr().out
    cost = summarize_usage(entries, read_prices(ROOT / "config" / "prices.yaml"))[0]["cost_usd"]
    assert f"cost {cost} USD" in printed
    assert str(usage) in printed
    code, result = _score(tmp_path, out)
    assert code == 0
    assert read_result(result)["agent"]["scripted"] is False


def test_a_failed_call_stops_the_run_and_keeps_what_was_done(tmp_path, monkeypatch, capsys):
    runnable, _ = _runnable("heldout")
    seen = []

    def rule(request):
        seen.append(request)
        if len(seen) == 3:
            raise BackendError("the anthropic API answered with status 529")
        return _answer(request)

    code, out, usage, _ = _model_run(tmp_path, monkeypatch, rule)
    assert code == 2
    assert len(seen) == 3
    assert [r["task"]["id"] for r in read_transcripts(out)] == runnable[:2]
    assert [e["ok"] for e in read_ledger(usage)] == [True, True, False]
    printed = capsys.readouterr()
    assert "cost at least" in printed.out
    assert f"stopped at {runnable[2]}: the anthropic API answered with status 529" in printed.err


def test_a_finished_episode_is_on_disk_before_the_next_one_starts(tmp_path, monkeypatch):
    lines = []

    def rule(request):
        lines.append(len((tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()))
        return _answer(request)

    _model_run(tmp_path, monkeypatch, rule)
    assert lines == list(range(len(lines)))


@pytest.mark.parametrize("taken", ["m.jsonl", "m.usage.jsonl"])
def test_a_model_run_refuses_to_overwrite_before_any_call(tmp_path, monkeypatch, capsys, taken):
    (tmp_path / taken).write_text("keep", encoding="utf-8")
    code, _, _, made = _model_run(tmp_path, monkeypatch, _answer)
    assert code == 2
    assert made == []
    assert (tmp_path / taken).read_text(encoding="utf-8") == "keep"
    assert "already exists" in capsys.readouterr().err


def test_a_model_with_no_price_is_refused_before_any_call(tmp_path, monkeypatch, capsys):
    code, out, usage, made = _model_run(tmp_path, monkeypatch, _answer, model="unpriced")
    assert (code, made) == (2, [])
    assert not out.exists() and not usage.exists()
    assert "no price for anthropic/unpriced" in capsys.readouterr().err


def test_a_missing_key_is_one_error_line_and_no_file(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "m.jsonl"
    code = main(["run", "--agent", f"anthropic:{MODEL}", "--split", str(SPLIT), "--side", "heldout",
                 "--out", str(out), "--root", str(ROOT), "--max-usd", "5"])
    assert code == 2
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().err.startswith("error: ANTHROPIC_API_KEY is not set")


def test_a_fake_run_writes_no_ledger(tmp_path):
    _run(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["t.jsonl"]


def test_a_model_run_stops_before_the_call_that_could_pass_the_limit(tmp_path, monkeypatch, capsys):
    runnable, _ = _runnable("heldout")
    dear = Usage(input_tokens=90_000, output_tokens=0)  # 0.009 USD each at 0.10 USD per million
    code, out, usage, made = _model_run(
        tmp_path, monkeypatch, lambda request: replace(_answer(request), usage=dear), more=("--max-usd", "0.03"))
    assert code == 2
    done = len(made[0].requests)
    assert 1 <= done < len(runnable)
    assert [r["task"]["id"] for r in read_transcripts(out)] == runnable[:done]
    assert len(read_ledger(usage)) == done
    printed = capsys.readouterr()
    assert f"stopped at {runnable[done]}: the next call could cost" in printed.err
    assert "limit 0.03 USD" in printed.out


@pytest.mark.parametrize("more, problem", [
    ((), "--max-usd"),
    (("--max-usd", "0"), "--max-usd"),
    (("--max-usd", "lots"), "--max-usd"),
    (("--max-usd", "nan"), "--max-usd"),
    (("--max-usd", "100.01"), "--max-usd"),
])
def test_a_model_run_needs_a_limit(tmp_path, monkeypatch, capsys, more, problem):
    code, _, _, made = _model_run(tmp_path, monkeypatch, _answer, more=more)
    assert (code, made) == (2, [])
    assert list(tmp_path.iterdir()) == []
    assert problem in capsys.readouterr().err


def test_the_estimate_is_printed_before_the_first_call(tmp_path, monkeypatch, capsys):
    printed = []

    def rule(request):
        printed.append(capsys.readouterr().out)
        return _answer(request)

    _model_run(tmp_path, monkeypatch, rule)
    assert printed[0].startswith("estimate ")
    assert "limit 5 USD" in printed[0]


def test_run_plays_only_the_tasks_asked_for_in_split_order(tmp_path, monkeypatch):
    runnable, _ = _runnable("heldout")
    asked = [runnable[3], runnable[1]]
    code, out, _, made = _model_run(
        tmp_path, monkeypatch, _answer, more=("--max-usd", "5", "--task", asked[0], "--task", asked[1]))
    assert code == 0
    assert [r["task"]["id"] for r in read_transcripts(out)] == asked[::-1]
    assert len(made[0].requests) == 2


def test_run_refuses_a_task_it_cannot_play(tmp_path, capsys):
    runnable, every = _runnable("heldout")
    other_side = _runnable("train")[0][0]
    offline_gap = (set(every) - set(runnable)).pop()
    for asked in ([other_side], ["no-such-task"], [offline_gap], [runnable[0], runnable[0]]):
        flags = [part for task in asked for part in ("--task", task)]
        out = tmp_path / "t.jsonl"
        code = main(["run", "--agent", "fake:oracle", "--split", str(SPLIT), "--side", "heldout",
                     "--out", str(out), "--root", str(ROOT), *flags])
        assert code == 2
        assert not out.exists()
        assert asked[0] in capsys.readouterr().err


def test_a_fake_run_takes_no_limit(tmp_path, capsys):
    out = tmp_path / "t.jsonl"
    code = main(["run", "--agent", "fake:oracle", "--split", str(SPLIT), "--side", "heldout",
                 "--out", str(out), "--root", str(ROOT), "--max-usd", "1"])
    assert code == 2
    assert not out.exists()
    assert "--max-usd" in capsys.readouterr().err
