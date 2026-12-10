"""Tests for the `run` and `score` commands."""

import hashlib
import json
from pathlib import Path

import pytest

from agent_eval_harness.cli import main
from agent_eval_harness.episode import read_transcripts
from agent_eval_harness.fixture_tools import offline_sources, runnable_offline
from agent_eval_harness.results import read_result, summarize
from agent_eval_harness.splits import load_side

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


@pytest.mark.parametrize("agent", ["oracle", "fake:", "fake:best", "claude:oracle"])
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
