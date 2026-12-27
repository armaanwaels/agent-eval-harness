"""Tests for the judge calibration workflow (slice 25).

Every judge here is a ScriptedJudge and every human label is written by the
test. Nothing here is a measurement of a judge.
"""

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from agent_eval_harness import calibration
from agent_eval_harness.calibration import (
    CALIBRATION_FORMAT,
    CALIBRATION_VERSION,
    JUDGE_LABELS_FORMAT,
    SAMPLE_FORMAT,
    SCALE,
    SHEET_COLUMNS,
    SMALL_SAMPLE,
    CalibrationError,
    build_sample,
    calibrate,
    item_id,
    judge_labels,
    read_calibration,
    read_human_labels,
    read_judge_labels,
    read_sample,
    write_calibration,
    write_judge_labels,
    write_sample,
    write_sheet,
)
from agent_eval_harness.cli import main
from agent_eval_harness.episode import read_transcripts
from agent_eval_harness.judge import JUDGE_VERSION, ScriptedJudge
from agent_eval_harness.netguard import block_network
from agent_eval_harness.splits import load_side
from agent_eval_harness.stats import bootstrap_kappa

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "splits" / "v1.json"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Transcripts of two fake policies on the train side, made once for the module."""
    folder = tmp_path_factory.mktemp("runs")
    paths = {}
    with block_network():
        for policy in ("oracle", "wrong"):
            out = folder / f"{policy}.jsonl"
            code = main(["run", "--agent", f"fake:{policy}", "--split", str(SPLIT), "--side", "train",
                         "--out", str(out), "--root", str(ROOT)])
            assert code == 0
            paths[policy] = out
    return paths


@pytest.fixture(scope="module")
def side():
    return load_side("train", SPLIT, ROOT)


def _source(path):
    return {"file": Path(path).name, "sha256": _sha(path), "records": read_transcripts(path)}


def _sample(runs, side, n=10, seed=0, policies=("oracle", "wrong")):
    return build_sample(side, "splits/v1.json", [_source(runs[p]) for p in policies], n=n, seed=seed)


def _fill(sheet, scores, note=""):
    """Write scores into a sheet the way a person would, by item id."""
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        value = scores.get(row["item_id"])
        row["score"] = "" if value is None else str(value)
        row["note"] = note
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# The module


def test_constants():
    assert CALIBRATION_VERSION == "1"
    assert SAMPLE_FORMAT == "agent-eval-harness/label-sample"
    assert JUDGE_LABELS_FORMAT == "agent-eval-harness/judge-labels"
    assert CALIBRATION_FORMAT == "agent-eval-harness/judge-calibration"
    assert SCALE == (1, 2, 3, 4, 5)
    assert SHEET_COLUMNS == ("item_id", "task_id", "question", "reference", "answer", "score", "note")
    assert SMALL_SAMPLE == 30


def test_module_text_has_no_long_dashes_and_no_network_or_model_import():
    text = Path(calibration.__file__).read_text(encoding="utf-8")
    assert "\u2014" not in text and "\u2013" not in text
    imports = set(re.findall(r"^(?:from|import) ([\w.]+)", text, flags=re.M))
    assert not imports & {"socket", "urllib", "http", "requests", "anthropic", "openai"}


# Item ids


def test_item_id_is_stable_and_depends_on_every_part():
    base = item_id("scripted:oracle", "t01", 1, "An answer.")
    assert re.fullmatch(r"i[0-9a-f]{16}", base)
    assert base == item_id("scripted:oracle", "t01", 1, "An answer.")
    assert len({base, item_id("scripted:wrong", "t01", 1, "An answer."), item_id("scripted:oracle", "t02", 1, "An answer."),
                item_id("scripted:oracle", "t01", 2, "An answer."), item_id("scripted:oracle", "t01", 1, "An answer!")}) == 5


# The sample


def test_sample_shape(runs, side):
    sample = _sample(runs, side)
    assert list(sample) == ["format", "format_version", "calibration_version", "split", "transcripts", "seed",
                            "requested", "eligible", "left_out", "items"]
    assert sample["format"] == SAMPLE_FORMAT and sample["format_version"] == 1
    assert sample["split"] == {"file": "splits/v1.json", "version": side.split_version, "side": "train"}
    assert [t["agent"] for t in sample["transcripts"]] == ["scripted:oracle", "scripted:wrong"]
    assert sample["transcripts"][0]["sha256"] == _sha(runs["oracle"])
    assert sample["requested"] == 10 and len(sample["items"]) == 10
    for item in sample["items"]:
        assert list(item) == ["item_id", "transcripts", "agent", "task_id", "task_version", "question", "reference", "answer"]
        task = side.task(item["task_id"])
        assert item["question"] == task.prompt and item["reference"] == task.checker["reference"]
        assert item["item_id"] == item_id(item["agent"], item["task_id"], item["task_version"], item["answer"])
        assert item["agent"] == sample["transcripts"][item["transcripts"]]["agent"]
    assert len({i["item_id"] for i in sample["items"]}) == 10


def test_sample_answers_come_from_the_transcripts(runs, side):
    sample = _sample(runs, side, n=1000)
    by_key = {}
    for policy in ("oracle", "wrong"):
        for record in read_transcripts(runs[policy]):
            by_key[(record["agent"], record["task"]["id"])] = record["final_answer"]
    assert len(sample["items"]) == sample["eligible"] == len(by_key)
    for item in sample["items"]:
        assert item["answer"] == by_key[(item["agent"], item["task_id"])]


def test_sample_is_seeded(runs, side):
    first = _sample(runs, side, seed=3)
    assert first == _sample(runs, side, seed=3)
    assert [i["item_id"] for i in first["items"]] != [i["item_id"] for i in _sample(runs, side, seed=4)["items"]]


def test_sample_does_not_depend_on_record_order(runs, side):
    source = _source(runs["oracle"])
    turned = dict(source, records=list(reversed(source["records"])))
    a = build_sample(side, "s", [source], n=5, seed=1)
    b = build_sample(side, "s", [turned], n=5, seed=1)
    assert a["items"] == b["items"]


def test_sample_follows_the_documented_rule(runs, side):
    import random

    sample = _sample(runs, side, n=7, seed=11)
    everything = _sample(runs, side, n=1000, seed=0)
    eligible = sorted(everything["items"], key=lambda i: (i["agent"], i["task_id"]))
    chosen = random.Random(11).sample(eligible, 7)
    assert [i["item_id"] for i in sample["items"]] == [i["item_id"] for i in chosen]


def test_sample_takes_all_when_fewer_are_eligible(runs, side):
    sample = _sample(runs, side, n=1000, policies=("oracle",))
    assert sample["requested"] == 1000
    assert len(sample["items"]) == sample["eligible"]


def test_sample_leaves_out_episodes_with_no_answer(runs, side):
    source = _source(runs["oracle"])
    records = source["records"]
    records[0] = dict(records[0], final_answer=None, end_reason="turn_limit")
    sample = build_sample(side, "s", [source], n=1000, seed=0)
    assert sample["left_out"] == {"no_final_answer": 1}
    assert sample["eligible"] == len(records) - 1
    assert records[0]["task"]["id"] not in {i["task_id"] for i in sample["items"]}


@pytest.mark.parametrize("n", [0, -1, True, 2.0, "3"])
def test_sample_refuses_a_bad_size(runs, side, n):
    with pytest.raises(CalibrationError):
        _sample(runs, side, n=n)


@pytest.mark.parametrize("seed", [True, 1.5, "0", None])
def test_sample_refuses_a_bad_seed(runs, side, seed):
    with pytest.raises(CalibrationError):
        _sample(runs, side, seed=seed)


def test_sample_refuses_bad_transcript_sets(runs, side):
    oracle = _source(runs["oracle"])
    with pytest.raises(CalibrationError, match="no transcript"):
        build_sample(side, "s", [], n=3, seed=0)
    with pytest.raises(CalibrationError, match="twice"):
        build_sample(side, "s", [dict(oracle, records=oracle["records"] + oracle["records"][:1])], n=3, seed=0)
    with pytest.raises(CalibrationError, match="more than one agent"):
        mixed = oracle["records"][:2] + [_source(runs["wrong"])["records"][2]]
        build_sample(side, "s", [dict(oracle, records=mixed)], n=3, seed=0)
    with pytest.raises(CalibrationError, match="two transcript files"):
        build_sample(side, "s", [oracle, oracle], n=3, seed=0)
    with pytest.raises(CalibrationError, match="version"):
        record = oracle["records"][0]
        changed = dict(record, task=dict(record["task"], version=record["task"]["version"] + 1))
        build_sample(side, "s", [dict(oracle, records=[changed])], n=3, seed=0)
    with pytest.raises(CalibrationError, match="not in split"):
        record = oracle["records"][0]
        build_sample(side, "s", [dict(oracle, records=[dict(record, task=dict(record["task"], id="t99-none"))])], n=3, seed=0)


def test_sample_refuses_a_transcript_from_the_other_side(tmp_path, side):
    out = tmp_path / "heldout.jsonl"
    assert main(["run", "--agent", "fake:oracle", "--split", str(SPLIT), "--side", "heldout",
                 "--out", str(out), "--root", str(ROOT)]) == 0
    with pytest.raises(CalibrationError, match="held out"):
        build_sample(side, "s", [_source(out)], n=3, seed=0)


def test_sample_file_round_trip_and_no_overwrite(runs, side, tmp_path):
    sample = _sample(runs, side)
    path = tmp_path / "sample.json"
    write_sample(path, sample)
    assert read_sample(path) == sample
    with pytest.raises(FileExistsError):
        write_sample(path, sample)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(format="other"),
        lambda s: s.update(format_version=2),
        lambda s: s.update(extra=1),
        lambda s: s.pop("seed"),
        lambda s: s["items"][0].update(answer=s["items"][0]["answer"] + " edited"),
        lambda s: s["items"].append(dict(s["items"][0])),
        lambda s: s["items"][0].update(transcripts=5),
        lambda s: s["items"][0].update(agent="scripted:other"),
        lambda s: s["items"][0].pop("reference"),
        lambda s: s.update(items=[]),
    ],
)
def test_read_sample_refuses_a_changed_file(runs, side, tmp_path, change):
    sample = _sample(runs, side)
    change(sample)
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample), encoding="utf-8")
    with pytest.raises(CalibrationError):
        read_sample(path)


# The labelling sheet


def test_sheet_has_the_items_and_blank_scores(runs, side, tmp_path):
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == SHEET_COLUMNS
    assert len(rows) == 11
    for row, item in zip(rows[1:], sample["items"]):
        assert row == [item["item_id"], item["task_id"], item["question"], item["reference"], item["answer"], "", ""]
    with pytest.raises(FileExistsError):
        write_sheet(sheet, sample)


def test_sheet_shows_nothing_of_the_agent_or_a_judge(runs, side, tmp_path):
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    text = sheet.read_text(encoding="utf-8")
    assert "scripted:" not in text and "judge" not in text.lower()


def test_blank_sheet_reads_as_nothing_labelled(runs, side, tmp_path):
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    assert read_human_labels(sheet, sample) == {i["item_id"]: None for i in sample["items"]}


def test_filled_sheet_reads_in_any_row_order(runs, side, tmp_path):
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    scores = {item["item_id"]: 1 + n % 5 for n, item in enumerate(sample["items"])}
    scores[sample["items"][3]["item_id"]] = None
    _fill(sheet, scores, note="checked, a comma and \"quotes\"")
    with sheet.open(encoding="utf-8", newline="") as handle:
        lines = list(csv.reader(handle))
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([lines[0]] + list(reversed(lines[1:])))
    assert read_human_labels(sheet, sample) == scores


def test_sheet_saved_by_a_spreadsheet_still_reads(runs, side, tmp_path):
    """A byte order mark, CRLF line ends, spaces around a score."""
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    for row in rows[1:]:
        row[5] = " 4 "
        row[4] = row[4].replace("\n", "\r\n")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle, lineterminator="\r\n").writerows(rows)
    assert set(read_human_labels(sheet, sample).values()) == {4}


@pytest.mark.parametrize("score", ["0", "6", "3.0", "three", "-1", "4.5", "1e0", "True"])
def test_sheet_refuses_a_bad_score(runs, side, tmp_path, score):
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    rows[2][5] = score
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    with pytest.raises(CalibrationError, match=rows[2][0]):
        read_human_labels(sheet, sample)


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].__setitem__(5, "grade"),
        lambda rows: rows[0].append("extra"),
        lambda rows: rows.pop(),
        lambda rows: rows.append(list(rows[1])),
        lambda rows: rows[1].__setitem__(0, "i0000000000000000"),
        lambda rows: rows[1].__setitem__(4, rows[1][4] + " (edited)"),
        lambda rows: rows[1].__setitem__(3, "another reference"),
        lambda rows: rows[1].__setitem__(1, "t99"),
        lambda rows: rows[1].pop(),
        lambda rows: rows.__setitem__(slice(1, None), []),
    ],
)
def test_sheet_refuses_a_changed_sheet(runs, side, tmp_path, change):
    sample = _sample(runs, side)
    sheet = tmp_path / "human.csv"
    write_sheet(sheet, sample)
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    change(rows)
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    with pytest.raises(CalibrationError):
        read_human_labels(sheet, sample)


# Judge labels


def _relevance(score):
    return {"reasoning": "scripted", "score": score}


def test_judge_labels_ask_once_per_item_in_sample_order(runs, side):
    sample = _sample(runs, side, n=6)
    judge = ScriptedJudge([_relevance(s) for s in (5, 4, 3, 2, 1, 5)])
    data = judge_labels(judge, sample, "labels/sample.json", "ab" * 32)
    assert list(data) == ["format", "format_version", "calibration_version", "sample", "judge", "items"]
    assert data["format"] == JUDGE_LABELS_FORMAT
    assert data["sample"] == {"file": "labels/sample.json", "sha256": "ab" * 32}
    assert data["judge"] == {"name": "scripted", "judge_version": JUDGE_VERSION}
    assert [i["item_id"] for i in data["items"]] == [i["item_id"] for i in sample["items"]]
    assert [i["score"] for i in data["items"]] == [5, 4, 3, 2, 1, 5]
    assert all(i["error"] is None for i in data["items"])
    assert len(judge.requests) == 6
    for request, item in zip(judge.requests, sample["items"]):
        assert request.role == "judge.relevance"
        assert item["answer"] in request.user and item["reference"] in request.user and item["question"] in request.user


def test_judge_labels_keep_errors(runs, side):
    sample = _sample(runs, side, n=3)

    def rule(request):
        if len(rule.seen) == 1:
            rule.seen.append(1)
            raise TimeoutError("secret backend text")
        rule.seen.append(1)
        return "not json" if len(rule.seen) == 3 else _relevance(2)

    rule.seen = []
    data = judge_labels(ScriptedJudge(rule=rule), sample, "s", "0" * 64)
    assert [i["score"] for i in data["items"]] == [2, None, None]
    assert data["items"][1]["error"] == "judge_error: TimeoutError"
    assert data["items"][2]["error"].startswith("bad_reply:")
    assert "secret" not in json.dumps(data)


def test_judge_labels_file_round_trip(runs, side, tmp_path):
    sample = _sample(runs, side, n=4)
    data = judge_labels(ScriptedJudge([_relevance(3)] * 4), sample, "s", "0" * 64)
    path = tmp_path / "judge.json"
    write_judge_labels(path, data)
    assert read_judge_labels(path, sample, "0" * 64) == {i["item_id"]: 3 for i in sample["items"]}
    with pytest.raises(FileExistsError):
        write_judge_labels(path, data)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(format="x"),
        lambda d: d["sample"].update(sha256="1" * 64),
        lambda d: d["items"].pop(),
        lambda d: d["items"].reverse(),
        lambda d: d["items"][0].update(score=6),
        lambda d: d["items"][0].update(score=True),
        lambda d: d["items"][0].update(score=None),
        lambda d: d["items"][0].update(error="bad_reply: x"),
        lambda d: d["items"][0].update(extra=1),
        lambda d: d["judge"].update(name=""),
    ],
)
def test_read_judge_labels_refuses_a_changed_file(runs, side, tmp_path, change):
    sample = _sample(runs, side, n=4)
    data = judge_labels(ScriptedJudge([_relevance(s) for s in (1, 2, 3, 4)]), sample, "s", "0" * 64)
    change(data)
    path = tmp_path / "judge.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CalibrationError):
        read_judge_labels(path, sample, "0" * 64)


# Calibration


def _inputs():
    return {name: {"file": f"{name}.x", "sha256": "0" * 64} for name in ("sample", "human_labels", "judge_labels")}


def _judge_data(sample, scores):
    return {"judge": {"name": "scripted", "judge_version": JUDGE_VERSION}, "scores": scores}


def test_calibrate_pairs_items_labelled_by_both(runs, side):
    sample = _sample(runs, side, n=8)
    ids = [i["item_id"] for i in sample["items"]]
    human = dict(zip(ids, [5, 4, 3, None, 2, 1, 5, 4]))
    judge = dict(zip(ids, [5, 4, 2, 3, None, 1, 4, 4]))
    result = calibrate(sample, human, _judge_data(sample, judge), _inputs(), n_resamples=200, seed=0)
    assert list(result) == ["format", "format_version", "calibration_version", "inputs", "split", "agents", "judge",
                            "scale", "counts", "settings", "small_sample", "pairs", "agreement"]
    assert result["format"] == CALIBRATION_FORMAT
    assert result["counts"] == {"items": 8, "human_labelled": 7, "judge_scored": 7, "judge_errors": 1, "paired": 6}
    assert [p["item_id"] for p in result["pairs"]] == [ids[n] for n in (0, 1, 2, 5, 6, 7)]
    assert [p["human"] for p in result["pairs"]] == [5, 4, 3, 1, 5, 4]
    assert [p["judge"] for p in result["pairs"]] == [5, 4, 2, 1, 4, 4]
    assert result["scale"] == [1, 2, 3, 4, 5]
    assert result["agents"] == ["scripted:oracle", "scripted:wrong"]
    assert result["small_sample"] is True
    assert result["settings"] == {"n_resamples": 200, "confidence": 0.95, "seed": 0}
    assert list(result["agreement"]) == ["none", "linear", "quadratic"]


def test_calibrate_agreement_is_bootstrap_kappa_on_the_pairs(runs, side):
    sample = _sample(runs, side, n=10)
    ids = [i["item_id"] for i in sample["items"]]
    human = dict(zip(ids, [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]))
    judge = dict(zip(ids, [5, 4, 4, 4, 3, 2, 2, 1, 1, 1]))
    result = calibrate(sample, human, _judge_data(sample, judge), _inputs(), n_resamples=300, seed=7)
    for weights in ("none", "linear", "quadratic"):
        expected = bootstrap_kappa([human[i] for i in ids], [judge[i] for i in ids], weights=weights,
                                   categories=[1, 2, 3, 4, 5], n_resamples=300, seed=7)
        assert result["agreement"][weights] == expected


def test_calibrate_perfect_agreement(runs, side):
    sample = _sample(runs, side, n=10)
    scores = {item["item_id"]: 1 + n % 5 for n, item in enumerate(sample["items"])}
    result = calibrate(sample, scores, _judge_data(sample, dict(scores)), _inputs(), n_resamples=100, seed=0)
    assert all(result["agreement"][w]["estimate"] == 1.0 for w in ("none", "linear", "quadratic"))


def test_calibrate_large_sample_is_not_flagged(runs, side):
    sample = _sample(runs, side, n=1000)
    assert len(sample["items"]) >= SMALL_SAMPLE
    scores = {item["item_id"]: 1 + n % 5 for n, item in enumerate(sample["items"])}
    result = calibrate(sample, scores, _judge_data(sample, scores), _inputs(), n_resamples=50, seed=0)
    assert result["small_sample"] is False


def test_calibrate_refuses_no_pairs_and_bad_settings(runs, side):
    sample = _sample(runs, side, n=4)
    ids = [i["item_id"] for i in sample["items"]]
    nothing = dict.fromkeys(ids)
    some = dict.fromkeys(ids, 3)
    with pytest.raises(CalibrationError, match="no item"):
        calibrate(sample, nothing, _judge_data(sample, some), _inputs())
    with pytest.raises(CalibrationError, match="no item"):
        calibrate(sample, some, _judge_data(sample, nothing), _inputs())
    with pytest.raises(CalibrationError):
        calibrate(sample, some, _judge_data(sample, some), _inputs(), n_resamples=0)
    with pytest.raises(CalibrationError):
        calibrate(sample, some, _judge_data(sample, some), _inputs(), seed=True)


def test_calibration_file_round_trip_and_recheck(runs, side, tmp_path):
    sample = _sample(runs, side, n=10)
    ids = [i["item_id"] for i in sample["items"]]
    human = dict(zip(ids, [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]))
    judge = dict(zip(ids, [5, 4, 4, 4, 3, 2, 2, 1, 1, 1]))
    result = calibrate(sample, human, _judge_data(sample, judge), _inputs(), n_resamples=100, seed=0)
    path = tmp_path / "cal.json"
    write_calibration(path, result)
    assert read_calibration(path) == result
    with pytest.raises(FileExistsError):
        write_calibration(path, result)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["pairs"][0].update(judge=1 if r["pairs"][0]["judge"] != 1 else 2),
        lambda r: r["pairs"].pop(),
        lambda r: r["agreement"]["none"].update(estimate=0.99),
        lambda r: r["settings"].update(seed=1),
        lambda r: r["counts"].update(paired=99),
        lambda r: r.update(format_version=2),
        lambda r: r.pop("small_sample"),
        lambda r: r.update(small_sample=False),
    ],
)
def test_read_calibration_refuses_numbers_not_from_the_pairs(runs, side, tmp_path, change):
    sample = _sample(runs, side, n=10)
    ids = [i["item_id"] for i in sample["items"]]
    human = dict(zip(ids, [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]))
    judge = dict(zip(ids, [5, 4, 4, 4, 3, 2, 2, 1, 1, 1]))
    result = calibrate(sample, human, _judge_data(sample, judge), _inputs(), n_resamples=100, seed=0)
    change(result)
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(CalibrationError):
        read_calibration(path)


# The commands, end to end


def test_label_sample_then_calibrate_commands(runs, tmp_path, capsys):
    sample_path, sheet = tmp_path / "sample.json", tmp_path / "human.csv"
    code = main(["label-sample", "--split", str(SPLIT), "--side", "train", "--transcripts", str(runs["oracle"]),
                 "--transcripts", str(runs["wrong"]), "--n", "12", "--seed", "5", "--out", str(sample_path),
                 "--sheet", str(sheet), "--root", str(ROOT)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "12" in printed and str(sheet) in printed
    sample = read_sample(sample_path)
    assert [t["file"] for t in sample["transcripts"]] == [str(runs["oracle"]), str(runs["wrong"])]
    assert len(sample["items"]) == 12

    scores = {item["item_id"]: 5 if item["agent"] == "scripted:oracle" else 2 for item in sample["items"]}
    _fill(sheet, scores)
    judged = judge_labels(ScriptedJudge(rule=lambda r: _relevance(4)), sample, str(sample_path), _sha(sample_path))
    judge_path = tmp_path / "judge.json"
    write_judge_labels(judge_path, judged)

    out = tmp_path / "cal.json"
    code = main(["calibrate", "--sample", str(sample_path), "--human", str(sheet), "--judge-labels", str(judge_path),
                 "--out", str(out), "--resamples", "100", "--seed", "0"])
    assert code == 0
    printed = capsys.readouterr().out
    result = read_calibration(out)
    assert result["counts"]["paired"] == 12
    assert result["inputs"]["human_labels"] == {"file": str(sheet), "sha256": _sha(sheet)}
    assert result["inputs"]["judge_labels"]["sha256"] == _sha(judge_path)
    assert result["inputs"]["sample"]["sha256"] == _sha(sample_path)
    assert "scripted" in printed and "12" in printed
    # A constant judge: kappa is 0 whenever the humans gave two different scores.
    assert result["agreement"]["none"]["estimate"] == 0.0

    assert main(["calibrate", "--sample", str(sample_path), "--human", str(sheet), "--judge-labels", str(judge_path),
                 "--out", str(out)]) == 2
    assert "already exists" in capsys.readouterr().err


def test_calibrate_command_refuses_judge_labels_of_another_sample(runs, tmp_path, capsys):
    paths = {}
    for seed in (1, 2):
        sample_path, sheet = tmp_path / f"s{seed}.json", tmp_path / f"h{seed}.csv"
        assert main(["label-sample", "--split", str(SPLIT), "--side", "train", "--transcripts", str(runs["oracle"]),
                     "--n", "4", "--seed", str(seed), "--out", str(sample_path), "--sheet", str(sheet),
                     "--root", str(ROOT)]) == 0
        paths[seed] = (sample_path, sheet)
    sample = read_sample(paths[2][0])
    judge_path = tmp_path / "judge.json"
    write_judge_labels(judge_path, judge_labels(ScriptedJudge(rule=lambda r: _relevance(3)), sample, "s2", _sha(paths[2][0])))
    capsys.readouterr()
    code = main(["calibrate", "--sample", str(paths[1][0]), "--human", str(paths[1][1]), "--judge-labels", str(judge_path),
                 "--out", str(tmp_path / "cal.json")])
    assert code == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert not (tmp_path / "cal.json").exists()


def test_label_sample_command_refuses_to_overwrite(runs, tmp_path, capsys):
    sample_path, sheet = tmp_path / "sample.json", tmp_path / "human.csv"
    sheet.write_text("keep me", encoding="utf-8")
    code = main(["label-sample", "--split", str(SPLIT), "--side", "train", "--transcripts", str(runs["oracle"]),
                 "--n", "4", "--out", str(sample_path), "--sheet", str(sheet), "--root", str(ROOT)])
    assert code == 2
    assert "already exists" in capsys.readouterr().err
    assert not sample_path.exists() and sheet.read_text(encoding="utf-8") == "keep me"

