"""Judge calibration: a sample of answers, human labels, judge labels and their agreement (slice 25).

The question this answers: how often does the LLM judge's relevance score
(the 1 to 5 rubric in `judge.py`) agree with a person's score on the same
answers? Four files, each made by one step:

1. The sample, `labels/sample_v<n>.json` (`label-sample`). Answers drawn from
   one or more transcript files of one split side. Every episode that ended
   with a final answer is eligible; the others are counted in `left_out`.
   The eligible answers are sorted by (agent, task id) and
   `random.Random(seed).sample(eligible, min(n, eligible))` picks the items,
   in the order drawn. Each item holds the question, the reference answer
   and the answer, and an `item_id` that is a hash of the agent, task id,
   task version and answer text, so a label is tied to the exact text.
2. The labelling sheet, `labels/human_v<n>.csv`, written with the sample.
   Columns `SHEET_COLUMNS`; `score` and `note` start blank. A person fills in
   `score` with a whole number from 1 to 5 by the same rubric the judge uses
   (`judge.RELEVANCE_RUBRIC`), or leaves it blank to skip an item. The sheet
   shows no agent name and no judge score, so the person labels blind.
   Rows may be put in any order. Any change to the id, task id, question,
   reference or answer columns is refused, so a score always belongs to the
   text that was shown. A byte order mark and CRLF line ends, as a
   spreadsheet may save them, are accepted.
3. Judge labels, `labels/judge_<name>_v<n>.json` (`judge_labels`). One
   relevance request per item, in sample order, through the `Judge`
   interface. Each item has a score, or None and the error from
   `judge_relevance`. The file names the sample's sha256 and is refused for
   any other sample. There is no command for this step yet: a model judge
   needs a backend (slices 27b and 27c) and runs in the model-run workflow (slice 27a).
4. The calibration result, `results/judge_calibration.json` (`calibrate`).
   An item counts when it has both a human score and a judge score. The
   result keeps every such pair and gives `stats.bootstrap_kappa` on the
   pairs for unweighted, linear and quadratic weights, on the full scale
   1 to 5, with the bootstrap settings. It names the sha256 of the three
   input files. `small_sample` is true below `SMALL_SAMPLE` pairs (the
   interval is rough there, see `stats.py`). `read_calibration` recomputes
   the agreement from the pairs and refuses the file if any number differs,
   so every number in it comes from the pairs.

All files are written new; nothing here overwrites a file.

What this does not do:

- It does not check that the person followed the rubric, or that one
  person did all the labels. A note column is kept for comments and not read.
- It does not weigh items. An agent with more items in the sample counts
  for more. Draw from transcripts of several agents to cover a range of
  answer quality.
- Items are taken as independent. Answers to the same task by different
  agents are not, quite; the interval does not account for that.
- It measures the relevance score only, not the citation check.
"""

import csv
import hashlib
import json
import random
import re
from pathlib import Path

from .judge import JUDGE_VERSION, judge_relevance
from .splits import HeldOutError
from .stats import bootstrap_kappa

CALIBRATION_VERSION = "1"
SAMPLE_FORMAT = "agent-eval-harness/label-sample"
JUDGE_LABELS_FORMAT = "agent-eval-harness/judge-labels"
CALIBRATION_FORMAT = "agent-eval-harness/judge-calibration"
FORMAT_VERSION = 1
SCALE = (1, 2, 3, 4, 5)
WEIGHTINGS = ("none", "linear", "quadratic")
SHEET_COLUMNS = ("item_id", "task_id", "question", "reference", "answer", "score", "note")
SMALL_SAMPLE = 30

SAMPLE_KEYS = ("format", "format_version", "calibration_version", "split", "transcripts", "seed",
               "requested", "eligible", "left_out", "items")
ITEM_KEYS = ("item_id", "transcripts", "agent", "task_id", "task_version", "question", "reference", "answer")
JUDGE_KEYS = ("format", "format_version", "calibration_version", "sample", "judge", "items")
RESULT_KEYS = ("format", "format_version", "calibration_version", "inputs", "split", "agents", "judge",
               "scale", "counts", "settings", "small_sample", "pairs", "agreement")
PAIR_KEYS = ("item_id", "task_id", "agent", "human", "judge")
INPUT_NAMES = ("sample", "human_labels", "judge_labels")
_SCORE = re.compile(r"[1-5]")
_TEXT_COLUMNS = ("task_id", "question", "reference", "answer")


class CalibrationError(ValueError):
    """A calibration file or input is not valid."""


def item_id(agent, task_id, task_version, answer):
    """The id of one answer: 'i' and 16 hex digits of a sha256 of its four parts."""
    text = json.dumps([agent, task_id, task_version, answer], ensure_ascii=False)
    return "i" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _whole(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int) or (minimum is not None and value < minimum):
        floor = "" if minimum is None else f" of at least {minimum}"
        raise CalibrationError(f"{name} must be a whole number{floor}, got {value!r}")


def _keys(mapping, keys, where):
    if not isinstance(mapping, dict) or list(mapping) != list(keys):
        got = list(mapping) if isinstance(mapping, dict) else type(mapping).__name__
        raise CalibrationError(f"{where}: keys must be {', '.join(keys)}, got {got}")


def _text(value, where):
    if not isinstance(value, str) or not value:
        raise CalibrationError(f"{where} must be non-empty text")


def _write_new(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as out:
        out.write(text)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"{path}: not JSON ({exc.msg})") from exc


# 1. The sample


def build_sample(side, split_file, sources, n, seed):
    """A sample of answers for labelling. `sources` is a list of {"file", "sha256", "records"}."""
    _whole(n, "n", 1)
    _whole(seed, "seed")
    if not sources:
        raise CalibrationError("no transcript file to sample from")
    eligible, transcripts, left_out = [], [], 0
    for index, source in enumerate(sources):
        seen, agents = set(), set()
        for record in source["records"]:
            task_id = record["task"]["id"]
            try:
                task = side.task(task_id)
            except HeldOutError as exc:
                raise CalibrationError(str(exc)) from exc
            except KeyError as exc:
                raise CalibrationError(f"task {task_id!r} is not in split v{side.split_version}") from exc
            if record["task"]["version"] != task.version:
                raise CalibrationError(f"task {task_id}: the transcript is of version {record['task']['version']}, "
                                       f"the split has version {task.version}")
            if task.checker.get("type") != "reference_answer":
                raise CalibrationError(f"task {task_id} has no reference answer for the judge")
            if task_id in seen:
                raise CalibrationError(f"task {task_id} has a transcript twice in {source['file']}")
            seen.add(task_id)
            agents.add(record["agent"])
            answer = record.get("final_answer")
            if record.get("end_reason") != "answered" or not isinstance(answer, str):
                left_out += 1
                continue
            eligible.append({
                "item_id": item_id(record["agent"], task_id, task.version, answer),
                "transcripts": index,
                "agent": record["agent"],
                "task_id": task_id,
                "task_version": task.version,
                "question": task.prompt,
                "reference": task.checker["reference"],
                "answer": answer,
            })
        if len(agents) != 1:
            raise CalibrationError(f"{source['file']} holds transcripts of more than one agent, or none")
        agent = agents.pop()
        if any(t["agent"] == agent for t in transcripts):
            raise CalibrationError(f"agent {agent} is in two transcript files")
        transcripts.append({"file": source["file"], "sha256": source["sha256"], "agent": agent})
    if not eligible:
        raise CalibrationError("no episode ended with a final answer")
    eligible.sort(key=lambda item: (item["agent"], item["task_id"]))
    items = random.Random(seed).sample(eligible, min(n, len(eligible)))
    return {
        "format": SAMPLE_FORMAT,
        "format_version": FORMAT_VERSION,
        "calibration_version": CALIBRATION_VERSION,
        "split": {"file": split_file, "version": side.split_version, "side": side.side},
        "transcripts": transcripts,
        "seed": seed,
        "requested": n,
        "eligible": len(eligible),
        "left_out": {"no_final_answer": left_out},
        "items": items,
    }


def check_sample(sample, where="sample"):
    """Raise CalibrationError unless `sample` is a valid sample. Returns it."""
    _keys(sample, SAMPLE_KEYS, where)
    if sample["format"] != SAMPLE_FORMAT or sample["format_version"] != FORMAT_VERSION:
        raise CalibrationError(f"{where}: not a label sample of format version {FORMAT_VERSION}")
    _text(sample["calibration_version"], f"{where}: calibration_version")
    _keys(sample["split"], ("file", "version", "side"), f"{where}: split")
    transcripts = sample["transcripts"]
    if not isinstance(transcripts, list) or not transcripts:
        raise CalibrationError(f"{where}: transcripts must be a non-empty list")
    for entry in transcripts:
        _keys(entry, ("file", "sha256", "agent"), f"{where}: transcript")
    for name in ("seed", "requested", "eligible"):
        _whole(sample[name], f"{where}: {name}", None if name == "seed" else 1)
    _keys(sample["left_out"], ("no_final_answer",), f"{where}: left_out")
    _whole(sample["left_out"]["no_final_answer"], f"{where}: left_out", 0)
    items = sample["items"]
    if not isinstance(items, list) or len(items) != min(sample["requested"], sample["eligible"]):
        raise CalibrationError(f"{where}: items must be a list of min(requested, eligible) items")
    ids = set()
    for item in items:
        _keys(item, ITEM_KEYS, f"{where}: item")
        _whole(item["transcripts"], f"{where}: item transcripts", 0)
        if item["transcripts"] >= len(transcripts) or transcripts[item["transcripts"]]["agent"] != item["agent"]:
            raise CalibrationError(f"{where}: item {item['item_id']} names the wrong transcript file")
        for name in ("task_id", "question", "reference", "answer"):
            if not isinstance(item[name], str):
                raise CalibrationError(f"{where}: item {item['item_id']}: {name} must be text")
        if item["item_id"] != item_id(item["agent"], item["task_id"], item["task_version"], item["answer"]):
            raise CalibrationError(f"{where}: item {item['item_id']} does not match its text")
        if item["item_id"] in ids:
            raise CalibrationError(f"{where}: item {item['item_id']} is given twice")
        ids.add(item["item_id"])
    return sample


def write_sample(path, sample):
    """Write a sample to a new JSON file."""
    _write_new(path, check_sample(sample))


def read_sample(path):
    """Read and check a sample file."""
    return check_sample(_read_json(path), str(path))


# 2. The labelling sheet


def write_sheet(path, sample):
    """Write the blank labelling sheet for a sample to a new CSV file."""
    with Path(path).open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(SHEET_COLUMNS)
        for item in sample["items"]:
            writer.writerow([item["item_id"], item["task_id"], item["question"], item["reference"], item["answer"], "", ""])


def read_human_labels(path, sample):
    """{item_id: score or None} from a filled sheet. Every sample item must be there once, text unchanged."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row]
    if not rows or tuple(rows[0]) != SHEET_COLUMNS:
        raise CalibrationError(f"{path}: the first row must be {','.join(SHEET_COLUMNS)}")
    items = {item["item_id"]: item for item in sample["items"]}
    scores = {}
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(SHEET_COLUMNS):
            raise CalibrationError(f"{path}: row {number} has {len(row)} columns, not {len(SHEET_COLUMNS)}")
        values = dict(zip(SHEET_COLUMNS, row))
        ident = values["item_id"]
        if ident not in items:
            raise CalibrationError(f"{path}: row {number}: {ident!r} is not an item of the sample")
        if ident in scores:
            raise CalibrationError(f"{path}: item {ident} is given twice")
        for name in _TEXT_COLUMNS:
            if values[name].replace("\r\n", "\n") != items[ident][name]:
                raise CalibrationError(f"{path}: item {ident}: the {name} column was changed")
        score = values["score"].strip()
        if score and not _SCORE.fullmatch(score):
            raise CalibrationError(f"{path}: item {ident}: score must be blank or a whole number from 1 to 5, got {score!r}")
        scores[ident] = int(score) if score else None
    missing = [ident for ident in items if ident not in scores]
    if missing:
        raise CalibrationError(f"{path}: {len(missing)} item(s) of the sample are missing, first {missing[0]}")
    return {ident: scores[ident] for ident in items}


# 3. Judge labels


def judge_labels(judge, sample, sample_file, sample_sha256):
    """One relevance request per sample item, in order. Returns the judge labels as plain data."""
    items = []
    for item in sample["items"]:
        result = judge_relevance(judge, item["question"], item["reference"], item["answer"])
        items.append({"item_id": item["item_id"], "score": result["score"], "error": result["error"]})
    return {
        "format": JUDGE_LABELS_FORMAT,
        "format_version": FORMAT_VERSION,
        "calibration_version": CALIBRATION_VERSION,
        "sample": {"file": sample_file, "sha256": sample_sha256},
        "judge": {"name": judge.name, "judge_version": JUDGE_VERSION},
        "items": items,
    }


def _check_judge_labels(data, where):
    _keys(data, JUDGE_KEYS, where)
    if data["format"] != JUDGE_LABELS_FORMAT or data["format_version"] != FORMAT_VERSION:
        raise CalibrationError(f"{where}: not a judge label file of format version {FORMAT_VERSION}")
    _keys(data["sample"], ("file", "sha256"), f"{where}: sample")
    _keys(data["judge"], ("name", "judge_version"), f"{where}: judge")
    _text(data["judge"]["name"], f"{where}: judge name")
    _text(data["judge"]["judge_version"], f"{where}: judge_version")
    if not isinstance(data["items"], list):
        raise CalibrationError(f"{where}: items must be a list")
    for item in data["items"]:
        _keys(item, ("item_id", "score", "error"), f"{where}: item")
        score, error = item["score"], item["error"]
        scored = not isinstance(score, bool) and isinstance(score, int) and score in SCALE and error is None
        failed = score is None and isinstance(error, str) and bool(error)
        if not (scored or failed):
            raise CalibrationError(f"{where}: item {item['item_id']}: a score from 1 to 5 and no error, or no score and an error")
    return data


def write_judge_labels(path, data):
    """Write judge labels to a new JSON file."""
    _write_new(path, _check_judge_labels(data, "judge labels"))


def read_judge_labels(path, sample, sample_sha256):
    """{item_id: score or None} from a judge label file made for this sample."""
    data = _check_judge_labels(_read_json(path), str(path))
    if data["sample"]["sha256"] != sample_sha256:
        raise CalibrationError(f"{path}: made for another sample (sha256 {data['sample']['sha256']})")
    if [item["item_id"] for item in data["items"]] != [item["item_id"] for item in sample["items"]]:
        raise CalibrationError(f"{path}: the items are not the sample's items in sample order")
    return {item["item_id"]: item["score"] for item in data["items"]}


def judge_of(path):
    """The judge name and version of a judge label file."""
    return _check_judge_labels(_read_json(path), str(path))["judge"]


# 4. Calibration


def _settings(n_resamples, confidence, seed):
    _whole(n_resamples, "n_resamples", 1)
    _whole(seed, "seed")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise CalibrationError(f"confidence must be between 0 and 1, got {confidence!r}")
    return {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}


def _agreement(pairs, settings):
    human = [pair["human"] for pair in pairs]
    judge = [pair["judge"] for pair in pairs]
    return {
        weights: bootstrap_kappa(human, judge, weights=weights, categories=list(SCALE), **settings)
        for weights in WEIGHTINGS
    }


def calibrate(sample, human, judge_data, inputs, n_resamples=2000, confidence=0.95, seed=0):
    """The calibration result. `judge_data` is {"judge": {...}, "scores": {item_id: score or None}}."""
    settings = _settings(n_resamples, confidence, seed)
    ids = [item["item_id"] for item in sample["items"]]
    for name, scores in (("human labels", human), ("judge labels", judge_data["scores"])):
        if set(scores) != set(ids):
            raise CalibrationError(f"the {name} do not cover exactly the sample's items")
    _keys(inputs, INPUT_NAMES, "inputs")
    judge = judge_data["scores"]
    pairs = [
        {"item_id": item["item_id"], "task_id": item["task_id"], "agent": item["agent"],
         "human": human[item["item_id"]], "judge": judge[item["item_id"]]}
        for item in sample["items"]
        if human[item["item_id"]] is not None and judge[item["item_id"]] is not None
    ]
    if not pairs:
        raise CalibrationError("no item has both a human score and a judge score")
    scored = sum(1 for ident in ids if judge[ident] is not None)
    return {
        "format": CALIBRATION_FORMAT,
        "format_version": FORMAT_VERSION,
        "calibration_version": CALIBRATION_VERSION,
        "inputs": inputs,
        "split": sample["split"],
        "agents": [entry["agent"] for entry in sample["transcripts"]],
        "judge": judge_data["judge"],
        "scale": list(SCALE),
        "counts": {
            "items": len(ids),
            "human_labelled": sum(1 for ident in ids if human[ident] is not None),
            "judge_scored": scored,
            "judge_errors": len(ids) - scored,
            "paired": len(pairs),
        },
        "settings": settings,
        "small_sample": len(pairs) < SMALL_SAMPLE,
        "pairs": pairs,
        "agreement": _agreement(pairs, settings),
    }


def check_calibration(result, where="calibration"):
    """Raise CalibrationError unless every number in the result follows from its pairs. Returns it."""
    _keys(result, RESULT_KEYS, where)
    if result["format"] != CALIBRATION_FORMAT or result["format_version"] != FORMAT_VERSION:
        raise CalibrationError(f"{where}: not a calibration result of format version {FORMAT_VERSION}")
    _keys(result["inputs"], INPUT_NAMES, f"{where}: inputs")
    if result["scale"] != list(SCALE):
        raise CalibrationError(f"{where}: scale must be {list(SCALE)}")
    pairs = result["pairs"]
    if not isinstance(pairs, list) or not pairs:
        raise CalibrationError(f"{where}: pairs must be a non-empty list")
    for pair in pairs:
        _keys(pair, PAIR_KEYS, f"{where}: pair")
        for name in ("human", "judge"):
            if isinstance(pair[name], bool) or pair[name] not in SCALE:
                raise CalibrationError(f"{where}: pair {pair['item_id']}: {name} must be a score from 1 to 5")
    _keys(result["counts"], ("items", "human_labelled", "judge_scored", "judge_errors", "paired"), f"{where}: counts")
    if result["counts"]["paired"] != len(pairs):
        raise CalibrationError(f"{where}: counts.paired is not the number of pairs")
    _keys(result["settings"], ("n_resamples", "confidence", "seed"), f"{where}: settings")
    settings = _settings(**result["settings"])
    if result["small_sample"] is not (len(pairs) < SMALL_SAMPLE):
        raise CalibrationError(f"{where}: small_sample must be {len(pairs) < SMALL_SAMPLE}")
    if result["agreement"] != _agreement(pairs, settings):
        raise CalibrationError(f"{where}: the agreement is not what the pairs give")
    return result


def write_calibration(path, result):
    """Write a calibration result to a new JSON file."""
    _write_new(path, check_calibration(result))


def read_calibration(path):
    """Read a calibration result and recompute its agreement from the pairs."""
    return check_calibration(_read_json(path), str(path))


def render_calibration(result):
    """A few lines for the screen, from the result only."""
    counts = result["counts"]
    lines = [
        f"judge {result['judge']['name']} (judge version {result['judge']['judge_version']}) against human labels: "
        f"{counts['paired']} paired items of {counts['items']} in the sample "
        f"({counts['human_labelled']} labelled by a person, {counts['judge_errors']} judge errors)"
    ]
    for weights in WEIGHTINGS:
        part = result["agreement"][weights]
        shown = "undefined" if part["estimate"] is None else f"{part['estimate']:.3f}"
        if part["low"] is None:
            interval = "no interval"
        else:
            interval = f"{part['confidence']:.0%} interval {part['low']:.3f} to {part['high']:.3f}"
        lines.append(f"  kappa, {weights} weights: {shown} ({interval}, {part['n_resamples']} resamples)")
    if result["small_sample"]:
        lines.append(f"  fewer than {SMALL_SAMPLE} pairs: the interval is rough")
    return "\n".join(lines)
