"""Slice 12: the fixed train and held-out split, its content hashes, and the train-side loader."""

import copy
import hashlib
import json
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from agent_eval_harness.derive_facts import load_derived_checkers
from agent_eval_harness.reward import reward_specs
from agent_eval_harness.splits import (
    CANDIDATES,
    FACTS_FILES,
    HELDOUT_FRACTION,
    SEED,
    SIDES,
    SPLIT_FORMAT,
    TASK_FILES,
    HeldOutError,
    SplitError,
    check_split,
    load_side,
    load_split,
    main,
    make_split,
    parse_split,
    render,
    strata,
    task_content_hash,
)
from agent_eval_harness.tasks import load_task_file, parse_task_file

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "splits" / "v1.json"
ENERGY = load_task_file(ROOT / "tasks" / "energy" / "v1.yaml").tasks
FACTS = load_derived_checkers(ROOT / "tasks" / "energy" / "v1.numeric_facts.json")

# The sha256 of each committed split file. A split file never changes once
# committed: a changed task or a changed rule means a new split version in a
# new file, and a new line here.
KNOWN_SPLIT_FILES = {
    1: "ad03c052f7b2851b1195045c3e5c5d7d73390d2e004688678cd12596b081e3f5",
}


def _data():
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def _sides(data):
    return {row["id"]: row["side"] for row in data["tasks"]}


# The committed file


def test_committed_split_file_is_pinned():
    digest = hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest()
    assert KNOWN_SPLIT_FILES[1] == digest, (
        "splits/v1.json changed. A committed split never changes: write splits/v2.json with "
        "split_version 2 and add its hash to KNOWN_SPLIT_FILES"
    )


def test_committed_split_is_what_the_rule_gives():
    fresh = render(make_split(ENERGY, FACTS, version=1))
    assert SPLIT_FILE.read_text(encoding="utf-8") == fresh


def test_committed_split_matches_the_current_tasks():
    split = load_split(SPLIT_FILE)
    check_split(split, ENERGY, FACTS)
    assert split["split_version"] == 1
    assert split["format"] == SPLIT_FORMAT
    assert split["task_files"] == [p.as_posix() for p in TASK_FILES]
    assert split["facts_files"] == [p.as_posix() for p in FACTS_FILES]


def test_committed_split_sizes_and_balance():
    split = load_split(SPLIT_FILE)
    sides = _sides(split)
    assert len(sides) == 32
    assert [row["id"] for row in split["tasks"]] == [t.id for t in ENERGY]
    heldout = [i for i, s in sides.items() if s == "heldout"]
    assert len(heldout) == 12 == round(32 * HELDOUT_FRACTION)
    assert split["counts"] == {"train": 20, "heldout": 12}
    # Every stratum is within half a task of its share. 3/8 of 17 docs tasks
    # is 6.375, so 6 or 7 held out would both be fine; 5 would not.
    for name, row in split["strata"].items():
        assert abs(row["heldout"] - HELDOUT_FRACTION * row["total"]) <= Fraction(1, 2), name
    names = set(split["strata"])
    assert names == {
        "numeric_facts",
        "source:arxiv",
        "source:docs",
        "source:sql",
        "source:web",
        "source:wikipedia",
    }


def test_both_sides_have_tasks_of_every_stratum():
    split = load_split(SPLIT_FILE)
    for name, row in split["strata"].items():
        assert 0 < row["heldout"] < row["total"], name


# Content hashes


def test_content_hash_covers_the_task_and_its_derived_checker():
    task = ENERGY[0]
    assert task.id in FACTS
    base = task_content_hash(task, FACTS[task.id])
    assert base == task_content_hash(task, copy.deepcopy(FACTS[task.id]))
    assert len(base) == 64

    changed_fact = copy.deepcopy(FACTS[task.id])
    changed_fact["facts"][0]["tolerance"] *= 2
    assert task_content_hash(task, changed_fact) != base
    assert task_content_hash(task, None) != base


@pytest.mark.parametrize(
    "old, new",
    [
        ("What share of U.S. electricity", "What part of U.S. electricity"),  # prompt
        ("784.78 TWh", "784.8 TWh"),  # reference answer
        ("  - source:docs\n- id: t02", "  - source:docs\n  - extra\n- id: t02"),  # tags
    ],
)
def test_content_hash_sees_a_change_in_the_task_file(old, new):
    text = (ROOT / "tasks" / "energy" / "v1.yaml").read_text(encoding="utf-8")
    assert text.count(old) == 1
    changed = parse_task_file(text.replace(old, new)).tasks[0]
    assert changed.id == ENERGY[0].id
    assert task_content_hash(changed, FACTS[changed.id]) != task_content_hash(ENERGY[0], FACTS[changed.id])


# Checking a split against the tasks


def _changed_prompt_tasks():
    text = (ROOT / "tasks" / "energy" / "v1.yaml").read_text(encoding="utf-8")
    return parse_task_file(text.replace("What share of U.S. electricity", "What part of U.S. electricity")).tasks


def test_check_split_refuses_a_changed_task():
    with pytest.raises(SplitError, match=r"t01-us-nuclear-share.*changed.*new split version"):
        check_split(load_split(SPLIT_FILE), _changed_prompt_tasks(), FACTS)


def test_check_split_refuses_a_changed_derived_checker():
    facts = copy.deepcopy(FACTS)
    facts["t04-caiso-solar"]["facts"][0]["value"] = 9.0
    with pytest.raises(SplitError, match=r"t04-caiso-solar.*changed"):
        check_split(load_split(SPLIT_FILE), ENERGY, facts)


def test_check_split_refuses_a_new_or_missing_task():
    split = load_split(SPLIT_FILE)
    trimmed = copy.deepcopy(split)
    _drop_row(trimmed, "t32-france-nuclear")
    with pytest.raises(SplitError, match=r"not in split v1: t32-france-nuclear"):
        check_split(parse_split(trimmed), ENERGY, FACTS)
    with pytest.raises(SplitError, match=r"in split v1 but not loaded: t32-france-nuclear"):
        check_split(split, ENERGY[:-1], {k: v for k, v in FACTS.items() if k != "t32-france-nuclear"})


def _drop_row(data, task_id):
    """Drop one task from split data and fix the totals, so only the missing task is wrong."""
    row = next(r for r in data["tasks"] if r["id"] == task_id)
    data["tasks"].remove(row)
    data["counts"][row["side"]] -= 1
    data["content_sha256"] = _combined(data["tasks"])


def _combined(rows):
    lines = "".join(f"{r['id']} {r['side']} {r['content_sha256']}\n" for r in rows)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def test_combined_hash_rule_is_the_one_in_the_file():
    data = _data()
    assert data["content_sha256"] == _combined(data["tasks"])


# Reading split files strictly


def _bad(mutate):
    data = _data()
    mutate(data)
    return data


BAD_FILES = [
    ("unknown key", lambda d: d.update(extra=1), "unknown key"),
    ("missing key", lambda d: d.pop("seed"), "missing key"),
    ("format", lambda d: d.update(format="other"), "format must be"),
    ("format version", lambda d: d.update(format_version=2), "format_version must be 1"),
    ("split version bool", lambda d: d.update(split_version=True), "split_version"),
    ("split version zero", lambda d: d.update(split_version=0), "split_version"),
    ("side", lambda d: d["tasks"][0].update(side="test"), "side must be one of train, heldout"),
    ("row key", lambda d: d["tasks"][0].update(answer="x"), "unknown key"),
    ("row hash", lambda d: d["tasks"][0].update(content_sha256="abc"), "64 lower case hex"),
    ("duplicate id", lambda d: d["tasks"].append(dict(d["tasks"][0])), "twice"),
    ("counts", lambda d: d["counts"].update(train=19), "counts"),
    ("combined hash", lambda d: d.update(content_sha256="0" * 64), "content_sha256 does not match"),
    ("absolute path", lambda d: d.update(task_files=["/etc/tasks.yaml"]), "relative"),
    ("parent path", lambda d: d.update(facts_files=["../x.json"]), "relative"),
    ("tasks not a list", lambda d: d.update(tasks={}), "tasks must be a list"),
    ("no held-out task", lambda d: [r.update(side="train") for r in d["tasks"]], "counts"),
]


@pytest.mark.parametrize("name, mutate, message", BAD_FILES, ids=[b[0] for b in BAD_FILES])
def test_parse_split_refuses_bad_data(name, mutate, message):
    with pytest.raises(SplitError, match=message):
        parse_split(_bad(mutate))


def test_parse_split_refuses_a_split_with_one_side_empty():
    def all_train(d):
        for r in d["tasks"]:
            r["side"] = "train"
        d["counts"] = {"train": 32, "heldout": 0}
        d["content_sha256"] = _combined(d["tasks"])

    with pytest.raises(SplitError, match="both sides"):
        parse_split(_bad(all_train))


def test_load_split_reports_bad_json(tmp_path):
    path = tmp_path / "v1.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(SplitError, match="not JSON"):
        load_split(path)


# Making a split


def test_make_split_is_deterministic_and_ignores_task_order():
    a = make_split(ENERGY, FACTS, version=1)
    b = make_split(tuple(reversed(ENERGY)), FACTS, version=1)
    assert a == make_split(ENERGY, FACTS, version=1)
    assert _sides(a) == _sides(b)
    assert [r["id"] for r in b["tasks"]] == [t.id for t in reversed(ENERGY)]


def test_make_split_records_its_settings():
    data = make_split(ENERGY, FACTS, version=1)
    assert data["seed"] == SEED
    assert data["heldout_fraction"] == "3/8"
    assert data["candidates"] == CANDIDATES
    assert 0 <= data["chosen_candidate"] < CANDIDATES
    assert parse_split(data) == data


def test_make_split_with_another_seed_gives_another_split():
    assert _sides(make_split(ENERGY, FACTS, version=1, seed=SEED + 1)) != _sides(make_split(ENERGY, FACTS, version=1))


def test_make_split_does_not_change_its_inputs():
    facts = copy.deepcopy(FACTS)
    make_split(ENERGY, facts, version=1)
    assert facts == FACTS


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"fraction": Fraction(0)}, "fraction"),
        ({"fraction": Fraction(1)}, "fraction"),
        ({"fraction": 0.375}, "fraction"),
        ({"candidates": 0}, "candidates"),
        ({"version": 0}, "version"),
    ],
)
def test_make_split_refuses_bad_settings(kwargs, message):
    settings = {"version": 1, **kwargs}
    with pytest.raises(SplitError, match=message):
        make_split(ENERGY, FACTS, **settings)


def test_make_split_refuses_too_few_tasks_and_unknown_fact_ids():
    with pytest.raises(SplitError, match="both sides"):
        make_split(ENERGY[:1], {k: v for k, v in FACTS.items() if k == ENERGY[0].id}, version=1)
    with pytest.raises(SplitError, match="no-such-task"):
        make_split(ENERGY, {**FACTS, "no-such-task": FACTS[ENERGY[0].id]}, version=1)


def test_strata_are_the_source_tags_and_numeric_facts():
    by_id = {t.id: t for t in ENERGY}
    assert strata(by_id["t01-us-nuclear-share"], FACTS) == ["source:sql", "source:docs", "numeric_facts"]
    assert strata(by_id["t02-ercot-peak"], FACTS) == ["source:web", "source:docs"]  # tag order


# The train side


def test_train_side_holds_only_train_tasks_and_facts():
    sides = _sides(_data())
    train = load_side("train", SPLIT_FILE, root=ROOT)
    assert train.side == "train"
    assert train.split_version == 1
    assert [t.id for t in train.tasks] == [t.id for t in ENERGY if sides[t.id] == "train"]
    assert set(train.facts) == {i for i in FACTS if sides[i] == "train"}
    assert train.ids == frozenset(t.id for t in train.tasks)


def test_heldout_side_is_the_other_part():
    train = load_side("train", SPLIT_FILE, root=ROOT)
    heldout = load_side("heldout", SPLIT_FILE, root=ROOT)
    assert train.ids.isdisjoint(heldout.ids)
    assert train.ids | heldout.ids == {t.id for t in ENERGY}
    assert set(train.facts) | set(heldout.facts) == set(FACTS)


def test_train_side_holds_no_heldout_id_or_answer_text():
    train = load_side("train", SPLIT_FILE, root=ROOT)
    heldout = load_side("heldout", SPLIT_FILE, root=ROOT)
    dump = json.dumps(
        {"tasks": [t.to_dict() for t in train.tasks], "facts": train.facts, "repr": repr(train)},
        ensure_ascii=False,
    )
    train_text = json.dumps([t.to_dict() for t in train.tasks], ensure_ascii=False)
    for task in heldout.tasks:
        assert task.id not in dump
        reference = task.checker["reference"]
        assert reference not in dump
        for check in task.checker["sql_checks"]:
            if check["sql"] not in train_text:
                assert check["sql"] not in dump


def test_train_side_refuses_a_heldout_task_by_name():
    train = load_side("train", SPLIT_FILE, root=ROOT)
    heldout_id = next(i for i, s in _sides(_data()).items() if s == "heldout")
    with pytest.raises(HeldOutError, match=f"{heldout_id} is held out in split v1"):
        train.task(heldout_id)
    with pytest.raises(KeyError, match="no-such-task"):
        train.task("no-such-task")
    first = train.tasks[0]
    assert train.task(first.id) is first


def test_train_side_gives_reward_specs_for_its_tasks():
    train = load_side("train", SPLIT_FILE, root=ROOT)
    specs = reward_specs(train.tasks, train.facts)
    assert len(specs) == 20
    # All facts with only the train tasks is refused: facts are filtered with the tasks.
    with pytest.raises(Exception, match="not in"):
        reward_specs(train.tasks, FACTS)


def test_load_side_refuses_an_unknown_side():
    with pytest.raises(SplitError, match="side must be one of train, heldout"):
        load_side("test", SPLIT_FILE, root=ROOT)
    assert SIDES == ("train", "heldout")


def test_load_side_refuses_tasks_that_changed(tmp_path):
    root = _copy_inputs(tmp_path)
    task_file = root / "tasks" / "energy" / "v1.yaml"
    text = task_file.read_text(encoding="utf-8")
    task_file.write_text(text.replace("What share of U.S. electricity", "What part of U.S. electricity"), encoding="utf-8")
    with pytest.raises(SplitError, match="t01-us-nuclear-share.*changed"):
        load_side("train", root / "splits" / "v1.json", root=root)


# The script


def _copy_inputs(tmp_path):
    root = tmp_path / "repo"
    for rel in [*TASK_FILES, *FACTS_FILES, Path("splits") / "v1.json"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    return root


def test_main_check_passes_on_the_committed_file(tmp_path, capsys):
    root = _copy_inputs(tmp_path)
    assert main(["--check"], root=root) == 0
    assert "up to date" in capsys.readouterr().out


def test_main_check_fails_on_a_changed_file(tmp_path, capsys):
    root = _copy_inputs(tmp_path)
    path = root / "splits" / "v1.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"seed": 12', '"seed": 13'), encoding="utf-8")
    assert main(["--check"], root=root) == 1
    assert "out of date" in capsys.readouterr().out


def test_main_writes_the_file_only_when_missing(tmp_path, capsys):
    root = _copy_inputs(tmp_path)
    path = root / "splits" / "v1.json"
    path.unlink()
    assert main([], root=root) == 0
    assert path.read_bytes() == SPLIT_FILE.read_bytes()
    # A committed split is never overwritten.
    assert main([], root=root) == 2
    assert "already exists" in capsys.readouterr().err
