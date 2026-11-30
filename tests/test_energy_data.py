"""Slice 4: the energy CSV snapshot, the SQLite build and the 43 SQL checks."""

import hashlib
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from agent_eval_harness.energy_data import (
    COLUMNS,
    ENERGY_CSV_SHA256,
    TABLE,
    TOLERANCE,
    EnergyDataError,
    build_database,
    main,
    run_sql_checks,
    verify_snapshot,
)
from agent_eval_harness.tasks import load_task_file, parse_task_file

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "energy" / "owid_energy.csv"
DATA_README = ROOT / "data" / "energy" / "README.md"
TASK_FILE = ROOT / "tasks" / "energy" / "v1.yaml"
SCRIPT = ROOT / "scripts" / "check_energy_sql.py"

HEADER = ",".join(COLUMNS)


def write_csv(path, rows, header=HEADER):
    path.write_text("\r\n".join([header, *rows]) + "\r\n", encoding="utf-8", newline="")
    return path


def row(country="Testland", year="2020", **values):
    cells = {c: "" for c in COLUMNS}
    cells.update(country=country, year=year, **values)
    return ",".join(cells[c] for c in COLUMNS)


def one_task(checks):
    lines = ["schema_version: 1", "family: energy", "version: 1", "tasks:", "- id: t-test"]
    lines += [
        "  prompt: A question.",
        "  tools: [run_sql]",
        "  provenance: {origin: synthetic}",
        "  checker:",
        "    type: reference_answer",
        "    reference: An answer.",
        "    sql_checks:",
    ]
    for sql, expect in checks:
        lines += [f'    - sql: "{sql}"', f"      expect: {expect}"]
    if not checks:
        lines[-1] = "    sql_checks: []"
    return parse_task_file("\n".join(lines) + "\n", "inline.yaml").tasks


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "energy.db"
    build_database(CSV, path)
    return path


# The committed snapshot


def test_snapshot_hash_matches_the_constant():
    assert hashlib.sha256(CSV.read_bytes()).hexdigest() == ENERGY_CSV_SHA256


def test_snapshot_hash_and_source_commit_are_in_the_licence_note():
    note = DATA_README.read_text(encoding="utf-8")
    assert ENERGY_CSV_SHA256 in note
    assert "fdb7aeb737dd4f2755e6163f50142f5ec0e8e7fb" in note
    assert "CC BY 4.0" in note


def test_snapshot_keeps_its_line_endings_in_git():
    out = subprocess.run(
        ["git", "check-attr", "text", "--", "data/energy/owid_energy.csv"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    assert out.stdout.strip().endswith("text: unset")


def test_verify_snapshot_accepts_the_committed_file():
    verify_snapshot(CSV)


def test_verify_snapshot_refuses_a_changed_file(tmp_path):
    changed = tmp_path / "owid_energy.csv"
    changed.write_bytes(CSV.read_bytes().replace(b"784.780", b"784.781", 1))
    with pytest.raises(EnergyDataError, match="sha256"):
        verify_snapshot(changed)


# Building the database


def test_build_returns_the_row_count(tmp_path):
    assert build_database(CSV, tmp_path / "energy.db") == 7636


def test_table_has_the_snapshot_columns_and_types(db):
    con = sqlite3.connect(db)
    info = con.execute(f"PRAGMA table_info({TABLE})").fetchall()
    assert [c[1] for c in info] == list(COLUMNS)
    types = {c[1]: c[2] for c in info}
    assert types["country"] == "TEXT"
    assert types["iso_code"] == "TEXT"
    assert types["year"] == "INTEGER"
    assert {types[c] for c in COLUMNS if c not in ("country", "iso_code", "year")} == {"REAL"}


def test_database_covers_2000_to_2025_with_one_row_per_country_and_year(db):
    con = sqlite3.connect(db)
    assert con.execute(f"SELECT MIN(year), MAX(year) FROM {TABLE}").fetchone() == (2000, 2025)
    dupes = con.execute(
        f"SELECT COUNT(*) FROM (SELECT country, year FROM {TABLE} GROUP BY 1, 2 HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    assert dupes == 0


def test_empty_cells_become_null_and_numbers_become_numbers(tmp_path):
    csv_path = write_csv(tmp_path / "e.csv", [row(nuclear_electricity="12.5")])
    path = tmp_path / "e.db"
    build_database(csv_path, path)
    con = sqlite3.connect(path)
    got = con.execute(f"SELECT year, iso_code, nuclear_electricity, typeof(year) FROM {TABLE}").fetchone()
    assert got == (2020, None, 12.5, "integer")


def test_build_refuses_to_overwrite(tmp_path):
    path = tmp_path / "energy.db"
    path.write_text("keep me")
    with pytest.raises(EnergyDataError, match="exists"):
        build_database(CSV, path)
    assert path.read_text() == "keep me"


@pytest.mark.parametrize(
    "header, rows, message",
    [
        ("country,year", [], "columns"),
        (HEADER + ",extra", [], "columns"),
        (HEADER, [row() + ",1"], "line 2"),
        (HEADER, [row(year="2020.5")], "year"),
        (HEADER, [row(solar_electricity="lots")], "solar_electricity"),
        (HEADER, [row(solar_electricity="nan")], "solar_electricity"),
        (HEADER, [row(solar_electricity=" 3")], "solar_electricity"),
        (HEADER, [row(country="")], "country"),
        (HEADER, [row(), row()], "twice"),
    ],
)
def test_build_refuses_bad_rows(tmp_path, header, rows, message):
    csv_path = write_csv(tmp_path / "bad.csv", rows, header=header)
    path = tmp_path / "bad.db"
    with pytest.raises(EnergyDataError, match=message):
        build_database(csv_path, path)
    assert not path.exists()


# The 43 SQL checks from the imported tasks


def test_all_43_sql_checks_pass_on_the_snapshot(db):
    results = run_sql_checks(load_task_file(TASK_FILE).tasks, db)
    assert len(results) == 43
    assert len({r.task_id for r in results}) == 16
    failed = [r for r in results if not r.passed]
    assert failed == []


def test_tolerance_is_the_orchestrator_one():
    assert TOLERANCE == 1e-6


def test_a_wrong_expect_fails_with_the_value_it_got(db):
    sql = "SELECT nuclear_electricity FROM energy WHERE country='United States' AND year=2025"
    [result] = run_sql_checks(one_task([(sql, 784.79)]), db)
    assert not result.passed
    assert result.got == pytest.approx(784.78)
    assert "784.79" in result.detail


def test_a_value_within_tolerance_passes(db):
    sql = "SELECT nuclear_electricity FROM energy WHERE country='United States' AND year=2025"
    [result] = run_sql_checks(one_task([(sql, 784.7800005)]), db)
    assert result.passed


@pytest.mark.parametrize(
    "sql, detail",
    [
        ("SELECT nuclear_electricity FROM energy WHERE country='Nowhere'", "no row"),
        ("SELECT iso_code FROM energy WHERE country='World' AND year=2025", "not a number"),
        ("SELECT country FROM energy WHERE country='France' AND year=2025", "not a number"),
        ("SELECT year FROM energy WHERE country='France'", "more than one row"),
        ("SELECT year, year FROM energy WHERE country='France' AND year=2025", "one column"),
        ("SELECT nope FROM energy", "error"),
    ],
)
def test_checks_that_cannot_be_compared_fail_with_a_reason(db, sql, detail):
    [result] = run_sql_checks(one_task([(sql, 1)]), db)
    assert not result.passed
    assert detail in result.detail


def test_checks_cannot_write_to_the_database(db):
    [result] = run_sql_checks(one_task([("DELETE FROM energy", 0)]), db)
    assert not result.passed
    assert "readonly" in result.detail
    con = sqlite3.connect(db)
    assert con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] == 7636


def test_tasks_without_sql_checks_give_no_results(db):
    assert run_sql_checks(one_task([]), db) == []


# Command line


def test_main_prints_a_summary_and_returns_zero(capsys):
    assert main(["--csv", str(CSV), "--tasks", str(TASK_FILE)]) == 0
    assert capsys.readouterr().out.strip().endswith("32 tasks, 43 SQL checks, 0 failures")


def test_main_returns_one_and_names_the_failure(tmp_path, capsys):
    text = TASK_FILE.read_text(encoding="utf-8").replace("expect: 784.78", "expect: 999.0", 1)
    bad = tmp_path / "v1.yaml"
    bad.write_text(text, encoding="utf-8")
    assert main(["--csv", str(CSV), "--tasks", str(bad)]) == 1
    out = capsys.readouterr().out
    assert "t01-us-nuclear-share" in out
    assert "1 failures" in out


def test_main_refuses_a_changed_snapshot(tmp_path, capsys):
    changed = tmp_path / "owid_energy.csv"
    changed.write_bytes(CSV.read_bytes() + b"\r\n")
    assert main(["--csv", str(changed), "--tasks", str(TASK_FILE)]) == 2
    assert "sha256" in capsys.readouterr().err


def test_script_wrapper_runs():
    out = subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "32 tasks, 43 SQL checks, 0 failures" in out.stdout
