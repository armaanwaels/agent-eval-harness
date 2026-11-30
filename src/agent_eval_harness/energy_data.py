"""The energy data snapshot: build the SQLite database and rerun the SQL checks.

The CSV is `data/energy/owid_energy.csv`, an unchanged copy of `data/owid_energy.csv`
from armaanwaels/multi-agent-research-orchestrator at commit fdb7aeb. It is a
column and year subset of the Our World in Data energy dataset (CC BY 4.0). See
`data/energy/README.md`.

The database has one table, `energy`, with the same columns and column types as
the orchestrator's `build_database`, so the imported SQL checks mean the same
thing here. Two differences, both stricter:

- Values are parsed in Python before they reach SQLite. A cell that is not a
  number, a year that is not a whole number, a missing country, a short or long
  row and a repeated (country, year) pair are errors, not silent NULLs or text.
- An existing database file is never overwritten.

`run_sql_checks` reruns the `sql_checks` stored in each task's checker on a
read-only connection. These checks test the reference answers against the data.
They do not grade an agent. That arrives with slices 9 and 10.
"""

import argparse
import csv
import hashlib
import math
import re
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from agent_eval_harness.tasks import load_tasks

TABLE = "energy"
ENERGY_CSV_SHA256 = "5054afca6d1da6ebfecccc752284e29858df3db4444518a3e79f51eb0613a844"

# The same absolute tolerance as evals/check_tasks.py in the orchestrator.
TOLERANCE = 1e-6

COLUMNS = (
    "country",
    "year",
    "iso_code",
    "population",
    "electricity_generation",
    "electricity_demand",
    "coal_electricity",
    "gas_electricity",
    "oil_electricity",
    "nuclear_electricity",
    "hydro_electricity",
    "solar_electricity",
    "wind_electricity",
    "renewables_electricity",
    "fossil_electricity",
    "low_carbon_electricity",
    "renewables_share_elec",
    "solar_share_elec",
    "wind_share_elec",
    "coal_share_elec",
    "nuclear_share_elec",
    "fossil_share_elec",
    "carbon_intensity_elec",
    "primary_energy_consumption",
    "energy_per_capita",
    "per_capita_electricity",
    "greenhouse_gas_emissions",
)
_TEXT = ("country", "iso_code")
_YEAR = re.compile(r"[0-9]{4}")


def _sql_type(column):
    if column in _TEXT:
        return "TEXT"
    return "INTEGER" if column == "year" else "REAL"


class EnergyDataError(ValueError):
    """The snapshot or the database is not what this module expects."""


@dataclass(frozen=True)
class CheckResult:
    task_id: str
    sql: str
    expect: float
    got: object
    passed: bool
    detail: str


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_snapshot(csv_path, sha256=ENERGY_CSV_SHA256):
    """Raise EnergyDataError unless the file has the expected sha256."""
    got = file_sha256(csv_path)
    if got != sha256:
        raise EnergyDataError(f"{csv_path}: sha256 is {got}, expected {sha256}")


def _cell(column, value, where):
    if value == "":
        if column == "country":
            raise EnergyDataError(f"{where}: country is empty")
        return None
    if column in _TEXT:
        return value
    if column == "year":
        if not _YEAR.fullmatch(value):
            raise EnergyDataError(f"{where}: year {value!r} is not a four digit year")
        return int(value)
    try:
        number = float(value) if value == value.strip() else None
    except ValueError:
        number = None
    if number is None or not math.isfinite(number):
        raise EnergyDataError(f"{where}: {column} {value!r} is not a finite number")
    return number


def _read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if tuple(header or ()) != COLUMNS:
            raise EnergyDataError(f"{csv_path}: columns do not match the energy snapshot columns")
        rows, seen = [], set()
        for cells in reader:
            where = f"{csv_path}, line {reader.line_num}"
            if len(cells) != len(COLUMNS):
                raise EnergyDataError(f"{where}: {len(cells)} cells, expected {len(COLUMNS)}")
            values = [_cell(c, v, where) for c, v in zip(COLUMNS, cells)]
            key = (values[0], values[1])
            if key in seen:
                raise EnergyDataError(f"{where}: {key[0]} {key[1]} appears twice")
            seen.add(key)
            rows.append(values)
    return rows


def build_database(csv_path, db_path):
    """Build the `energy` table in a new SQLite file. Returns the row count.

    The whole CSV is read and checked before the file is created, so a bad CSV
    leaves nothing behind.
    """
    db_path = Path(db_path)
    if db_path.exists():
        raise EnergyDataError(f"{db_path} exists; build into a new path")
    rows = _read_rows(csv_path)
    columns = ", ".join(f"{c} {_sql_type(c)}" for c in COLUMNS)
    con = sqlite3.connect(db_path)
    try:
        con.execute(f"CREATE TABLE {TABLE} ({columns})")
        con.executemany(f"INSERT INTO {TABLE} VALUES ({', '.join('?' * len(COLUMNS))})", rows)
        con.execute(f"CREATE UNIQUE INDEX idx_country_year ON {TABLE}(country, year)")
        con.commit()
    finally:
        con.close()
    return len(rows)


def _connect_read_only(db_path):
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)


def _check(con, task_id, sql, expect):
    def result(got, passed, detail):
        return CheckResult(task_id, sql, expect, got, passed, detail)

    try:
        cur = con.execute(sql)
        if cur.description is None or len(cur.description) != 1:
            return result(None, False, "the query must return one column")
        rows = cur.fetchmany(2)
    except sqlite3.Error as exc:
        return result(None, False, f"error: {exc}")
    if not rows:
        return result(None, False, "no row")
    if len(rows) > 1:
        return result(None, False, "more than one row")
    got = rows[0][0]
    if not isinstance(got, (int, float)):
        return result(got, False, f"{got!r} is not a number")
    if abs(got - expect) > TOLERANCE:
        return result(got, False, f"got {got}, expected {expect}")
    return result(got, True, "ok")


def run_sql_checks(tasks, db_path):
    """Rerun each task's `sql_checks` on a read-only connection, in task order."""
    con = _connect_read_only(db_path)
    try:
        return [
            _check(con, task.id, check["sql"], check["expect"])
            for task in tasks
            for check in task.checker.get("sql_checks", ())
        ]
    finally:
        con.close()


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(
        description="Build the energy database in a temporary folder and rerun every SQL check."
    )
    parser.add_argument("--csv", type=Path, help="energy CSV snapshot")
    parser.add_argument("--tasks", type=Path, nargs="+", help="task files")
    args = parser.parse_args(argv)
    csv_path = args.csv or (root and Path(root) / "data" / "energy" / "owid_energy.csv")
    task_paths = args.tasks or (root and [Path(root) / "tasks" / "energy" / "v1.yaml"])
    if not csv_path or not task_paths:
        parser.error("--csv and --tasks are required")

    try:
        verify_snapshot(csv_path)
        tasks = load_tasks(task_paths)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "energy.db"
            build_database(csv_path, db_path)
            results = run_sql_checks(tasks, db_path)
    except (EnergyDataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    failures = [r for r in results if not r.passed]
    for r in failures:
        print(f"{r.task_id}: {r.sql} -> {r.detail}")
    print(f"{len(tasks)} tasks, {len(results)} SQL checks, {len(failures)} failures")
    return 1 if failures else 0
