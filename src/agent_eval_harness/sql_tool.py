"""`run_sql`: one read-only SELECT on a SQLite database.

Four layers keep the database unchanged, each enough on its own for writes:

1. The text must be one statement that starts with SELECT or WITH. A
   trailing semicolon is fine. Python's sqlite3 refuses a second statement
   before running the first.
2. The connection is opened read-only (`mode=ro`) and `query_only` is on.
3. An authorizer allows only reading: SELECT, reading columns, recursive
   WITH and function calls. Writes, ATTACH, PRAGMA, transactions and schema
   changes are denied when the statement is prepared. `load_extension` is
   denied by name.
4. A progress handler stops a query after a fixed number of SQLite steps, so
   a runaway recursive query ends with an error instead of hanging the
   episode. The limit counts steps, not seconds, so it is the same on every
   machine.

Results come back as plain data: column names, rows as lists, and whether
the rows were cut at `max_rows`. Values JSON cannot hold are turned into
text: a non-finite number becomes "Infinity", "-Infinity" or "NaN", and a
blob becomes "<blob, N bytes>".
"""

import math
import re
import sqlite3
from pathlib import Path

from agent_eval_harness.tools import Param, Tool, ToolError

DEFAULT_MAX_ROWS = 50
DEFAULT_MAX_STEPS = 50_000_000
_STEPS_PER_CHECK = 1_000

_FIRST_WORD = re.compile(r"(?i)(select|with)\b")
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}
_DENIED_FUNCTIONS = {"load_extension"}


def _connect_read_only(db_path):
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    con.execute("PRAGMA query_only = ON")
    return con


def _authorize(action, arg1, arg2, db_name, trigger):
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _value(value):
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, bytes):
        return f"<blob, {len(value)} bytes>"
    return value


def _schema(db_path):
    con = _connect_read_only(db_path)
    try:
        tables = [
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return [
            (table, [col[1] for col in con.execute(f'PRAGMA table_info("{table}")')])
            for table in tables
        ]
    finally:
        con.close()


class SqlTool(Tool):
    """Run one read-only SELECT and return the rows."""

    name = "run_sql"
    parameters = {
        "query": Param("string", "One SQLite SELECT statement (WITH ... SELECT is fine)."),
    }

    def __init__(self, db_path, max_rows=DEFAULT_MAX_ROWS, max_steps=DEFAULT_MAX_STEPS):
        db_path = Path(db_path)
        if not db_path.is_file():
            raise FileNotFoundError(f"{db_path}: no such database file")
        self.db_path = db_path
        self.max_rows = max_rows
        self.max_steps = max_steps
        tables = "; ".join(f"{table}({', '.join(columns)})" for table, columns in _schema(db_path))
        self.description = (
            "Run one read-only SQL SELECT on a SQLite database and get the rows back. "
            f"Tables: {tables}. At most {max_rows} rows are returned."
        )

    def run(self, query):
        text = query.strip()
        if not text:
            raise ToolError("the query is empty")
        if not _FIRST_WORD.match(text):
            raise ToolError("only one SELECT statement is allowed (WITH ... SELECT is fine)")

        checks = 0
        stopped = False

        def progress():
            nonlocal checks, stopped
            checks += 1
            if checks * _STEPS_PER_CHECK > self.max_steps:
                stopped = True
                return 1
            return 0

        con = _connect_read_only(self.db_path)
        try:
            con.set_authorizer(_authorize)
            con.set_progress_handler(progress, _STEPS_PER_CHECK)
            try:
                cursor = con.execute(text)
                rows = cursor.fetchmany(self.max_rows + 1)
                columns = [item[0] for item in cursor.description or ()]
            except (sqlite3.ProgrammingError, sqlite3.Warning) as error:
                raise ToolError(f"only one statement is allowed ({error})") from None
            except sqlite3.DatabaseError as error:
                if stopped:
                    raise ToolError(f"the query was stopped: step limit of {self.max_steps} reached") from None
                if "not authorized" in str(error):
                    raise ToolError("the query may only read data") from None
                raise ToolError(f"SQL error: {error}") from None
        finally:
            con.close()
        return {
            "columns": columns,
            "rows": [[_value(v) for v in row] for row in rows[: self.max_rows]],
            "truncated": len(rows) > self.max_rows,
        }
