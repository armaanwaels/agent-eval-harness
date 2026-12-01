"""Slice 5: the tool interface, the registry, call records and `run_sql`."""

import json
import sqlite3
from pathlib import Path

import pytest

from agent_eval_harness.energy_data import build_database
from agent_eval_harness.sql_tool import SqlTool, _authorize, _connect_read_only
from agent_eval_harness.tools import (
    ERROR_KINDS,
    Param,
    Tool,
    ToolBox,
    ToolCall,
    ToolError,
    ToolRegistry,
)
from agent_eval_harness.tasks import load_task_file

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "energy" / "owid_energy.csv"
TASK_FILE = ROOT / "tasks" / "energy" / "v1.yaml"


# Helpers


class FakeClock:
    """A clock that moves forward by a fixed step each time it is read."""

    def __init__(self, step=0.25):
        self.now = 100.0
        self.step = step

    def __call__(self):
        value = self.now
        self.now += self.step
        return value


class Echo(Tool):
    name = "echo"
    description = "Return the text, repeated."
    parameters = {
        "text": Param("string", "Text to echo."),
        "times": Param("integer", "How many times.", required=False),
    }

    def run(self, text, times=1):
        return {"text": text * times}


class Broken(Tool):
    name = "broken"
    description = "Always fails with a bug."
    parameters = {}

    def run(self):
        raise KeyError("secret detail")


class Refuses(Tool):
    name = "refuses"
    description = "Always refuses."
    parameters = {}

    def run(self):
        raise ToolError("nothing here")


class Types(Tool):
    name = "types"
    description = "Takes one of each type."
    parameters = {
        "s": Param("string", "a"),
        "i": Param("integer", "b"),
        "n": Param("number", "c"),
        "b": Param("boolean", "d"),
    }

    def run(self, s, i, n, b):
        return {"ok": True}


def registry(*tools):
    reg = ToolRegistry()
    for tool in tools:
        reg.register(tool)
    return reg


@pytest.fixture
def small_db(tmp_path):
    path = tmp_path / "small.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (name TEXT, value REAL, data BLOB)")
    con.executemany(
        "INSERT INTO t VALUES (?, ?, ?)",
        [(f"row{i}", float(i), None) for i in range(10)],
    )
    con.execute("INSERT INTO t VALUES ('blob', 1e999, x'00ff')")
    con.commit()
    con.close()
    return path


@pytest.fixture(scope="module")
def energy_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("energy") / "energy.db"
    build_database(CSV, path)
    return path


# Tool definitions and the registry


def test_tool_spec_is_plain_data():
    spec = Echo().spec()
    assert spec == {
        "name": "echo",
        "description": "Return the text, repeated.",
        "parameters": {
            "text": {"type": "string", "description": "Text to echo.", "required": True},
            "times": {"type": "integer", "description": "How many times.", "required": False},
        },
    }
    json.dumps(spec)


def test_param_type_must_be_known():
    with pytest.raises(ValueError, match="type"):
        Param("list", "nope")


def test_registry_register_get_and_names():
    reg = registry(Echo(), Refuses())
    assert reg.names() == ("echo", "refuses")
    assert "echo" in reg and "nope" not in reg
    assert isinstance(reg.get("echo"), Echo)
    with pytest.raises(KeyError):
        reg.get("nope")


def test_registry_refuses_same_name_twice():
    reg = registry(Echo())
    with pytest.raises(ValueError, match="echo"):
        reg.register(Echo())


@pytest.mark.parametrize("bad", ["", "Echo", "1tool", "has space", "dash-name"])
def test_registry_refuses_bad_names(bad):
    tool = Echo()
    tool.name = bad
    with pytest.raises(ValueError, match="name"):
        ToolRegistry().register(tool)


def test_registry_refuses_non_tools():
    with pytest.raises(TypeError):
        ToolRegistry().register(object())


def test_unknown_tools_for_energy_tasks():
    tasks = load_task_file(TASK_FILE).tasks
    class StubSql(Refuses):
        name = "run_sql"

    reg = registry(StubSql())
    sql_only = [t for t in tasks if t.tools == ("run_sql",)]
    assert sql_only, "expected some tasks that use run_sql alone"
    for task in sql_only:
        assert reg.unknown_tools(task) == ()
    with_docs = [t for t in tasks if "search_docs" in t.tools]
    assert with_docs
    for task in with_docs:
        assert "search_docs" in reg.unknown_tools(task)
        assert "run_sql" not in reg.unknown_tools(task)


# The toolbox: allowed tools, argument checks and the call record


def test_toolbox_needs_allowed_tools_to_be_registered():
    with pytest.raises(ValueError, match="missing"):
        ToolBox(registry(Echo()), allowed=["echo", "missing"])


def test_toolbox_specs_show_only_allowed_tools():
    box = ToolBox(registry(Echo(), Refuses()), allowed=["echo"])
    assert [s["name"] for s in box.specs()] == ["echo"]


def test_successful_call_is_recorded():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock(0.5))
    call = box.call("echo", {"text": "ab", "times": 2})
    assert isinstance(call, ToolCall)
    assert call.ok and call.error is None and call.error_kind is None
    assert call.index == 0
    assert call.tool == "echo"
    assert call.arguments == {"text": "ab", "times": 2}
    assert call.result == {"text": "abab"}
    assert call.duration_s == 0.5
    assert box.calls == (call,)


def test_calls_are_numbered_in_order():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    first = box.call("echo", {"text": "a"})
    second = box.call("nope", {})
    third = box.call("echo", {"text": "b"})
    assert [c.index for c in box.calls] == [0, 1, 2]
    assert box.calls == (first, second, third)


def test_record_is_plain_json():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    record = box.call("echo", {"text": "x"}).to_dict()
    assert json.loads(json.dumps(record)) == record
    assert set(record) == {
        "index", "tool", "arguments", "ok", "result", "error", "error_kind", "duration_s",
    }


def test_record_does_not_share_the_caller_arguments():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    args = {"text": "x"}
    call = box.call("echo", args)
    args["text"] = "changed"
    assert call.arguments == {"text": "x"}
    call.to_dict()["arguments"]["text"] = "changed again"
    assert call.arguments == {"text": "x"}


def test_unknown_tool_is_recorded_not_raised():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    call = box.call("nope", {"a": 1})
    assert not call.ok
    assert call.error_kind == "unknown_tool"
    assert "nope" in call.error
    assert call.result is None
    assert call.arguments == {"a": 1}


def test_registered_but_not_allowed_tool_is_refused():
    box = ToolBox(registry(Echo(), Refuses()), allowed=["echo"], clock=FakeClock())
    call = box.call("refuses", {})
    assert not call.ok
    assert call.error_kind == "not_allowed"


@pytest.mark.parametrize(
    "arguments, words",
    [
        ({}, "missing"),
        ({"text": "a", "extra": 1}, "unknown"),
        ({"text": 3}, "string"),
        ({"text": "a", "times": "2"}, "integer"),
        ({"text": "a", "times": True}, "integer"),
        ({"text": "a", "times": 2.0}, "integer"),
        ({"text": None}, "string"),
    ],
)
def test_bad_arguments_are_recorded(arguments, words):
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    call = box.call("echo", arguments)
    assert not call.ok
    assert call.error_kind == "bad_arguments"
    assert words in call.error


def test_arguments_must_be_a_mapping():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    call = box.call("echo", ["text"])
    assert call.error_kind == "bad_arguments"
    assert call.arguments == ["text"]


def test_arguments_that_are_not_json_are_recorded_as_text():
    box = ToolBox(registry(Echo()), allowed=["echo"], clock=FakeClock())
    call = box.call("echo", {"text": object()})
    assert call.error_kind == "bad_arguments"
    record = call.to_dict()
    assert json.loads(json.dumps(record)) == record
    assert isinstance(record["arguments"], str)


def test_number_and_boolean_types():
    box = ToolBox(registry(Types()), allowed=["types"], clock=FakeClock())
    assert box.call("types", {"s": "x", "i": 1, "n": 1, "b": False}).ok
    assert box.call("types", {"s": "x", "i": 1, "n": 1.5, "b": True}).ok
    assert box.call("types", {"s": "x", "i": 1, "n": True, "b": True}).error_kind == "bad_arguments"
    assert box.call("types", {"s": "x", "i": 1, "n": 1.0, "b": 1}).error_kind == "bad_arguments"
    nan = box.call("types", {"s": "x", "i": 1, "n": float("nan"), "b": True})
    assert nan.error_kind == "bad_arguments"


def test_tool_error_is_shown_as_its_message():
    box = ToolBox(registry(Refuses()), allowed=["refuses"], clock=FakeClock())
    call = box.call("refuses", {})
    assert not call.ok
    assert call.error_kind == "tool_error"
    assert call.error == "nothing here"


def test_a_bug_in_a_tool_is_a_crash_and_hides_the_detail():
    box = ToolBox(registry(Broken()), allowed=["broken"], clock=FakeClock(1.0))
    call = box.call("broken", {})
    assert not call.ok
    assert call.error_kind == "crash"
    assert "KeyError" in call.error
    assert "secret detail" not in call.error
    assert call.duration_s == 1.0


def test_error_kinds_are_the_documented_set():
    assert ERROR_KINDS == ("unknown_tool", "not_allowed", "bad_arguments", "tool_error", "crash")


def test_result_that_is_not_json_is_a_crash():
    class Weird(Tool):
        name = "weird"
        description = "Returns something JSON cannot hold."
        parameters = {}

        def run(self):
            return {"value": {1, 2}}

    box = ToolBox(registry(Weird()), allowed=["weird"], clock=FakeClock())
    call = box.call("weird", {})
    assert call.error_kind == "crash"
    assert call.result is None


# run_sql


def sql_box(db_path, **settings):
    return ToolBox(registry(SqlTool(db_path, **settings)), allowed=["run_sql"], clock=FakeClock())


def test_run_sql_spec_names_the_tables_and_columns(small_db):
    spec = SqlTool(small_db).spec()
    assert spec["name"] == "run_sql"
    assert list(spec["parameters"]) == ["query"]
    assert "t(name, value, data)" in spec["description"]


def test_run_sql_needs_an_existing_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        SqlTool(tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()


def test_run_sql_returns_columns_and_rows(small_db):
    call = sql_box(small_db).call("run_sql", {"query": "SELECT name, value FROM t WHERE value < 2 ORDER BY value"})
    assert call.ok, call.error
    assert call.result == {
        "columns": ["name", "value"],
        "rows": [["row0", 0.0], ["row1", 1.0]],
        "truncated": False,
    }


def test_run_sql_allows_one_trailing_semicolon_and_with(small_db):
    box = sql_box(small_db)
    assert box.call("run_sql", {"query": "SELECT count(*) FROM t;"}).result["rows"] == [[11]]
    with_call = box.call("run_sql", {"query": "WITH x AS (SELECT value FROM t) SELECT max(value) FROM x WHERE value < 9"})
    assert with_call.ok and with_call.result["rows"] == [[8.0]]


def test_run_sql_cuts_long_results(small_db):
    call = sql_box(small_db, max_rows=3).call("run_sql", {"query": "SELECT name FROM t ORDER BY rowid"})
    assert call.ok
    assert call.result["rows"] == [["row0"], ["row1"], ["row2"]]
    assert call.result["truncated"] is True


def test_run_sql_makes_values_json_safe(small_db):
    call = sql_box(small_db).call("run_sql", {"query": "SELECT value, data FROM t WHERE name = 'blob'"})
    assert call.ok
    assert call.result["rows"] == [["Infinity", "<blob, 2 bytes>"]]
    record = call.to_dict()
    assert json.loads(json.dumps(record, allow_nan=False)) == record


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM t",
        "UPDATE t SET value = 0",
        "INSERT INTO t VALUES ('x', 1, NULL)",
        "DROP TABLE t",
        "CREATE TABLE u (a)",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA table_info(t)",
        "PRAGMA query_only = OFF",
        "VACUUM",
        "BEGIN",
        "SELECT 1; DELETE FROM t",
        "SELECT 1; SELECT 2",
        "WITH x AS (SELECT 1) DELETE FROM t",
        "",
        "   ",
        ";",
    ],
)
def test_run_sql_refuses_anything_but_one_select(small_db, query):
    call = sql_box(small_db).call("run_sql", {"query": query})
    assert not call.ok
    assert call.error_kind == "tool_error"
    con = sqlite3.connect(small_db)
    try:
        assert con.execute("SELECT count(*) FROM t").fetchone() == (11,)
        assert [r[0] for r in con.execute("SELECT name FROM sqlite_master")] == ["t"]
    finally:
        con.close()


@pytest.mark.parametrize("query", ["PRAGMA table_info(t)", "VACUUM", "-- note\nSELECT 1", ";"])
def test_run_sql_first_word_check_gives_a_clear_message(small_db, query):
    call = sql_box(small_db).call("run_sql", {"query": query})
    assert call.error == "only one SELECT statement is allowed (WITH ... SELECT is fine)"


def test_run_sql_second_statement_message(small_db):
    call = sql_box(small_db).call("run_sql", {"query": "SELECT 1; SELECT 2"})
    assert call.error.startswith("only one statement is allowed")


def test_run_sql_refuses_writes_even_inside_a_select(small_db):
    call = sql_box(small_db).call("run_sql", {"query": "SELECT load_extension('x')"})
    assert not call.ok and call.error_kind == "tool_error"


def test_run_sql_authorizer_denies_writes_that_pass_the_first_word_check(small_db):
    call = sql_box(small_db).call("run_sql", {"query": "WITH x AS (SELECT 1) DELETE FROM t"})
    assert call.error == "the query may only read data"


def test_run_sql_connection_is_read_only_without_the_authorizer(small_db):
    con = _connect_read_only(small_db)
    try:
        assert con.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("DELETE FROM t")
        # Each layer holds on its own: with query_only off, the file mode still refuses.
        con.execute("PRAGMA query_only = OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("DELETE FROM t")
    finally:
        con.close()


def test_run_sql_authorizer_rules():
    assert _authorize(sqlite3.SQLITE_SELECT, None, None, None, None) == sqlite3.SQLITE_OK
    assert _authorize(sqlite3.SQLITE_READ, "t", "value", "main", None) == sqlite3.SQLITE_OK
    assert _authorize(sqlite3.SQLITE_FUNCTION, None, "max", None, None) == sqlite3.SQLITE_OK
    for name in ("load_extension", "LOAD_EXTENSION"):
        assert _authorize(sqlite3.SQLITE_FUNCTION, None, name, None, None) == sqlite3.SQLITE_DENY
    for action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
                   sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION,
                   sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_DROP_TABLE):
        assert _authorize(action, None, None, None, None) == sqlite3.SQLITE_DENY


def test_run_sql_reports_sql_errors_to_the_agent(small_db):
    call = sql_box(small_db).call("run_sql", {"query": "SELECT nope FROM t"})
    assert not call.ok
    assert call.error_kind == "tool_error"
    assert "nope" in call.error


def test_run_sql_stops_a_runaway_query(small_db):
    # Finite, so a missing step limit fails this test instead of hanging it.
    query = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 3000000) SELECT max(x) FROM c"
    call = sql_box(small_db, max_steps=200_000).call("run_sql", {"query": query})
    assert not call.ok
    assert call.error_kind == "tool_error"
    assert "step limit" in call.error


def test_run_sql_does_not_change_the_database_file(small_db):
    before = small_db.read_bytes()
    box = sql_box(small_db)
    for query in ["SELECT * FROM t", "DELETE FROM t", "SELECT 1; DROP TABLE t"]:
        box.call("run_sql", {"query": query})
    assert small_db.read_bytes() == before


def test_run_sql_answers_every_imported_sql_check(energy_db):
    """Each of the 43 SQL checks, sent through the tool, returns its expected value."""
    tasks = load_task_file(TASK_FILE).tasks
    box = ToolBox(registry(SqlTool(energy_db)), allowed=["run_sql"], clock=FakeClock())
    checks = [check for task in tasks for check in task.checker.get("sql_checks", ())]
    assert len(checks) == 43
    for check in checks:
        call = box.call("run_sql", {"query": check["sql"]})
        assert call.ok, (check["sql"], call.error)
        assert len(call.result["rows"]) == 1 and len(call.result["columns"]) == 1
        assert abs(call.result["rows"][0][0] - check["expect"]) <= 1e-6
    assert len(box.calls) == 43
