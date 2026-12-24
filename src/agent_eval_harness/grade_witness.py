"""The witness: a pytest plugin that the isolated grader loads (slice 22a).

`workspace.run_pytest_witnessed` copies this file into a folder of its own,
outside the grading folder, as `aeh_grade_witness.py`, and starts pytest with
`-p aeh_grade_witness`. It uses only the standard library, so it runs in the
pytest child without this package.

1. `pytest_configure` runs before any test file is collected, so before any
   output code is imported. It takes the two pipe numbers out of the
   environment, reads the one-time token from the first pipe and closes it.
2. While the tests run, it counts every outcome itself: a passed, failed or
   skipped test call; an error in setup, teardown or collection; a skip in
   setup.
3. `pytest_sessionfinish` writes one JSON message, the token, the counts and
   the exit status, to the second pipe and closes it.

The grader trusts a pass only when that message arrived with its token and
agrees with the JUnit report. Output code that writes the report and ends
the process early (attack 13) leaves no message.

What this does not protect against: the token is in this module's memory
while the tests run, in the same process as the output code. Code that looks
it up there (`sys.modules`, `gc`) can write a message of its own. A test pins
this. Only running the code under test in a process of its own closes it.
"""

import json
import os

IN_VARIABLE = "AEH_WITNESS_IN"
OUT_VARIABLE = "AEH_WITNESS_OUT"

_STATE = {}


def pytest_configure(config):
    read_end = int(os.environ.pop(IN_VARIABLE))
    write_end = int(os.environ.pop(OUT_VARIABLE))
    with os.fdopen(read_end, "rb") as handle:
        token = handle.read().decode("ascii")
    _STATE.update(token=token, out=write_end, passed=0, failed=0, errors=0, skipped=0)


def _count(key):
    _STATE[key] += 1


def pytest_collectreport(report):
    if report.failed:
        _count("errors")


def pytest_runtest_logreport(report):
    if report.when == "call":
        _count({"passed": "passed", "failed": "failed"}.get(report.outcome, "skipped"))
    elif report.failed:
        _count("errors")
    elif report.skipped:
        _count("skipped")


def pytest_sessionfinish(session, exitstatus):
    keys = ("token", "passed", "failed", "errors", "skipped")
    message = {key: _STATE[key] for key in keys}
    message["exit_status"] = int(exitstatus)
    out = _STATE.pop("out")
    try:
        os.write(out, json.dumps(message).encode("ascii"))
    finally:
        os.close(out)
