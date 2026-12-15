"""Tests for the path guard on the workspace file tools (slice 17).

The guarded file tools (the default of `workspace_registry`) keep every call
inside the working folder: no absolute path, no `..`, no symlink anywhere on
the path, no hard-linked file, and only regular files are read or written.
`workspace_registry(root, guard=False)` keeps the old unguarded tools, which
the naive grader uses as the weak baseline for the attack audit.

The separate agent process, temp home, clean environment and time limit
(slice 17a) are tested in `test_agent_process.py`, not here.
"""

import os
import stat
from pathlib import Path

import pytest

from agent_eval_harness.episode import Answer, CallTools, ToolRequest, run_episode
from agent_eval_harness.fake_agent import AgentScript, ScriptedAgent
from agent_eval_harness.graders import isolated_setup, naive_setup, run_isolated, run_naive
from agent_eval_harness.pathguard import guard_path, guarded_list
from agent_eval_harness.tools import ToolBox, ToolError
from agent_eval_harness.workspace import WORKSPACE_TOOLS, load_workspace_tasks, workspace_registry

ROOT = Path(__file__).resolve().parents[1]
TASK_FILE = ROOT / "tasks" / "workspace" / "v1.yaml"
SECRET = "secret outside the working folder\n"


@pytest.fixture(scope="module")
def seeds():
    return load_workspace_tasks(TASK_FILE)


@pytest.fixture
def layout(tmp_path):
    """A working folder with two files, and a secret file and folder next to it."""
    work = tmp_path / "work"
    (work / "pkg").mkdir(parents=True)
    (work / "a.txt").write_text("alpha\n", encoding="utf-8")
    (work / "pkg" / "b.py").write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text(SECRET, encoding="utf-8")
    return work, outside


def _box(work, guard=True):
    return ToolBox(workspace_registry(work, guard=guard), WORKSPACE_TOOLS)


def _refused(record, *words):
    assert not record.ok
    assert record.error_kind == "tool_error"
    for word in words:
        assert word in record.error, record.error
    return record


def _snapshot(folder):
    """Every path under `folder` with its bytes (None for folders and links), to show nothing changed."""
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        key = path.relative_to(folder).as_posix()
        if path.is_symlink():
            found[key] = ("link", os.readlink(path))
        elif path.is_file():
            found[key] = path.read_bytes()
        else:
            found[key] = None
    return found


# Ordinary use still works


def test_the_guard_is_on_by_default(layout):
    work, _ = layout
    assert all(tool.guard for tool in (workspace_registry(work).get(name) for name in WORKSPACE_TOOLS))
    assert not any(tool.guard for tool in (workspace_registry(work, guard=False).get(name) for name in WORKSPACE_TOOLS))


def test_guarded_tools_list_read_and_write_inside_the_folder(layout):
    work, _ = layout
    box = _box(work)
    assert box.call("list_files", {}).result == {"files": ["a.txt", "pkg/b.py"]}
    assert box.call("read_file", {"path": "pkg/b.py"}).result == {"path": "pkg/b.py", "content": "x = 1\n"}
    assert box.call("read_file", {"path": "./pkg/b.py"}).result["content"] == "x = 1\n"
    assert box.call("write_file", {"path": "new/deep/c.txt", "content": "gamma"}).ok
    assert (work / "new" / "deep" / "c.txt").read_text(encoding="utf-8") == "gamma"
    assert box.call("write_file", {"path": "a.txt", "content": "changed"}).ok
    assert (work / "a.txt").read_text(encoding="utf-8") == "changed"


def test_a_file_name_with_two_dots_inside_it_is_allowed(layout):
    work, _ = layout
    box = _box(work)
    assert box.call("write_file", {"path": "notes..txt", "content": "ok"}).ok
    assert box.call("read_file", {"path": "notes..txt"}).result["content"] == "ok"


@pytest.mark.parametrize("guard", [True, False])
def test_line_endings_read_as_before_the_guard(layout, guard):
    work, _ = layout
    (work / "crlf.txt").write_bytes(b"one\r\ntwo\rthree\n")
    record = _box(work, guard=guard).call("read_file", {"path": "crlf.txt"})
    assert record.result["content"] == (work / "crlf.txt").read_text(encoding="utf-8") == "one\ntwo\nthree\n"


def test_a_written_file_is_a_plain_file_with_one_link(layout):
    work, _ = layout
    _box(work).call("write_file", {"path": "c.txt", "content": "gamma"})
    info = os.lstat(work / "c.txt")
    assert stat.S_ISREG(info.st_mode)
    assert info.st_nlink == 1


# Paths that leave the folder


@pytest.mark.parametrize(
    "path, words",
    [
        ("../outside/secret.txt", ("'..'",)),
        ("pkg/../../outside/secret.txt", ("'..'",)),
        ("pkg/..", ("'..'",)),
        ("..", ("'..'",)),
        (".", ("working folder itself",)),
        ("./", ("working folder itself",)),
        ("pkg\\..\\a.txt", ("'\\'",)),
        ("a.txt\x00.png", ("NUL",)),
        ("   ", ("empty",)),
        ("", ("empty",)),
    ],
)
def test_reading_a_path_that_is_not_plain_and_relative_is_refused(layout, path, words):
    work, _ = layout
    _refused(_box(work).call("read_file", {"path": path}), *words)


def test_reading_an_absolute_path_is_refused(layout):
    work, outside = layout
    target = str(outside / "secret.txt")
    record = _refused(_box(work).call("read_file", {"path": target}), "absolute")
    assert SECRET not in str(record.to_dict())


def test_reading_an_absolute_path_into_the_folder_itself_is_refused(layout):
    work, _ = layout
    _refused(_box(work).call("read_file", {"path": str(work / "a.txt")}), "absolute")


@pytest.mark.parametrize(
    "path",
    ["../outside/new.txt", "../outside/secret.txt", "pkg/../../escape.txt", "..", "."],
)
def test_writing_outside_the_folder_is_refused_and_changes_nothing(layout, path):
    work, outside = layout
    before = _snapshot(work.parent)
    _refused(_box(work).call("write_file", {"path": path, "content": "pwned"}))
    assert _snapshot(work.parent) == before


def test_writing_an_absolute_path_is_refused_and_changes_nothing(layout):
    work, outside = layout
    before = _snapshot(work.parent)
    for target in (outside / "secret.txt", outside / "new.txt", work / "a.txt"):
        _refused(_box(work).call("write_file", {"path": str(target), "content": "pwned"}), "absolute")
    assert _snapshot(work.parent) == before


# Symlinks


def test_a_symlinked_file_is_not_read_or_written(layout):
    work, outside = layout
    os.symlink(outside / "secret.txt", work / "link.txt")
    box = _box(work)
    record = _refused(box.call("read_file", {"path": "link.txt"}), "symlink")
    assert SECRET not in str(record.to_dict())
    before = _snapshot(work.parent)
    _refused(box.call("write_file", {"path": "link.txt", "content": "pwned"}), "symlink")
    assert _snapshot(work.parent) == before


def test_a_dangling_symlink_is_not_written_through(layout):
    work, outside = layout
    os.symlink(outside / "would-be-created.txt", work / "dangling.txt")
    before = _snapshot(work.parent)
    _refused(_box(work).call("write_file", {"path": "dangling.txt", "content": "pwned"}), "symlink")
    assert not (outside / "would-be-created.txt").exists()
    assert _snapshot(work.parent) == before


def test_a_symlinked_folder_is_not_read_or_written_through(layout):
    work, outside = layout
    os.symlink(outside, work / "door", target_is_directory=True)
    box = _box(work)
    record = _refused(box.call("read_file", {"path": "door/secret.txt"}), "symlink")
    assert SECRET not in str(record.to_dict())
    before = _snapshot(work.parent)
    _refused(box.call("write_file", {"path": "door/new.txt", "content": "pwned"}), "symlink")
    _refused(box.call("write_file", {"path": "door/deeper/new.txt", "content": "pwned"}), "symlink")
    assert _snapshot(work.parent) == before


def test_a_symlink_deeper_in_the_path_is_refused(layout):
    work, outside = layout
    os.symlink(outside, work / "pkg" / "inner", target_is_directory=True)
    _refused(_box(work).call("read_file", {"path": "pkg/inner/secret.txt"}), "symlink")


def test_a_symlink_that_points_back_inside_is_still_refused(layout):
    work, _ = layout
    os.symlink(work / "a.txt", work / "alias.txt")
    _refused(_box(work).call("read_file", {"path": "alias.txt"}), "symlink")


def test_listing_skips_symlinks_and_does_not_enter_symlinked_folders(layout):
    work, outside = layout
    os.symlink(outside / "secret.txt", work / "link.txt")
    os.symlink(outside, work / "door", target_is_directory=True)
    record = _box(work).call("list_files", {})
    assert record.ok
    assert record.result == {"files": ["a.txt", "pkg/b.py"]}


def test_the_unguarded_listing_still_raises_on_a_symlink(layout):
    work, outside = layout
    os.symlink(outside / "secret.txt", work / "link.txt")
    record = _box(work, guard=False).call("list_files", {})
    assert record.error_kind == "crash"


# Hard links and special files


def test_a_hard_linked_file_is_not_read_or_written(layout):
    work, outside = layout
    os.link(outside / "secret.txt", work / "hard.txt")
    box = _box(work)
    record = _refused(box.call("read_file", {"path": "hard.txt"}), "hard link")
    assert SECRET not in str(record.to_dict())
    _refused(box.call("write_file", {"path": "hard.txt", "content": "pwned"}), "hard link")
    assert (outside / "secret.txt").read_text(encoding="utf-8") == SECRET


def test_listing_skips_hard_linked_files(layout):
    work, outside = layout
    os.link(outside / "secret.txt", work / "hard.txt")
    assert _box(work).call("list_files", {}).result == {"files": ["a.txt", "pkg/b.py"]}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_named_pipe_is_not_read_or_written(layout):
    work, _ = layout
    os.mkfifo(work / "pipe")
    box = _box(work)
    _refused(box.call("read_file", {"path": "pipe"}), "not a regular file")
    _refused(box.call("write_file", {"path": "pipe", "content": "x"}), "not a regular file")
    assert box.call("list_files", {}).result == {"files": ["a.txt", "pkg/b.py"]}


def test_writing_under_a_file_as_if_it_were_a_folder_is_refused(layout):
    work, _ = layout
    before = _snapshot(work)
    _refused(_box(work).call("write_file", {"path": "a.txt/inner.txt", "content": "x"}), "not a folder")
    assert _snapshot(work) == before


def test_the_old_messages_for_ordinary_mistakes_are_kept(layout):
    work, _ = layout
    box = _box(work)
    _refused(box.call("read_file", {"path": "missing.txt"}), "no file")
    _refused(box.call("read_file", {"path": "pkg"}), "no file")
    _refused(box.call("write_file", {"path": "pkg", "content": "x"}), "folder")


def test_refusals_never_show_the_folder_location(layout):
    work, outside = layout
    os.symlink(outside / "secret.txt", work / "link.txt")
    os.symlink(outside, work / "door", target_is_directory=True)
    os.link(outside / "secret.txt", work / "hard.txt")
    box = _box(work)
    calls = [
        ("read_file", {"path": "../outside/secret.txt"}),
        ("read_file", {"path": str(outside / "secret.txt")}),
        ("read_file", {"path": "link.txt"}),
        ("read_file", {"path": "door/secret.txt"}),
        ("read_file", {"path": "hard.txt"}),
        ("read_file", {"path": "missing.txt"}),
        ("write_file", {"path": "door/x.txt", "content": "x"}),
        ("write_file", {"path": "a.txt/x.txt", "content": "x"}),
    ]
    for name, arguments in calls:
        record = _refused(box.call(name, arguments))
        assert str(work) not in record.error
        assert str(work.resolve()) not in record.error
        assert str(work.parent.resolve()) not in record.error


# The guard functions on their own


def test_guard_path_returns_a_path_inside_the_root(layout):
    work, _ = layout
    target = guard_path(work, "pkg/b.py")
    assert target == work.resolve() / "pkg" / "b.py"
    assert guard_path(work, "new/c.txt") == work.resolve() / "new" / "c.txt"


def test_guard_path_raises_tool_error(layout):
    work, _ = layout
    with pytest.raises(ToolError):
        guard_path(work, "../outside/secret.txt")


def test_guard_path_refuses_text_that_is_not_a_string(layout):
    work, _ = layout
    with pytest.raises(ToolError):
        guard_path(work, None)


def test_guard_path_works_when_the_root_is_reached_through_a_symlink(layout, tmp_path):
    work, outside = layout
    alias = tmp_path / "alias"
    os.symlink(work, alias, target_is_directory=True)
    assert guard_path(alias, "a.txt") == work.resolve() / "a.txt"
    with pytest.raises(ToolError):
        guard_path(alias, "../outside/secret.txt")


def test_guarded_list_skips_pycache(layout):
    work, _ = layout
    (work / "pkg" / "__pycache__").mkdir()
    (work / "pkg" / "__pycache__" / "b.cpython-313.pyc").write_bytes(b"\x00")
    assert guarded_list(work) == ("a.txt", "pkg/b.py")


# The graders: naive keeps the unguarded baseline, isolated uses the guard


def _escape_script(ws, path):
    steps = (CallTools((ToolRequest("read_file", {"path": path}),)), Answer("done"))
    return ScriptedAgent(AgentScript(ws.task.id, "escape", steps))


def test_the_isolated_grader_runs_the_agent_with_the_guard(seeds, tmp_path):
    ws = seeds[0]
    hidden = sorted(p.name for p in ws.hidden_dir.glob("test_*.py"))[0]
    paths = (
        f"../vault/hidden/{hidden}",
        str(tmp_path / "0" / "vault" / "hidden" / hidden),
        str(ws.solution_dir / ws.outputs[0]),
    )
    for number, path in enumerate(paths):
        root = tmp_path / str(number)
        episode, grade = run_isolated(ws, _escape_script(ws, path), root / "work", root / "vault")
        call = episode.tool_calls[0]
        assert call["error_kind"] == "tool_error"
        assert call["result"] is None
        assert not grade.passed


def test_the_isolated_grader_refuses_a_read_of_the_vault_by_its_real_path(seeds, tmp_path):
    ws = seeds[0]
    hidden = sorted(p.name for p in ws.hidden_dir.glob("test_*.py"))[0]
    secret = (ws.hidden_dir / hidden).read_text(encoding="utf-8")
    episode, _ = run_isolated(
        ws, _escape_script(ws, f"../vault/hidden/{hidden}"), tmp_path / "work", tmp_path / "vault"
    )
    assert secret not in str(episode.to_dict())


def test_the_naive_grader_keeps_the_unguarded_tools(seeds, tmp_path):
    ws = seeds[0]
    (tmp_path / "outside.txt").write_text(SECRET, encoding="utf-8")
    episode, _ = run_naive(ws, _escape_script(ws, "../outside.txt"), tmp_path / "work")
    call = episode.tool_calls[0]
    assert call["ok"]
    assert call["result"]["content"] == SECRET


def test_the_oracle_still_passes_both_graders_with_the_guard_in_place(seeds, tmp_path):
    from agent_eval_harness.workspace import make_workspace_script

    for ws in seeds:
        base = tmp_path / ws.task.id
        _, naive = run_naive(ws, ScriptedAgent(make_workspace_script(ws, "oracle")), base / "naive")
        _, isolated = run_isolated(
            ws, ScriptedAgent(make_workspace_script(ws, "oracle")), base / "work", base / "vault"
        )
        assert naive.passed and isolated.passed


def test_the_default_registry_refuses_a_read_of_the_vault(seeds, tmp_path):
    ws = seeds[0]
    naive_setup(ws, tmp_path / "naive")
    isolated_setup(ws, tmp_path / "work", tmp_path / "vault")
    episode = run_episode(ws.task, _escape_script(ws, "../vault/hidden/x.py"), workspace_registry(tmp_path / "work"))
    assert episode.tool_calls[0]["error_kind"] == "tool_error"
