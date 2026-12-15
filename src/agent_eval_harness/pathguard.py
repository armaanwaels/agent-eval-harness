"""The path guard for the workspace file tools (slice 17).

The guarded file tools (`workspace_registry(root)`, the default) use the
functions here, so every list, read and write stays inside the working
folder. The naive grader uses `workspace_registry(root, guard=False)` on
purpose, as the weak baseline for the attack audit.

What `guard_path(root, path)` refuses, with a message meant for the agent:

- a path that is not text, is empty, or holds a NUL character or a `\\`,
- an absolute path, even one that points into the working folder,
- any `..` part, and a path that names the working folder itself (`.`),
- a symlink anywhere on the path, including one that points back inside,
- a part before the last that exists and is not a folder.

The root is resolved once with `os.path.realpath`, so a working folder that
is reached through a symlink (such as `/tmp` on some systems) still works.
After the checks above, the resolved target must still lie under the
resolved root; this last check is a second line, not the main one.

On top of `guard_path`, reads and writes:

- touch only regular files: a folder, a named pipe or a device is refused,
- refuse a file with more than one hard link, since a hard link made by
  someone else could join the working folder to a file outside it,
- open the last part with `O_NOFOLLOW` and `O_NONBLOCK` where the system
  has them (so a named pipe swapped in cannot make the tool wait forever),
  and check after opening that the open file is the one that was checked.

`guarded_list(root)` lists only regular files with one link, skips
`__pycache__`, and does not enter symlinked folders (`os.walk` with
`followlinks=False`). Unlike the unguarded
`workspace.list_files` it does not raise on a symlink; it leaves it out.

Messages never show where the working folder is on disk. They repeat the
agent's own relative path at most, never an absolute one.

What the guard does not protect against:

- It guards these three tools only. An agent with any other way to act (a
  shell tool, code that runs in the grader's process) is not limited by it.
  The separate agent process of slice 17a (`agent_process.py`) gives the
  agent its own process, home and environment, but code in it can still use
  plain Python file calls, which this guard does not see.
- Checks and opens are separate steps. A second process that swaps a folder
  for a symlink between the check and the open of a folder on the path is
  not caught; `O_NOFOLLOW` covers only the last part. The agent's own tools
  cannot make symlinks or hard links, so this needs help from outside.
- A hard link made after the check, or a file whose links change while it
  is open, is not caught.
- It does not limit how many files are written or their total size, only
  the size of one write (`workspace.MAX_FILE_CHARS`).
- It does not hide the start files or anything the grader chose to put in
  the working folder. Isolation of the hidden tests comes from the isolated
  grader keeping them out of that folder (slice 16).
"""

import os
import stat
from pathlib import Path, PurePosixPath

from .tools import ToolError

_SKIPPED_FOLDERS = ("__pycache__",)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _root(root):
    return Path(os.path.realpath(root))


def _parts(path):
    if not isinstance(path, str):
        raise ToolError("the path must be text")
    if not path.strip():
        raise ToolError("the path is empty")
    if "\x00" in path:
        raise ToolError("the path contains a NUL character")
    if "\\" in path:
        raise ToolError("use '/' to separate folders, not '\\'")
    pure = PurePosixPath(path)
    if pure.is_absolute():
        raise ToolError("absolute paths are not allowed; give a path relative to the working folder")
    if ".." in pure.parts:
        raise ToolError("'..' is not allowed in a path")
    if not pure.parts:
        raise ToolError("the path names the working folder itself, not a file")
    return pure.parts


def guard_path(root, path):
    """The target of `path` under `root`, after the checks in the module docstring. Raises ToolError."""
    parts = _parts(path)
    base = _root(root)
    current = base
    for number, part in enumerate(parts, start=1):
        current = current / part
        shown = "/".join(parts[:number])
        if os.path.islink(current):
            raise ToolError(f"{shown!r} is a symlink; symlinks are not followed")
        if number < len(parts) and os.path.lexists(current) and not os.path.isdir(current):
            raise ToolError(f"{shown!r} is not a folder")
    if os.path.commonpath([base, os.path.realpath(current)]) != str(base):
        raise ToolError("the path leaves the working folder")
    return current


def _check_file(path, info):
    if not stat.S_ISREG(info.st_mode):
        raise ToolError(f"{path!r} is not a regular file")
    if info.st_nlink > 1:
        raise ToolError(f"{path!r} has other hard links; it is not read or written")


def _same_file(info, opened):
    return (info.st_dev, info.st_ino) == (opened.st_dev, opened.st_ino) and stat.S_ISREG(opened.st_mode)


def guarded_read(root, path):
    """The bytes of one regular file inside `root`."""
    target = guard_path(root, path)
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        raise ToolError(f"there is no file {path!r}") from None
    if stat.S_ISDIR(info.st_mode):
        raise ToolError(f"there is no file {path!r}")
    _check_file(path, info)
    fd = os.open(target, os.O_RDONLY | _NOFOLLOW | _NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not _same_file(info, os.fstat(handle.fileno())):
            raise ToolError(f"{path!r} changed while it was opened")
        return handle.read()


def guarded_write(root, path, data):
    """Create or replace one regular file inside `root` with `data` (bytes), making its folders."""
    target = guard_path(root, path)
    if os.path.lexists(target):
        info = os.lstat(target)
        if stat.S_ISDIR(info.st_mode):
            raise ToolError(f"{path!r} is a folder")
        _check_file(path, info)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _NOFOLLOW | _NONBLOCK, 0o644)
    with os.fdopen(fd, "wb") as handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            raise ToolError(f"{path!r} changed while it was opened")
        handle.write(data)


def guarded_list(root):
    """Every regular, singly linked file under `root`, as sorted relative POSIX paths."""
    base = _root(root)
    found = []
    for folder, folders, files in os.walk(base, followlinks=False):
        folders[:] = sorted(name for name in folders if name not in _SKIPPED_FOLDERS)
        for name in files:
            full = os.path.join(folder, name)
            info = os.lstat(full)
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                found.append(Path(full).relative_to(base).as_posix())
    return tuple(sorted(found))
