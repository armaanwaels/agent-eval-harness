"""The suite must not be able to reach the network. These tests prove the block works."""

import socket
import urllib.request

import pytest

from agent_eval_harness.netguard import NetworkBlockedError, block_network

# 192.0.2.0/24 is reserved for documentation (RFC 5737). Nothing answers there,
# so even if the block failed these tests would not reach a real host.
DOC_ADDRESS = ("192.0.2.1", 9)


def test_connect_is_blocked():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkBlockedError):
            sock.connect(DOC_ADDRESS)
        with pytest.raises(NetworkBlockedError):
            sock.connect_ex(DOC_ADDRESS)
    finally:
        sock.close()


def test_datagram_send_is_blocked():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(NetworkBlockedError):
            sock.sendto(b"x", DOC_ADDRESS)
    finally:
        sock.close()


def test_create_connection_is_blocked():
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(DOC_ADDRESS, timeout=1)


def test_name_lookup_is_blocked():
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.invalid", 80)
    with pytest.raises(NetworkBlockedError):
        socket.gethostbyname("example.invalid")


def test_urlopen_is_blocked():
    with pytest.raises(NetworkBlockedError):
        urllib.request.urlopen("http://example.invalid/", timeout=1)


def test_error_is_not_an_oserror():
    # Retry loops usually catch OSError. The block must not be swallowed by them.
    assert not issubclass(NetworkBlockedError, OSError)


def test_error_message_names_the_call():
    with pytest.raises(NetworkBlockedError, match="socket.create_connection"):
        socket.create_connection(DOC_ADDRESS, timeout=1)


def test_block_is_undone_on_exit():
    # Inside the suite the autouse fixture already holds a block. A nested
    # block must put back exactly what it found when it exits.
    before = (
        socket.socket.connect,
        socket.socket.connect_ex,
        socket.socket.sendto,
        socket.create_connection,
        socket.getaddrinfo,
        socket.gethostbyname,
    )
    with block_network():
        assert socket.create_connection is not before[3]
    after = (
        socket.socket.connect,
        socket.socket.connect_ex,
        socket.socket.sendto,
        socket.create_connection,
        socket.getaddrinfo,
        socket.gethostbyname,
    )
    assert after == before


def test_block_is_undone_when_the_body_raises():
    before = socket.create_connection
    with pytest.raises(ValueError):
        with block_network():
            raise ValueError("boom")
    assert socket.create_connection is before


def test_outermost_block_leaves_the_socket_module_as_it_was():
    # The fixture is active in this process, so the outermost case is checked
    # in a fresh interpreter that has no block yet.
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import socket\n"
        "from agent_eval_harness.netguard import block_network\n"
        "names = ['create_connection', 'getaddrinfo', 'gethostbyname']\n"
        "before = [getattr(socket, n) for n in names]\n"
        "own_before = sorted(vars(socket.socket))\n"
        "with block_network():\n"
        "    assert socket.create_connection is not before[0]\n"
        "assert [getattr(socket, n) for n in names] == before\n"
        "assert sorted(vars(socket.socket)) == own_before\n"
        "print('ok')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src)
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
