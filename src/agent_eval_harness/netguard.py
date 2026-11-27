"""Block outgoing network calls made from this Python process.

The test suite wraps every test in `block_network()`, so a test that tries to
reach the network fails with `NetworkBlockedError` instead of passing only on
machines that happen to be online.

What is blocked: `socket.socket.connect`, `connect_ex` and `sendto`, plus
`socket.create_connection`, `socket.getaddrinfo` and `socket.gethostbyname`.
That covers `urllib`, `http.client` and the HTTP libraries built on them.
Local sockets are blocked too. Nothing in the tests needs one.

What is not blocked: child processes, and code that calls the C level
`_socket` module directly. This is a guard against accidents in tests. It is
not a sandbox for untrusted code.
"""

import contextlib
import socket

_MISSING = object()

_TARGETS = (
    (socket.socket, "connect", "socket.connect"),
    (socket.socket, "connect_ex", "socket.connect_ex"),
    (socket.socket, "sendto", "socket.sendto"),
    (socket, "create_connection", "socket.create_connection"),
    (socket, "getaddrinfo", "socket.getaddrinfo"),
    (socket, "gethostbyname", "socket.gethostbyname"),
)


class NetworkBlockedError(RuntimeError):
    """Raised when code tries to use the network while it is blocked.

    This is a RuntimeError and not an OSError on purpose: retry loops that
    catch OSError must not swallow it.
    """


def _blocked(label):
    def blocked(*args, **kwargs):
        raise NetworkBlockedError(
            f"network call blocked: {label}. Tests and offline runs must not use the network."
        )

    blocked.__name__ = "blocked_" + label.replace(".", "_")
    return blocked


@contextlib.contextmanager
def block_network():
    """Block outgoing network calls until the `with` block ends.

    Blocks can be nested. Each one puts back exactly what it found.
    """
    saved = []
    try:
        for owner, name, label in _TARGETS:
            saved.append((owner, name, vars(owner).get(name, _MISSING)))
            setattr(owner, name, _blocked(label))
        yield
    finally:
        for owner, name, original in reversed(saved):
            if original is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, original)
