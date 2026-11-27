"""Shared test setup.

Every test runs with outgoing network calls blocked. A test that reaches for
the network fails loudly instead of passing by luck on a machine that happens
to be online.
"""

import pytest

from agent_eval_harness.netguard import block_network


@pytest.fixture(autouse=True)
def no_network():
    """Block outgoing network calls for the length of each test."""
    with block_network():
        yield
