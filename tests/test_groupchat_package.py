"""Import-contract tests for the public ``nanobot.groupchat`` package."""

from __future__ import annotations

import subprocess
import sys


def test_package_import_does_not_eagerly_load_engine() -> None:
    """Leaf imports must not pay the full engine dependency cost."""
    code = """
import sys
import nanobot.groupchat
assert 'nanobot.groupchat.runtime.engine' not in sys.modules
from nanobot.groupchat import GroupChatEngine
assert 'nanobot.groupchat.runtime.engine' in sys.modules
assert GroupChatEngine.__name__ == 'GroupChatEngine'
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
