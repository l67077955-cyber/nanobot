"""Multi-agent group chat module for nanobot."""

from __future__ import annotations

__all__ = ["GroupChatEngine"]


def __getattr__(name: str) -> object:
    """Load the public engine only when callers actually request it.

    Importing any ``nanobot.groupchat.*`` leaf first executes this package.
    Eagerly importing the engine here made lightweight modules such as
    ``round_lifecycle`` load the provider, prompt, and channel stack too.
    """
    if name == "GroupChatEngine":
        from nanobot.groupchat.runtime.engine import GroupChatEngine

        globals()[name] = GroupChatEngine
        return GroupChatEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
