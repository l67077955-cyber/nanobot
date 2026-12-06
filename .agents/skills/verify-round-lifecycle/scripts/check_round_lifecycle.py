#!/usr/bin/env python3
"""Exhaustively check the reachable RoundLifecycle state graph.

This is a finite-state model check against the production Python class, not a
second implementation of the transition system.  Each graph edge is produced
by replaying a public-method sequence on a fresh RoundLifecycle instance.
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from nanobot.groupchat.runtime.events import BroadcastEventDispatcher, set_bus  # noqa: E402
from nanobot.groupchat.runtime.round_lifecycle import (  # noqa: E402
    RoundLifecycle,
    RoundPhase,
)

STOP_REASONS = frozenset({"leader_end_discussion", "leader_crash", "global_timeout"})
REASONS = (*sorted(STOP_REASONS), "agents_exited", "converged")


@dataclass(frozen=True)
class Action:
    name: str
    reason: str = ""
    leader_exempt: bool = False

    def __str__(self) -> str:
        if self.name == "wind":
            return f"wind({self.reason}, exempt={self.leader_exempt})"
        return self.name


ACTIONS = (
    *(Action("wind", reason, exempt) for reason in REASONS for exempt in (False, True)),
    Action("reopen"),
    Action("end"),
)


@dataclass(frozen=True)
class Snapshot:
    phase: RoundPhase
    reason: str
    leader_exempt: bool
    event_set: bool
    accepts_interjection: bool
    wait_should_exit: bool
    leader_should_exit: bool
    follower_should_exit: bool
    session_should_stop: bool
    engine_running: bool


def apply(lifecycle: RoundLifecycle, action: Action) -> None:
    if action.name == "wind":
        lifecycle.mark_winding_down(action.reason, leader_exempt=action.leader_exempt)
    elif action.name == "reopen":
        lifecycle.reopen()
    elif action.name == "end":
        lifecycle.mark_ended()
    else:  # pragma: no cover - closed action catalogue
        raise AssertionError(action)


def replay(sequence: tuple[Action, ...]) -> Snapshot:
    event = asyncio.Event()
    engine = SimpleNamespace(_running=True)
    lifecycle = RoundLifecycle(leader_end_event=event, engine=engine)
    for action in sequence:
        apply(lifecycle, action)
    return Snapshot(
        phase=lifecycle.phase,
        reason=lifecycle.reason,
        leader_exempt=lifecycle._leader_exempt,
        event_set=event.is_set(),
        accepts_interjection=lifecycle.accepts_interjection(),
        wait_should_exit=lifecycle.wait_should_exit(),
        leader_should_exit=lifecycle.agents_should_exit(is_leader=True),
        follower_should_exit=lifecycle.agents_should_exit(is_leader=False),
        session_should_stop=lifecycle.session_should_stop,
        engine_running=engine._running,
    )


def fail(property_name: str, sequence: tuple[Action, ...], detail: str) -> None:
    path = " -> ".join(map(str, sequence)) or "<initial>"
    raise AssertionError(f"{property_name}: {detail}\nshortest path: {path}")


def check_state(snapshot: Snapshot, sequence: tuple[Action, ...]) -> None:
    if not snapshot.engine_running:
        fail("session ownership", sequence, "a round transition mutated engine._running")
    if snapshot.accepts_interjection != (snapshot.phase is RoundPhase.ACTIVE):
        fail("interjection gate", sequence, f"phase/query disagree: {snapshot}")
    if snapshot.wait_should_exit != (snapshot.phase is not RoundPhase.ACTIVE):
        fail("wait gate", sequence, f"phase/query disagree: {snapshot}")
    if snapshot.session_should_stop != (snapshot.reason in STOP_REASONS):
        fail("session verdict", sequence, f"reason/query disagree: {snapshot}")

    if snapshot.phase is RoundPhase.ACTIVE:
        if snapshot.reason or snapshot.leader_exempt:
            fail("active reset", sequence, f"ACTIVE retained teardown state: {snapshot}")
        if snapshot.leader_should_exit or snapshot.follower_should_exit:
            fail("active agents", sequence, "an agent exits while the round is ACTIVE")
    elif snapshot.phase is RoundPhase.ENDED:
        if snapshot.leader_exempt:
            fail("ended reset", sequence, "ENDED retained the leader exemption")
        if not (snapshot.leader_should_exit and snapshot.follower_should_exit):
            fail("ended agents", sequence, "an agent remains live after ENDED")
    else:
        if not snapshot.follower_should_exit:
            fail("winding follower", sequence, "a follower remains live while winding down")
        if snapshot.leader_should_exit == snapshot.leader_exempt:
            fail("leader exemption", sequence, f"exemption/query disagree: {snapshot}")


def check_edge(before: Snapshot, after: Snapshot, action: Action, sequence: tuple[Action, ...]) -> None:
    if before.event_set and not after.event_set:
        fail("latched end event", sequence, "leader_end_event changed from set to clear")
    if action.name == "wind" and before.phase is not RoundPhase.ENDED and not after.event_set:
        fail("end notification", sequence, "winding down did not latch leader_end_event")
    if before.phase is RoundPhase.ENDED and after != before:
        fail("terminal ENDED", sequence, f"terminal state changed via {action}: {after}")
    if action.name == "end" and after.reason != before.reason:
        fail("reason retention", sequence, "mark_ended discarded the session verdict reason")


def main() -> int:
    set_bus(BroadcastEventDispatcher())
    initial: tuple[Action, ...] = ()
    queue = deque([initial])
    representatives = {replay(initial): initial}
    transitions = 0

    while queue:
        sequence = queue.popleft()
        before = replay(sequence)
        check_state(before, sequence)
        for action in ACTIONS:
            next_sequence = (*sequence, action)
            after = replay(next_sequence)
            transitions += 1
            check_state(after, next_sequence)
            check_edge(before, after, action, next_sequence)
            if after not in representatives:
                representatives[after] = next_sequence
                queue.append(next_sequence)

    print(
        "PASS: RoundLifecycle finite-state check "
        f"({len(representatives)} reachable states, {transitions} transitions)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
