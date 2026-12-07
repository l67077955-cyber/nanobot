---
name: verify-round-lifecycle
description: Exhaustively verify nanobot group-chat round transitions whenever RoundLifecycle, run_loop session verdicts, teardown, synthesis retry, or leader-end signaling changes.
---

# Verify the round lifecycle

Use this skill when a change touches `nanobot/groupchat/runtime/round_lifecycle.py`
or changes how `broadcast.py`, `run_loop.py`, or `user_ingress.py` interprets a
round phase or session-stop verdict.

## The promise and the harm

The property is: a round has one phase owner; `ENDED` is terminal; the end event
never unlatches; query methods agree with the phase; and round transitions never
write the session-owned `engine._running` flag. A violation can resurrect torn-down
work, lose a user message, stop a live session, or leave an agent running after its
mailbox has been dismantled.

## Run the check

This is a CLI verification tool, not prompt-injected behavior:

```bash
python3 .agents/skills/verify-round-lifecycle/scripts/check_round_lifecycle.py
```

The checker explores the complete reachable finite graph of the real Python
`RoundLifecycle` class. Its action alphabet is every combination of the five
production teardown reasons and both leader-exemption values, plus `reopen()` and
`mark_ended()`. Exploration continues to a state fixpoint rather than stopping at
an arbitrary sequence depth. A failure reports the shortest public-method sequence
that reaches the counterexample.

## Interpret a failure

Open the named property and shortest path in the checker output, then compare each
action with the corresponding public method in `round_lifecycle.py`. Do not weaken
an invariant merely to make the check pass. If product semantics intentionally
changed, update the plain-language promise above, the checker, and the behavioral
tests together. A pass proves only this finite state machine and these queries; it
does not prove asyncio task cleanup, mailbox delivery, event-handler behavior, or
the whole broadcast implementation.

## Coverage and synchronization

Covered code at sync commit `f5a0f155d3f220777b16ba33edf206c6c86b0b62`:

- `nanobot/groupchat/runtime/round_lifecycle.py`: all transitions and queries
- `tests/test_round_lifecycle.py`: behavioral examples mirrored by graph properties
- `nanobot/groupchat/runtime/run_loop.py`: assumption that the retained reason is
  readable after `mark_ended()` through `session_should_stop`
- `nanobot/groupchat/runtime/broadcast.py` and
  `nanobot/groupchat/runtime/tools/chatroom_tools.py`: assumption that callers
  pass only the five teardown reasons above, and `leader_exempt=True` only with
  `leader_end_discussion`

When covered code changes after the sync commit, inspect the diff, rerun the
checker and `python3 -m pytest tests/test_round_lifecycle.py -q`, and move the sync
commit forward only after confirming the model still describes the implementation.
Use `/maintain-formal-verification-skill` for that reconciliation.
