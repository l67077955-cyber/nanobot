"""RoundResult contract: broadcast_round reports the session verdict explicitly.

Phase 1 step 3 of docs/plan-2026-09-07-arch-refactor.md retires the
``flip_running`` side channel (round-level code writing ``engine._running``)
and instead returns ``lifecycle.session_should_stop`` to the caller. These
tests pin the new contract at the real ``broadcast_round`` boundary:

- the return value is a ``RoundResult`` carrying ``messages`` plus
  ``session_should_stop`` (not a bare list);
- a round that ends via global timeout reports ``session_should_stop=True``
  **without** flipping the session-level ``engine._running`` flag — the
  caller (run_loop) decides what to do with the verdict.

The timeout scenario runs the REAL ``broadcast_round`` with a minimal
duck-typed engine (same "real function + tiny fake" altitude as
tests/test_user_ingress.py): the round's single agent is absent from
``engine.registry`` so its task completes instantly (broadcast.py early
return), the auxiliary listeners/sentinels never fire, and the tiny
``global_timeout`` drives the round into the global-timeout branch.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from nanobot.groupchat.runtime.broadcast import BroadcastOrchestrator, RoundResult, broadcast_round
from nanobot.groupchat.runtime.engine import GroupChatEngine
from nanobot.groupchat.runtime.mailbox import MailboxHub
from nanobot.tools.registry import ToolRegistry


class _FakeHistory:
    def all_messages(self):
        return []


class _FakeEngine:
    """Duck-typed engine surface actually touched by broadcast_round."""

    def __init__(self):
        # "Ghost" is NOT in the registry → its agent task completes instantly.
        self.registry = {"Someone-Else": {"model": "m"}}
        self._active_agents = ["Ghost"]
        self._round = 0
        self._running = True
        self._input_queue: asyncio.Queue[str] = asyncio.Queue()
        self._pending_join_queue: asyncio.Queue[str] = asyncio.Queue()
        self._broadcast_tasks: dict[str, asyncio.Task] = {}
        self.history = _FakeHistory()
        self.sent: list[str] = []
        self.round_summaries: list[dict] = []

    async def _send(self, text: str) -> None:
        self.sent.append(text)

    def _add_message(self, sender: str, content: str) -> None:
        pass

    def _save_event(self, event, extra=None, **kwargs) -> None:
        pass

    def _save_round_summary(self, **kwargs) -> None:
        self.round_summaries.append(kwargs)

    def _get_agent_registry(self, name: str):
        return ToolRegistry()


@pytest.mark.asyncio
async def test_empty_round_returns_round_result():
    """No agents → still a RoundResult, session verdict False."""
    result = await broadcast_round([], _FakeEngine(), MailboxHub())
    assert isinstance(result, RoundResult)
    assert result.messages == []
    assert result.session_should_stop is False


@pytest.mark.asyncio
async def test_global_timeout_reports_session_stop_without_flag_side_effect():
    """A global-timeout round must report its verdict, not write the flag.

    Previously the timeout branch called
    ``mark_winding_down("global_timeout", flip_running=True)`` which set
    ``engine._running = False`` behind the caller's back. Now the verdict
    travels through the return value only.
    """
    engine = _FakeEngine()
    mailbox = MailboxHub()

    result = await broadcast_round(["Ghost"], engine, mailbox, global_timeout=0.05)

    assert isinstance(result, RoundResult)
    # Ghost's task completes instantly (not in registry) and is collected;
    # the round then dies of global timeout → session verdict True.
    assert result.session_should_stop is True
    assert result.messages == [("Ghost", None)]
    # Round-level code must NOT write the session-level flag: run_loop owns it.
    assert engine._running is True


class _LiveEngine(_FakeEngine):
    _resolve_agent_name = GroupChatEngine._resolve_agent_name
    add_agent = GroupChatEngine.add_agent
    remove_agent = GroupChatEngine.remove_agent

    def __init__(self):
        super().__init__()
        self.registry = {name: {"model": "fixture"} for name in ("Alpha", "Beta", "Gamma", "Delta")}
        self.registry["Gamma"]["rank"] = "bishop"
        self._active_agents = ["Alpha", "Beta"]
        self._leader = None
        self._state = SimpleNamespace(save_active=lambda names: None)
        self._round = 1
        self.prompts = {}
        self.starts = []
        self.commits = []
        self.ready = asyncio.Event()
        self.receipt = asyncio.Event()

    def _build_agent_prompt(self, name, **kwargs):
        self.prompts[name] = kwargs
        return [{"role": "user", "content": "topic"}]

    def _add_message(self, sender, content, **kwargs):
        self.commits.append((sender, content))

    def _save_event(self, event, extra=None, **kwargs):
        if event == "round_start":
            self.starts.append(extra["round"])

    async def _send(self, text):
        if text.startswith("◎"):
            self.ready.set()
            await asyncio.Event().wait()
        if text.startswith("── User ──"):
            self.receipt.set()
            await asyncio.Event().wait()


@asynccontextmanager
async def _live_round(timeout=2):
    engine = _LiveEngine()
    mailbox = MailboxHub()
    engine._mailbox = mailbox
    pending = asyncio.create_task(broadcast_round(list(engine._active_agents), engine, mailbox, timeout))
    try:
        await asyncio.wait_for(engine.ready.wait(), 1)
        yield engine, mailbox, pending
    finally:
        remaining = [pending, *engine._broadcast_tasks.values()]
        for task in remaining:
            task.cancel()
        await asyncio.gather(*remaining, return_exceptions=True)


@pytest.mark.asyncio
async def test_receipt_cancelled_by_teardown_does_not_replay_committed_input():
    async with _live_round(timeout=0.2) as (engine, mailbox, pending):
        engine._input_queue.put_nowait("once")
        await asyncio.wait_for(engine.receipt.wait(), 1)
        result = await pending
        assert result.session_should_stop
        assert [msg.content for msg in mailbox.history if msg.sender == "用户"] == ["once"]
        assert engine.commits == [("用户", "once")]
        assert engine._input_queue.empty()


@pytest.mark.asyncio
async def test_round_records_use_the_session_round_id():
    async with _live_round(timeout=0.05) as (engine, _mailbox, pending):
        await pending
        assert engine.starts == [engine._round]
        assert [entry["round_num"] for entry in engine.round_summaries] == [engine._round]


@pytest.mark.asyncio
async def test_two_live_joins_can_send_receive_and_release_charges():
    async with _live_round() as (engine, mailbox, _pending):
        listener = engine._broadcast_tasks["__join_listener"]
        for name in ("Gamma", "Delta"):
            engine.add_agent(name)
            async with asyncio.timeout(1):
                while name not in engine.prompts:
                    if listener.done():
                        listener.result()
                    await asyncio.sleep(0)
            assert not engine._broadcast_tasks[name].done()
            assert (await mailbox.wait(name, timeout=0.1)).sender == "系统"
        assert engine.prompts["Delta"]["teammates"] == ["Alpha", "Beta", "Gamma"]
        pool = mailbox._pool
        assert pool.agent_capacity("Gamma") == 4
        assert pool.agent_capacity("Delta") == 2
        assert await pool.allocate("Gamma", ["Delta"])
        assert mailbox.send("Gamma", ["Delta"], "hello") == 1
        assert (await mailbox.wait("Delta", timeout=0.1)).content == "hello"
        assert pool.agent_available("Gamma") == 3
        assert pool.release_unread("Delta") == 1
        assert pool.agent_available("Gamma") == 4
        mailbox.mark_busy("Alpha")
        mailbox.send("Gamma", ["Alpha"], "interrupt")
        assert mailbox.get_interrupt_event("Alpha").is_set()


@pytest.mark.asyncio
async def test_removed_member_can_rejoin_before_round_ends():
    async with _live_round() as (engine, mailbox, pending):
        original = engine._broadcast_tasks["Beta"]
        engine.remove_agent("Beta")
        engine.add_agent("Beta")
        async with asyncio.timeout(1):
            while "Beta" not in engine._broadcast_tasks:
                if pending.done():
                    pending.result()
                await asyncio.sleep(0)
        assert original.done()
        assert not engine._broadcast_tasks["Beta"].done()
        assert (await mailbox.wait("Beta", timeout=0.1)).sender == "系统"
        assert mailbox.agent_names.count("Beta") == 1


@pytest.mark.asyncio
async def test_broken_registration_does_not_publish_partial_member_or_kill_listener():
    async with _live_round() as (engine, mailbox, _pending):
        def registry(name):
            if name == "Gamma":
                raise RuntimeError("unavailable tools")
            return ToolRegistry()

        engine._get_agent_registry = registry
        engine.add_agent("Gamma")
        engine.add_agent("Delta")
        listener = engine._broadcast_tasks["__join_listener"]
        async with asyncio.timeout(1):
            while "Delta" not in engine.prompts:
                if listener.done():
                    listener.result()
                await asyncio.sleep(0)
        assert "Gamma" not in mailbox.agent_names
        assert "Gamma" not in engine._active_agents
        assert mailbox._pool.agent_capacity("Gamma") == 0
        assert "Gamma" not in engine.prompts["Delta"]["teammates"]
        assert "Gamma" not in engine._broadcast_tasks


@pytest.mark.asyncio
async def test_join_uses_initial_registry_and_credit_rules_without_refilling():
    engine = _LiveEngine()
    engine._leader = "Alpha"
    orchestrator = BroadcastOrchestrator(engine._active_agents, engine, MailboxHub())
    orchestrator.gc_settings.update(context_pool_capacity=6, context_points_per_agent=7)
    await orchestrator.setup_tools_and_pools(None)
    orchestrator.register_agent("Gamma")
    registry = orchestrator.agent_tool_registries["Gamma"]
    assert set(registry.tool_names) == set(orchestrator.agent_tool_registries["Beta"].tool_names)
    assert orchestrator.pool.agent_capacity("Gamma") == 6
    assert await orchestrator.pool.allocate("Gamma", ["Beta"])
    assert orchestrator.search_pool.spend("Gamma")
    orchestrator.register_agent("Gamma")
    assert orchestrator.search_pool.agent_credits("Gamma") == 6
    assert orchestrator.search_pool.agent_tool_calls("Gamma") == 1
    assert orchestrator.pool.agent_available("Gamma") == 5
    assert orchestrator.non_leader_agents == ["Beta", "Gamma"]
    assert orchestrator.exec_agents == ["Alpha", "Beta", "Gamma"]


@pytest.mark.asyncio
async def test_no_leader_requires_a_fresh_continuous_quiet_window(monkeypatch):
    monkeypatch.setattr("nanobot.groupchat.runtime.broadcast.NO_LEADER_QUIET_SECONDS", 0.04)
    async with _live_round() as (engine, mailbox, _pending):
        sentinel = engine._broadcast_tasks["__convergence_sentinel"]
        await asyncio.gather(*(mailbox.wait(name, timeout=0.01) for name in engine._active_agents))
        mailbox.mark_busy("Alpha")
        await asyncio.sleep(0.08)
        assert not sentinel.done()
        mailbox.mark_idle("Alpha")
        for _ in range(2):
            await mailbox._pool.allocate_user(engine._active_agents)
        waiters = [asyncio.create_task(mailbox.wait(name, timeout=1)) for name in engine._active_agents]
        try:
            await asyncio.sleep(0.025)
            mailbox.mark_busy("Alpha")
            mailbox.mark_idle("Alpha")
            await asyncio.sleep(0.025)
            assert not sentinel.done()
            await asyncio.wait_for(asyncio.shield(sentinel), 0.5)
            assert engine._leader_end_reason == "全员无新消息，讨论收敛"
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)
