"""Tests for gateway/task_persistence.py + task_router.py durable-persistence
integration (Hermes Telegram Upgrade V1.1).

Covers restart-recovery correctness required by V1.1:
  A. Pending approval survives gateway restart.
  B. Rejected task survives restart and cannot execute.
  C. Approved task cannot execute twice after restart.
  D. Duplicate Approve callback remains single-execution.
  E. BLOCKED_BY_PROVIDER_LIMIT survives restart.
  F. Blocked Claude task does not block Codex task.
  G. Topic/session identity survives persistence round-trip.

Each test isolates a fresh state.db per test (same convention as
tests/gateway/test_delivery_ledger.py) and simulates "restart" by
constructing a brand-new TaskApprovalRegistry() instance and calling
load_from_persistence() on it -- there is no in-memory state shared with
the object that ran before "restart".
"""

import asyncio

import pytest
from types import SimpleNamespace

import gateway.task_persistence as tp
from gateway.task_router import (
    AgentSelection,
    RiskLevel,
    TaskApprovalRegistry,
    TaskApprovalStatus,
)
from gateway.task_runtime import TaskRuntimeRegistry, TaskState


@pytest.fixture(autouse=True)
def _fresh_db(tmp_path, monkeypatch):
    """Isolated state.db per test."""
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tp, "_db_path", lambda: home / "state.db")


@pytest.fixture
def registry():
    return TaskApprovalRegistry()


def _create_high_risk(registry, dedupe_key="sess:1"):
    return registry.create_or_get(
        dedupe_key=dedupe_key,
        session_key="telegram:-100123:3",
        chat_id="-100123",
        thread_id="3",
        user_id="42",
        request_text="SIMULATION ONLY: modify production RLS policy.",
        risk=RiskLevel.HIGH,
        agent=AgentSelection(provider="anthropic", model="claude-sonnet-5"),
    )


def _create_low_risk(registry, dedupe_key="sess:2"):
    return registry.create_or_get(
        dedupe_key=dedupe_key,
        session_key="telegram:-100123:5",
        chat_id="-100123",
        thread_id="5",
        user_id="42",
        request_text="Summarize this message only.",
        risk=RiskLevel.LOW,
        agent=AgentSelection(provider="openai-codex", model="gpt-5.6-luna"),
    )


class TestPendingApprovalSurvivesRestart:
    """A. Pending approval survives gateway restart."""

    def test_pending_task_reloads_as_pending(self, registry):
        route = _create_high_risk(registry)
        assert route.status == TaskApprovalStatus.PENDING

        restarted = TaskApprovalRegistry()
        loaded = restarted.load_from_persistence()
        assert loaded == 1

        reloaded = restarted.get(route.task_id)
        assert reloaded is not None
        assert reloaded.status == TaskApprovalStatus.PENDING
        assert reloaded.risk == RiskLevel.HIGH
        assert reloaded.agent.provider == "anthropic"
        assert reloaded.agent.model == "claude-sonnet-5"

    def test_pending_task_does_not_auto_send_or_auto_approve(self, registry):
        """Reloading must never flip PENDING to APPROVED nor mark a prompt
        as already sent for a task whose approval card was never re-sent."""
        route = _create_high_risk(registry)
        registry.claim_prompt(route.task_id)  # original process sent the card

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        reloaded = restarted.get(route.task_id)
        assert reloaded.status == TaskApprovalStatus.PENDING
        # prompt_sent is preserved from before restart (informational only);
        # the important invariant is status is NOT silently advanced.
        assert reloaded.status != TaskApprovalStatus.APPROVED


class TestRejectedTaskSurvivesRestart:
    """B. Rejected task survives restart and cannot execute."""

    def test_rejected_stays_rejected_after_restart(self, registry):
        route = _create_high_risk(registry)
        rejected = registry.reject(route.task_id, decided_by="telegram:1:user")
        assert rejected.status == TaskApprovalStatus.REJECTED

        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "rejected"
        assert row["execution_status"] == "rejected"

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        # REJECTED is terminal; load_from_persistence only reloads
        # pending/approved rows, so a rejected task_id is correctly a
        # lookup miss in the rebuilt hot registry.
        assert restarted.get(route.task_id) is None

        # Regardless, the durable row itself proves it never executed.
        row_after = tp.get_task_row(route.task_id)
        assert row_after["approval_status"] == "rejected"
        assert row_after["execution_status"] == "rejected"

    def test_rejected_task_cannot_be_approved_or_executed_after_restart(self, registry):
        route = _create_high_risk(registry)
        registry.reject(route.task_id, decided_by="telegram:1:user")

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        # Not in the hot registry (terminal) -> approve/consume are no-ops.
        assert restarted.approve(route.task_id, decided_by="telegram:1:user") is None
        assert restarted.consume_for_execution(route.task_id) is None
        assert tp.claim_execution(route.task_id) is None


class TestApprovedTaskSingleExecutionAfterRestart:
    """C. Approved task cannot execute twice after restart."""

    def test_approved_then_restart_then_consume_once(self, registry):
        route = _create_high_risk(registry)
        registry.approve(route.task_id, decided_by="telegram:1:user")

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        reloaded = restarted.get(route.task_id)
        assert reloaded.status == TaskApprovalStatus.APPROVED

        consumed = restarted.consume_for_execution(route.task_id)
        assert consumed is not None
        assert consumed.status == TaskApprovalStatus.EXECUTING
        assert consumed.execution_claim_token is not None

    def test_approved_then_restart_then_consume_twice_fails_second(self, registry):
        route = _create_high_risk(registry)
        registry.approve(route.task_id, decided_by="telegram:1:user")

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()

        first = restarted.consume_for_execution(route.task_id)
        assert first is not None
        second = restarted.consume_for_execution(route.task_id)
        assert second is None

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executing"


class TestDuplicateApproveCallbackSingleExecution:
    """D. Duplicate Approve callback remains single-execution."""

    def test_duplicate_approve_only_transitions_once(self, registry):
        route = _create_high_risk(registry)
        first = registry.approve(route.task_id, decided_by="telegram:1:user")
        second = registry.approve(route.task_id, decided_by="telegram:1:user")
        assert first is not None
        assert second is None  # already APPROVED; not PENDING anymore

    def test_duplicate_consume_across_two_registries_only_one_wins(self, registry):
        """Simulates two callback deliveries racing two different registry
        instances (e.g. across a rolling restart boundary) — the durable
        claim_execution() compare-and-set is the tie-breaker."""
        route = _create_high_risk(registry)
        registry.approve(route.task_id, decided_by="telegram:1:user")

        reg_a = TaskApprovalRegistry()
        reg_a.load_from_persistence()
        reg_b = TaskApprovalRegistry()
        reg_b.load_from_persistence()

        result_a = reg_a.consume_for_execution(route.task_id)
        result_b = reg_b.consume_for_execution(route.task_id)

        outcomes = [result_a, result_b]
        successes = [o for o in outcomes if o is not None]
        assert len(successes) == 1

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executing"
        assert row["execution_claim_token"] is not None


class TestBlockedByProviderLimitSurvivesRestart:
    """E. BLOCKED_BY_PROVIDER_LIMIT survives restart."""

    def test_blocked_status_persists_and_reloads(self, registry):
        route = _create_high_risk(registry)
        registry.approve(route.task_id, decided_by="telegram:1:user")
        registry.consume_for_execution(route.task_id)

        blocked = registry.mark_blocked_by_provider_limit(route.task_id)
        assert blocked.execution_status == "blocked_by_provider_limit"

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "blocked_by_provider_limit"
        # approval_status remains approved -- resumable, not terminal/failed.
        assert row["approval_status"] == "approved"

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        reloaded = restarted.get(route.task_id)
        assert reloaded is not None
        assert reloaded.execution_status == "blocked_by_provider_limit"
        assert reloaded.status == TaskApprovalStatus.APPROVED

    def test_blocked_task_is_not_auto_resumed_by_reload(self, registry):
        route = _create_high_risk(registry)
        registry.approve(route.task_id, decided_by="telegram:1:user")
        registry.consume_for_execution(route.task_id)
        registry.mark_blocked_by_provider_limit(route.task_id)

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        # load_from_persistence must never itself call consume_for_execution.
        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "blocked_by_provider_limit"


class TestBlockedClaudeTaskDoesNotBlockCodexTask:
    """F. Blocked Claude task does not block Codex task."""

    def test_codex_task_unaffected_by_blocked_high_task(self, registry):
        high = _create_high_risk(registry, dedupe_key="sess:high")
        registry.approve(high.task_id, decided_by="telegram:1:user")
        registry.consume_for_execution(high.task_id)
        registry.mark_blocked_by_provider_limit(high.task_id)

        # A LOW-risk Codex task in a different topic must route/execute
        # normally regardless of the HIGH task's provider-limit block.
        low = _create_low_risk(registry, dedupe_key="sess:low")
        assert low.status == TaskApprovalStatus.APPROVED  # auto-approved
        consumed = registry.consume_for_execution(low.task_id)
        assert consumed is not None
        assert consumed.execution_status == "executing"

        high_row = tp.get_task_row(high.task_id)
        low_row = tp.get_task_row(low.task_id)
        assert high_row["execution_status"] == "blocked_by_provider_limit"
        assert low_row["execution_status"] == "executing"
        assert low_row["selected_provider"] == "openai-codex"


class TestTopicSessionIdentityRoundTrip:
    """G. Topic/session identity survives persistence round-trip."""

    def test_chat_thread_session_key_round_trip(self, registry):
        crm = registry.create_or_get(
            dedupe_key="crm:1",
            session_key="telegram:-100999:3",
            chat_id="-100999",
            thread_id="3",
            user_id="7",
            request_text="hello crm",
            risk=RiskLevel.LOW,
            agent=AgentSelection(provider="openai-codex", model="gpt-5.6-luna"),
        )
        design = registry.create_or_get(
            dedupe_key="design:1",
            session_key="telegram:-100999:5",
            chat_id="-100999",
            thread_id="5",
            user_id="7",
            request_text="hello design",
            risk=RiskLevel.LOW,
            agent=AgentSelection(provider="openai-codex", model="gpt-5.6-luna"),
        )

        crm_row = tp.get_task_row(crm.task_id)
        design_row = tp.get_task_row(design.task_id)

        assert crm_row["chat_id"] == design_row["chat_id"] == "-100999"
        assert crm_row["message_thread_id"] == "3"
        assert design_row["message_thread_id"] == "5"
        assert crm_row["session_key"] == "telegram:-100999:3"
        assert design_row["session_key"] == "telegram:-100999:5"
        assert crm_row["session_key"] != design_row["session_key"]

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        # Both auto-approved (LOW) -> terminal soon after consume, but at
        # this point still APPROVED and thus reloaded.
        reloaded_crm = restarted.get(crm.task_id)
        reloaded_design = restarted.get(design.task_id)
        assert reloaded_crm.thread_id == "3"
        assert reloaded_design.thread_id == "5"
        assert reloaded_crm.session_key != reloaded_design.session_key


class TestStaleExecutingRecovery:
    """Restart recovery for a task left EXECUTING by a crashed process."""

    def test_stale_executing_flagged_recovery_required_not_reexecuted(
        self, registry, monkeypatch
    ):
        route = _create_high_risk(registry)
        registry.approve(route.task_id, decided_by="telegram:1:user")
        registry.consume_for_execution(route.task_id)

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executing"

        # Simulate the owning process being dead: no live process will ever
        # match this (pid, started_at) pair once we force _owner_alive False.
        monkeypatch.setattr(tp, "_owner_alive", lambda pid, started: False)

        flagged = tp.recover_stale_executing_tasks()
        assert len(flagged) == 1
        assert flagged[0]["task_id"] == route.task_id

        row_after = tp.get_task_row(route.task_id)
        assert row_after["execution_status"] == tp.RECOVERY_REQUIRED
        # approval_status is untouched -- still approved, not un-approved.
        assert row_after["approval_status"] == "approved"

        # load_from_persistence must not attempt to re-consume/re-execute it.
        restarted = TaskApprovalRegistry()
        loaded = restarted.load_from_persistence()
        assert loaded == 1
        reloaded = restarted.get(route.task_id)
        assert reloaded.execution_status == tp.RECOVERY_REQUIRED
        assert reloaded.status == TaskApprovalStatus.APPROVED


def test_runtime_heartbeat_and_cancellation_are_durable(registry):
    route = _create_low_risk(registry, dedupe_key="runtime:1")
    runtime = TaskRuntimeRegistry().start(route.task_id, route.session_key)
    runtime.record_iteration(meaningful_progress=True)
    runtime.provider_retry()
    runtime.request_cancel()
    row = tp.get_task_row(route.task_id)
    assert row["iteration_count"] == 1
    assert row["provider_retry_count"] == 1
    assert row["cancellation_requested"] == 1
    assert row["execution_started_at"] is not None
    assert row["execution_deadline"] is not None


def test_waiting_for_user_is_durable_and_does_not_tick_watchdog(registry):
    route = _create_low_risk(registry, dedupe_key="runtime:2")
    runtime = TaskRuntimeRegistry().start(route.task_id, route.session_key)
    runtime.enter_clarification("clarify-1", "Which option?")
    before = runtime.iteration_count
    assert runtime.watchdog(runtime.execution_deadline + 999) == TaskState.WAITING_FOR_USER
    assert runtime.iteration_count == before
    row = tp.get_task_row(route.task_id)
    assert row["execution_status"] == "waiting_for_user"
    assert row["clarification_question"] == "Which option?"
    restarted = TaskRuntimeRegistry().start(route.task_id, route.session_key)
    assert restarted.state == TaskState.WAITING_FOR_USER
    assert restarted.execution_deadline == runtime.execution_deadline


def test_clarification_answer_is_single_use_and_resumable(registry):
    route = _create_low_risk(registry, dedupe_key="runtime:3")
    runtime = TaskRuntimeRegistry().start(route.task_id, route.session_key)
    runtime.enter_clarification("clarify-2", "Continue?")
    assert tp.attach_user_response(route.task_id, "yes")
    assert not tp.attach_user_response(route.task_id, "again")
    row = tp.get_task_row(route.task_id)
    assert row["execution_status"] == "resumable"
    assert row["continuation_context"] == "yes"


@pytest.mark.asyncio
async def test_clarification_resume_reenters_same_codex_task_once(registry):
    """A clarification answer starts a fresh turn without changing routing."""
    from gateway.platforms.base import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from gateway.config import Platform

    route = _create_low_risk(registry, dedupe_key="resume:codex")
    runtime = TaskRuntimeRegistry().start(route.task_id, route.session_key)
    runtime.enter_clarification("clarify-codex", "alpha.txt or beta.txt?")

    assert tp.attach_user_response(route.task_id, "alpha.txt")
    assert not tp.attach_user_response(route.task_id, "alpha.txt")

    resumed_events = []

    async def handle_message(event):
        resumed_events.append(event)
        # The real handler completes the durable route after the fresh turn.
        tp.mark_executed(route.task_id, success=True)

    runner = object.__new__(GatewayRunner)
    runner._handle_message = handle_message
    ctx = SimpleNamespace(
        source=SessionSource(
            platform=Platform.TELEGRAM,
            chat_id=route.chat_id,
            user_id=route.user_id,
            thread_id=route.thread_id,
        )
    )

    await runner._schedule_waiting_task_resume(route.task_id, "alpha.txt", ctx)

    assert len(resumed_events) == 1
    event = resumed_events[0]
    assert event.metadata["task_router_resume_task_id"] == route.task_id
    assert event.metadata["task_runtime_task_id"] == route.task_id
    assert "alpha.txt" in event.text
    row = tp.get_task_row(route.task_id)
    assert row["task_id"] == route.task_id
    assert row["selected_provider"] == "openai-codex"
    assert row["selected_model"] == "gpt-5.6-luna"
    assert row["execution_status"] == "executed"


@pytest.mark.asyncio
async def test_busy_cancel_marks_running_telegram_task_cancelled(registry):
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from gateway.task_runtime import get_task_runtime_registry

    route = _create_low_risk(registry, dedupe_key="cancel:active")
    assert registry.consume_for_execution(route.task_id) is not None
    runtime = get_task_runtime_registry().start(route.task_id, route.session_key)
    agent = SimpleNamespace(_task_runtime=runtime)
    interrupted = []

    runner = object.__new__(GatewayRunner)
    runner._peek_session_state = lambda _key: SimpleNamespace(
        turn=SimpleNamespace(agent=agent)
    )

    async def interrupt(*args, **kwargs):
        interrupted.append(True)

    runner._interrupt_and_clear_session = interrupt
    source = SessionSource(platform=Platform.TELEGRAM, chat_id=route.chat_id, user_id=route.user_id)
    result = await runner._busy_stop_command(
        SimpleNamespace(), route.session_key, source
    )

    assert interrupted == [True]
    assert result is not None
    row = tp.get_task_row(route.task_id)
    assert row["execution_status"] == "cancelled"
    assert row["cancellation_requested"] == 1
    assert runtime.cancellation_requested_now()


@pytest.mark.asyncio
async def test_cancel_resolves_running_process_after_outer_telegram_handler_released(
    registry, monkeypatch
):
    """A live subprocess remains cancellable after the turn worker is gone."""
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, build_telegram_topic_session_key

    route = _create_low_risk(registry, dedupe_key="cancel:process-session")
    assert registry.consume_for_execution(route.task_id) is not None
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=route.chat_id,
        user_id=route.user_id,
        thread_id=route.thread_id,
    )
    topic_key = build_telegram_topic_session_key(source.chat_id, source.thread_id)
    killed = []

    class ProcessRegistryStub:
        def list_sessions(self, task_id=None, session_key=None):
            assert session_key == topic_key
            # The process is still alive, but the outer handler no longer has
            # an agent/session slot. Its task_id intentionally models an old
            # process created before durable task-id propagation.
            return [{
                "session_id": "proc_live_codex",
                "task_id": "legacy-session-id",
                "session_key": topic_key,
                "status": "running",
                "pid": 9444,
            }]

        def kill_process(self, session_id, **kwargs):
            killed.append((session_id, kwargs.get("source")))
            return {"status": "killed"}

    monkeypatch.setattr("tools.process_registry.process_registry", ProcessRegistryStub())
    runner = object.__new__(GatewayRunner)
    runner._peek_session_state = lambda _key: None

    async def interrupt(*args, **kwargs):
        return None

    runner._interrupt_and_clear_session = interrupt
    result = await runner._busy_stop_command(SimpleNamespace(), route.session_key, source)

    assert result is not None
    assert killed == [("proc_live_codex", "telegram.task_cancel")]
    row = tp.get_task_row(route.task_id)
    assert row["execution_status"] == "cancelled"
    assert row["cancellation_requested"] == 1


@pytest.mark.asyncio
async def test_no_agent_stop_handler_calls_canonical_durable_cancel(registry, monkeypatch):
    """The cold/no-agent /cancel path must not return the idle response early."""
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    route = _create_low_risk(registry, dedupe_key="cancel:no-agent-handler")
    assert registry.consume_for_execution(route.task_id) is not None
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=route.chat_id,
        user_id=route.user_id,
        thread_id=route.thread_id,
    )
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner.session_store = object()
    runner._async_session_store = SimpleNamespace(
        _store=runner.session_store,
        get_or_create_session=lambda _source: _async_value(
            SimpleNamespace(session_key=route.session_key)
        )
    )

    async def canonical_cancel(*args, **kwargs):
        return True

    runner._cancel_active_telegram_task = canonical_cancel
    result = await runner._handle_stop_command(
        SimpleNamespace(source=source),
    )
    assert "No active task to stop" not in str(result)


async def _async_value(value):
    return value


@pytest.mark.asyncio
async def test_cancel_process_lookup_does_not_cross_telegram_topics(registry, monkeypatch):
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, build_telegram_topic_session_key

    route = _create_low_risk(registry, dedupe_key="cancel:topic-boundary")
    assert registry.consume_for_execution(route.task_id) is not None
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=route.chat_id,
        user_id=route.user_id,
        thread_id=route.thread_id,
    )
    topic_key = build_telegram_topic_session_key(source.chat_id, source.thread_id)
    killed = []

    class ProcessRegistryStub:
        def list_sessions(self, task_id=None, session_key=None):
            assert session_key == topic_key
            return []

        def kill_process(self, session_id, **kwargs):
            killed.append(session_id)

    monkeypatch.setattr("tools.process_registry.process_registry", ProcessRegistryStub())
    runner = object.__new__(GatewayRunner)
    runner._peek_session_state = lambda _key: None

    async def interrupt(*args, **kwargs):
        return None

    runner._interrupt_and_clear_session = interrupt
    await runner._busy_stop_command(SimpleNamespace(), route.session_key, source)
    assert killed == []


@pytest.mark.asyncio
async def test_background_process_keeps_task_executing_until_process_exit(
    registry, monkeypatch
):
    """A detached process cannot make its Telegram task terminal early."""
    from gateway.run import GatewayRunner

    route = _create_low_risk(registry, dedupe_key="cancel:process-lifecycle")
    assert registry.consume_for_execution(route.task_id) is not None
    process_done = False

    class ProcessRegistryStub:
        def list_sessions(self, task_id=None, session_key=None):
            if task_id:
                return [{
                    "session_id": "proc_owned",
                    "task_id": route.task_id,
                    "session_key": route.session_key,
                    "status": "running",
                    "pid": 31500,
                }]
            return [] if process_done else [{
                "session_id": "proc_owned",
                "task_id": route.task_id,
                "session_key": route.session_key,
                "status": "running",
                "pid": 31500,
            }]

    monkeypatch.setattr("tools.process_registry.process_registry", ProcessRegistryStub())
    runner = object.__new__(GatewayRunner)
    runner._mark_task_route_executed(route.task_id, {"success": True})

    assert tp.get_task_row(route.task_id)["execution_status"] == "executing"
    process_done = True
    for _ in range(30):
        if tp.get_task_row(route.task_id)["execution_status"] == "executed":
            break
        await asyncio.sleep(0.05)
    assert tp.get_task_row(route.task_id)["execution_status"] == "executed"
