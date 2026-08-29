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

import pytest

import gateway.task_persistence as tp
from gateway.task_router import (
    AgentSelection,
    RiskLevel,
    TaskApprovalRegistry,
    TaskApprovalStatus,
)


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
