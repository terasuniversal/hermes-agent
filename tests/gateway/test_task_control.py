"""Tests for Hermes Telegram V1.2 — task visibility and safe task controls.

Covers Phase 7 A-K:
  A. /tasks only returns current topic tasks.
  B. CRM tasks never appear in Design topic.
  C. Private-chat tasks remain isolated.
  D. Cancel PENDING task -> terminal cancelled state.
  E. Cancel already completed -> no-op (False/None).
  F. Retry BLOCKED_BY_PROVIDER_LIMIT -> one new execution claim only.
  G. Duplicate Retry -> no duplicate execution.
  H. RECOVERY_REQUIRED requires explicit resume (not auto-resumed).
  I. HIGH task retains Claude provider after resume.
  J. No fallback to Codex for HIGH/CRITICAL (forbidden-provider guard).
  K. Existing V1 + V1.1 suites remain PASS (verified by running them
     alongside this file; not re-asserted here to avoid duplication).
"""

import pytest

import gateway.task_persistence as tp
from gateway.task_router import (
    AgentSelection,
    RiskLevel,
    TaskApprovalRegistry,
    TaskApprovalStatus,
    _assert_not_forbidden,
)


@pytest.fixture(autouse=True)
def _fresh_db(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tp, "_db_path", lambda: home / "state.db")


@pytest.fixture
def registry():
    return TaskApprovalRegistry()


def _create(
    registry, *, dedupe_key, session_key, chat_id, thread_id, user_id="1",
    text="hello", risk=RiskLevel.LOW,
):
    from gateway.task_router import select_agent_for_risk

    return registry.create_or_get(
        dedupe_key=dedupe_key,
        session_key=session_key,
        chat_id=chat_id,
        thread_id=thread_id,
        user_id=user_id,
        request_text=text,
        risk=risk,
        agent=select_agent_for_risk(risk),
    )


def _create_high(registry, *, dedupe_key, session_key, chat_id, thread_id, text="deploy this"):
    return _create(
        registry, dedupe_key=dedupe_key, session_key=session_key,
        chat_id=chat_id, thread_id=thread_id, text=text, risk=RiskLevel.HIGH,
    )


# ---------------------------------------------------------------------------
# A/B/C: /tasks topic and chat isolation
# ---------------------------------------------------------------------------

class TestTasksListIsolation:
    def test_a_tasks_only_returns_current_topic(self, registry):
        crm = _create(
            registry, dedupe_key="crm:1", session_key="telegram:-100999:3",
            chat_id="-100999", thread_id="3", text="crm task",
        )
        design = _create(
            registry, dedupe_key="design:1", session_key="telegram:-100999:5",
            chat_id="-100999", thread_id="5", text="design task",
        )

        crm_tasks = registry.list_for_session("telegram:-100999:3")
        design_tasks = registry.list_for_session("telegram:-100999:5")

        assert [r.task_id for r in crm_tasks] == [crm.task_id]
        assert [r.task_id for r in design_tasks] == [design.task_id]

    def test_b_crm_tasks_never_appear_in_design_topic(self, registry):
        for i in range(3):
            _create(
                registry, dedupe_key=f"crm:{i}", session_key="telegram:-100999:3",
                chat_id="-100999", thread_id="3", text=f"crm task {i}",
            )
        design_tasks = registry.list_for_session("telegram:-100999:5")
        assert design_tasks == []

        crm_tasks = registry.list_for_session("telegram:-100999:3")
        assert len(crm_tasks) == 3
        assert all(r.thread_id == "3" for r in crm_tasks)

    def test_c_private_chat_tasks_remain_isolated(self, registry):
        dm_a = _create(
            registry, dedupe_key="dm:a:1", session_key="telegram:dm:111:general",
            chat_id="111", thread_id="", text="dm a task",
        )
        dm_b = _create(
            registry, dedupe_key="dm:b:1", session_key="telegram:dm:222:general",
            chat_id="222", thread_id="", text="dm b task",
        )
        group = _create(
            registry, dedupe_key="grp:1", session_key="telegram:-100999:3",
            chat_id="-100999", thread_id="3", text="group task",
        )

        dm_a_tasks = registry.list_for_session("telegram:dm:111:general")
        dm_b_tasks = registry.list_for_session("telegram:dm:222:general")

        assert [r.task_id for r in dm_a_tasks] == [dm_a.task_id]
        assert [r.task_id for r in dm_b_tasks] == [dm_b.task_id]
        assert group.task_id not in [r.task_id for r in dm_a_tasks]
        assert group.task_id not in [r.task_id for r in dm_b_tasks]

    def test_tasks_newest_first_max_ten(self, registry):
        for i in range(15):
            _create(
                registry, dedupe_key=f"many:{i}", session_key="telegram:-1:1",
                chat_id="-1", thread_id="1", text=f"task {i}",
            )
        listed = registry.list_for_session("telegram:-1:1", limit=10)
        assert len(listed) == 10
        # newest first: task 14 was created last
        assert listed[0].request_text == "task 14"
        assert listed[-1].request_text == "task 5"


# ---------------------------------------------------------------------------
# D/E: Cancel
# ---------------------------------------------------------------------------

class TestCancel:
    def test_d_cancel_pending_task_reaches_terminal_cancelled(self, registry):
        route = _create_high(
            registry, dedupe_key="c1", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        assert route.status == TaskApprovalStatus.PENDING

        cancelled = registry.cancel(route.task_id)
        assert cancelled is not None
        assert cancelled.status == TaskApprovalStatus.CANCELLED
        assert cancelled.execution_status == "cancelled"

        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "cancelled"
        assert row["execution_status"] == "cancelled"

        # Terminal: cannot then be approved or executed.
        assert registry.approve(route.task_id, decided_by="x") is None
        assert registry.consume_for_execution(route.task_id) is None

    def test_cancel_approved_not_executing_succeeds(self, registry):
        route = _create_high(
            registry, dedupe_key="c2", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(route.task_id, decided_by="x")
        cancelled = registry.cancel(route.task_id)
        assert cancelled is not None
        assert cancelled.status == TaskApprovalStatus.CANCELLED

    def test_e_cancel_already_completed_is_noop(self, registry):
        route = _create(
            registry, dedupe_key="c3", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1", risk=RiskLevel.LOW,
        )
        registry.consume_for_execution(route.task_id)
        registry.mark_executed(route.task_id, success=True)

        result = registry.cancel(route.task_id)
        assert result is None

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executed"
        assert row["approval_status"] == "approved"  # unchanged, not cancelled

    def test_cancel_rejected_is_noop(self, registry):
        route = _create_high(
            registry, dedupe_key="c4", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.reject(route.task_id, decided_by="x")
        assert registry.cancel(route.task_id) is None

    def test_cancel_executing_is_noop_no_safe_cancel_infra(self, registry):
        route = _create_high(
            registry, dedupe_key="c5", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        assert registry.cancel(route.task_id) is None
        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executing"


# ---------------------------------------------------------------------------
# F/G: Retry / Resume single-execution guarantees
# ---------------------------------------------------------------------------

class TestRetryResume:
    def _blocked_high_route(self, registry, dedupe_key="r1"):
        route = _create_high(
            registry, dedupe_key=dedupe_key, session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        registry.mark_blocked_by_provider_limit(route.task_id)
        return route

    def test_f_retry_blocked_gives_exactly_one_execution_claim(self, registry):
        route = self._blocked_high_route(registry)
        resumed = registry.resume(route.task_id)
        assert resumed is not None
        assert resumed.status == TaskApprovalStatus.EXECUTING
        assert resumed.execution_claim_token is not None

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executing"
        assert row["execution_claim_token"] == resumed.execution_claim_token

    def test_g_duplicate_retry_no_duplicate_execution(self, registry):
        route = self._blocked_high_route(registry)
        first = registry.resume(route.task_id)
        second = registry.resume(route.task_id)
        assert first is not None
        assert second is None

        row = tp.get_task_row(route.task_id)
        assert row["execution_status"] == "executing"
        assert row["execution_claim_token"] == first.execution_claim_token

    def test_g_duplicate_retry_across_restart_only_one_wins(self, registry):
        route = self._blocked_high_route(registry)

        reg_a = TaskApprovalRegistry()
        reg_a.load_from_persistence()
        reg_b = TaskApprovalRegistry()
        reg_b.load_from_persistence()

        result_a = reg_a.resume(route.task_id)
        result_b = reg_b.resume(route.task_id)
        successes = [r for r in (result_a, result_b) if r is not None]
        assert len(successes) == 1

    def test_retry_not_eligible_for_pending_or_approved_not_blocked(self, registry):
        route = _create_high(
            registry, dedupe_key="r2", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        assert registry.resume(route.task_id) is None  # still PENDING
        registry.approve(route.task_id, decided_by="x")
        assert registry.resume(route.task_id) is None  # approved, not blocked


# ---------------------------------------------------------------------------
# H: RECOVERY_REQUIRED requires explicit resume
# ---------------------------------------------------------------------------

class TestRecoveryRequiredExplicitResume:
    def test_h_recovery_required_not_auto_resumed_by_reload(self, registry, monkeypatch):
        route = _create_high(
            registry, dedupe_key="h1", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)

        monkeypatch.setattr(tp, "_owner_alive", lambda pid, started: False)
        flagged = tp.recover_stale_executing_tasks()
        assert len(flagged) == 1

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()
        reloaded = restarted.get(route.task_id)
        assert reloaded.execution_status == tp.RECOVERY_REQUIRED
        # Never auto-executing after reload.
        assert reloaded.status != TaskApprovalStatus.EXECUTING

    def test_h_recovery_required_resumable_only_via_explicit_resume(self, registry, monkeypatch):
        route = _create_high(
            registry, dedupe_key="h2", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        monkeypatch.setattr(tp, "_owner_alive", lambda pid, started: False)
        tp.recover_stale_executing_tasks()

        restarted = TaskApprovalRegistry()
        restarted.load_from_persistence()

        # consume_for_execution must NOT work on a recovery_required row
        # (execution_claim_token is stale, not NULL) -- explicit resume()
        # is the only path back to EXECUTING.
        assert restarted.consume_for_execution(route.task_id) is None

        resumed = restarted.resume(route.task_id)
        assert resumed is not None
        assert resumed.status == TaskApprovalStatus.EXECUTING


# ---------------------------------------------------------------------------
# I/J: HIGH task retains Claude provider after resume; no Codex fallback
# ---------------------------------------------------------------------------

class TestNoFallbackOnResume:
    def test_i_high_task_retains_claude_provider_after_resume(self, registry):
        route = _create_high(
            registry, dedupe_key="i1", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        assert route.agent.provider == "anthropic"
        assert route.agent.model == "claude-sonnet-5"

        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        registry.mark_blocked_by_provider_limit(route.task_id)

        resumed = registry.resume(route.task_id)
        assert resumed is not None
        assert resumed.agent.provider == "anthropic"
        assert resumed.agent.model == "claude-sonnet-5"

        row = tp.get_task_row(route.task_id)
        assert row["selected_provider"] == "anthropic"
        assert row["selected_model"] == "claude-sonnet-5"

    def test_j_no_fallback_to_codex_for_high_critical(self, registry):
        route = _create_high(
            registry, dedupe_key="j1", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        registry.mark_blocked_by_provider_limit(route.task_id)
        resumed = registry.resume(route.task_id)

        assert resumed.agent.provider != "openai-codex"
        assert "codex" not in resumed.agent.provider.lower()

        # The forbidden-provider guard itself must still reject DeepSeek
        # (or any future accidental substitution) if ever attempted.
        with pytest.raises(RuntimeError):
            _assert_not_forbidden(AgentSelection(provider="deepseek", model="deepseek-v4"))

    def test_j_critical_task_also_retains_claude_after_resume(self, registry):
        route = _create(
            registry, dedupe_key="j2", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1", text="rm -rf /data", risk=RiskLevel.CRITICAL,
        )
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        registry.mark_blocked_by_provider_limit(route.task_id)
        resumed = registry.resume(route.task_id)
        assert resumed.agent.provider == "anthropic"
        assert resumed.agent.model == "claude-sonnet-5"


# ---------------------------------------------------------------------------
# Queue responsiveness: a blocked/cancelled HIGH task must never affect
# other topics or Codex LOW/MEDIUM routing.
# ---------------------------------------------------------------------------

class TestQueueResponsiveness:
    def test_blocked_high_task_does_not_block_other_topic_or_codex(self, registry):
        blocked = _create_high(
            registry, dedupe_key="q1", session_key="telegram:-1:1",
            chat_id="-1", thread_id="1",
        )
        registry.approve(blocked.task_id, decided_by="x")
        registry.consume_for_execution(blocked.task_id)
        registry.mark_blocked_by_provider_limit(blocked.task_id)

        other_topic_low = _create(
            registry, dedupe_key="q2", session_key="telegram:-1:2",
            chat_id="-1", thread_id="2", risk=RiskLevel.LOW,
        )
        assert other_topic_low.status == TaskApprovalStatus.APPROVED
        consumed = registry.consume_for_execution(other_topic_low.task_id)
        assert consumed is not None
        assert consumed.agent.provider == "openai-codex"

        blocked_row = tp.get_task_row(blocked.task_id)
        assert blocked_row["execution_status"] == "blocked_by_provider_limit"


# ---------------------------------------------------------------------------
# Cross-chat ownership: cancel/resume for a durable row belonging to a
# different chat than the caller must never be reachable purely from the
# registry's chat-scoped view (adapter-layer scope check is exercised at
# the adapter level; this locks the registry-level task_id keying doesn't
# accidentally cross chats).
# ---------------------------------------------------------------------------

class TestChatOwnershipDataIntegrity:
    def test_task_row_records_owning_chat_id(self, registry):
        route = _create_high(
            registry, dedupe_key="own1", session_key="telegram:-555:1",
            chat_id="-555", thread_id="1",
        )
        row = tp.get_task_row(route.task_id)
        assert row["chat_id"] == "-555"
