"""Tests for Hermes Telegram V1.2.1 — callback ownership hardening and
durable callback resolution.

Covers Phase F:
  1. Callback same chat + same topic -> allowed.
  2. Same chat + wrong topic -> denied.
  3. Different chat -> denied.
  4. Private-chat callback -> allowed only for matching private session.
  5. Approve after gateway restart -> one execution claim.
  6. Reject after restart -> rejected, zero execution.
  7. Retry blocked task after restart -> one claim.
  8. Cancel after restart -> correct terminal state.
  9. Duplicate durable callback -> no duplicate execution.
  10. Forged task_id from another topic -> denied.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.task_persistence as tp
from gateway.config import Platform, PlatformConfig
from gateway.session import build_telegram_topic_session_key
from gateway.task_router import (
    AgentSelection,
    RiskLevel,
    TaskApprovalRegistry,
    TaskApprovalStatus,
    select_agent_for_risk,
)


@pytest.fixture(autouse=True)
def _fresh_db(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tp, "_db_path", lambda: home / "state.db")


@pytest.fixture
def registry():
    return TaskApprovalRegistry()


def _create_high(registry, *, chat_id, thread_id, dedupe_key, text="deploy this"):
    session_key = build_telegram_topic_session_key(chat_id, thread_id or None)
    return registry.create_or_get(
        dedupe_key=dedupe_key,
        session_key=session_key,
        chat_id=chat_id,
        thread_id=thread_id,
        user_id="1",
        request_text=text,
        risk=RiskLevel.HIGH,
        agent=select_agent_for_risk(RiskLevel.HIGH),
    )


# ---------------------------------------------------------------------------
# Registry-level: validate_callback_identity + resolve_for_callback
# ---------------------------------------------------------------------------

class TestValidateCallbackIdentity:
    def test_1_same_chat_same_topic_allowed(self, registry):
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="a1")
        assert registry.validate_callback_identity(
            route, platform="telegram", chat_id="-100999", thread_id="3",
        ) is True

    def test_2_same_chat_wrong_topic_denied(self, registry):
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="a2")
        assert registry.validate_callback_identity(
            route, platform="telegram", chat_id="-100999", thread_id="5",
        ) is False

    def test_3_different_chat_denied(self, registry):
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="a3")
        assert registry.validate_callback_identity(
            route, platform="telegram", chat_id="-555555", thread_id="3",
        ) is False

    def test_4_private_chat_matching_session_allowed(self, registry):
        route = _create_high(registry, chat_id="111", thread_id="", dedupe_key="a4")
        # Private chat: no forum topic. Caller thread_id may arrive as None
        # (typical for DMs) or "" -- both must be accepted as "general".
        assert registry.validate_callback_identity(
            route, platform="telegram", chat_id="111", thread_id=None,
        ) is True
        assert registry.validate_callback_identity(
            route, platform="telegram", chat_id="111", thread_id="",
        ) is True

    def test_4_private_chat_wrong_chat_denied(self, registry):
        route = _create_high(registry, chat_id="111", thread_id="", dedupe_key="a5")
        assert registry.validate_callback_identity(
            route, platform="telegram", chat_id="222", thread_id=None,
        ) is False

    def test_non_telegram_platform_denied(self, registry):
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="a6")
        assert registry.validate_callback_identity(
            route, platform="discord", chat_id="-100999", thread_id="3",
        ) is False

    def test_10_forged_task_id_from_another_topic_denied(self, registry):
        """A task_id that genuinely belongs to Topic 3 must fail identity
        validation when presented via a callback from Topic 5, even though
        the task_id itself is real and resolvable (simulating a forged/
        replayed callback_data payload)."""
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="a7")
        # Attacker in a different topic of the same chat presents this
        # task_id via their own callback context (topic 5).
        resolved = registry.resolve_for_callback(route.task_id)
        assert resolved is not None  # task_id is real/resolvable
        assert registry.validate_callback_identity(
            resolved, platform="telegram", chat_id="-100999", thread_id="5",
        ) is False


class TestResolveForCallback:
    def test_resolves_from_memory_first(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="b1")
        resolved = registry.resolve_for_callback(route.task_id)
        assert resolved is not None
        assert resolved.task_id == route.task_id

    def test_falls_back_to_durable_row_when_absent_from_memory(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="b2")

        # Simulate "not in this process's memory" (e.g. recovered/created by
        # a different process, or evicted) without a restart.
        fresh_registry = TaskApprovalRegistry()
        resolved = fresh_registry.resolve_for_callback(route.task_id)
        assert resolved is not None
        assert resolved.task_id == route.task_id
        assert resolved.chat_id == "-1"
        assert resolved.thread_id == "1"

    def test_resolve_does_not_mutate_hot_registry(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="b3")
        fresh_registry = TaskApprovalRegistry()
        fresh_registry.resolve_for_callback(route.task_id)
        # Durable-only resolution must be read-only: not inserted into the
        # fresh registry's hot dict as a side effect.
        assert fresh_registry.get(route.task_id) is None

    def test_unknown_task_id_resolves_to_none(self, registry):
        assert registry.resolve_for_callback("does-not-exist") is None


# ---------------------------------------------------------------------------
# Restart behavior (C) + duplicate protection (D), via durable-only registry
# instances simulating separate processes.
# ---------------------------------------------------------------------------

class TestRestartCallbackBehavior:
    def test_5_approve_after_restart_one_execution_claim(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="c1")
        # "restart": fresh registry, nothing in memory.
        restarted = TaskApprovalRegistry()
        resolved = restarted.resolve_for_callback(route.task_id)
        assert resolved is not None
        assert restarted.validate_callback_identity(
            resolved, platform="telegram", chat_id="-1", thread_id="1",
        )
        approved = restarted.approve(route.task_id, decided_by="telegram:1:user")
        assert approved is not None
        assert approved.status == TaskApprovalStatus.APPROVED

        claimed = restarted.consume_for_execution(route.task_id)
        assert claimed is not None
        assert claimed.execution_claim_token is not None

        # A second, independent "process" must not get a second claim.
        another = TaskApprovalRegistry()
        another.load_from_persistence()
        assert another.consume_for_execution(route.task_id) is None

    def test_6_reject_after_restart_zero_execution(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="c2")
        restarted = TaskApprovalRegistry()
        resolved = restarted.resolve_for_callback(route.task_id)
        assert restarted.validate_callback_identity(
            resolved, platform="telegram", chat_id="-1", thread_id="1",
        )
        rejected = restarted.reject(route.task_id, decided_by="telegram:1:user")
        assert rejected is not None
        assert rejected.status == TaskApprovalStatus.REJECTED

        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "rejected"
        assert row["execution_status"] == "rejected"
        assert restarted.consume_for_execution(route.task_id) is None

    def test_7_retry_blocked_task_after_restart_one_claim(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="c3")
        registry.approve(route.task_id, decided_by="x")
        registry.consume_for_execution(route.task_id)
        registry.mark_blocked_by_provider_limit(route.task_id)

        restarted = TaskApprovalRegistry()
        resolved = restarted.resolve_for_callback(route.task_id)
        assert resolved is not None
        assert resolved.execution_status == "blocked_by_provider_limit"
        assert restarted.validate_callback_identity(
            resolved, platform="telegram", chat_id="-1", thread_id="1",
        )
        resumed = restarted.resume(route.task_id)
        assert resumed is not None
        assert resumed.status == TaskApprovalStatus.EXECUTING

        # Duplicate retry from a second independent process must not claim again.
        another = TaskApprovalRegistry()
        another.load_from_persistence()
        assert another.resume(route.task_id) is None

    def test_8_cancel_after_restart_correct_terminal_state(self, registry):
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="c4")
        restarted = TaskApprovalRegistry()
        resolved = restarted.resolve_for_callback(route.task_id)
        assert restarted.validate_callback_identity(
            resolved, platform="telegram", chat_id="-1", thread_id="1",
        )
        cancelled = restarted.cancel(route.task_id)
        assert cancelled is not None
        assert cancelled.status == TaskApprovalStatus.CANCELLED

        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "cancelled"
        assert row["execution_status"] == "cancelled"

    def test_9_duplicate_durable_callback_no_duplicate_execution(self, registry):
        """Two independent 'processes', both resolving the task durably
        and both attempting Approve+consume, must yield exactly one
        execution claim between them."""
        route = _create_high(registry, chat_id="-1", thread_id="1", dedupe_key="c5")

        reg_a = TaskApprovalRegistry()
        reg_a.resolve_for_callback(route.task_id)
        approved_a = reg_a.approve(route.task_id, decided_by="telegram:1:user")

        reg_b = TaskApprovalRegistry()
        route_b = reg_b.resolve_for_callback(route.task_id)
        # reg_b never loaded the task into memory via load_from_persistence,
        # so its own in-memory approve() would miss -- this test targets the
        # execution claim layer specifically, which is durable regardless.
        assert route_b is not None

        claim_a = reg_a.consume_for_execution(route.task_id)
        assert claim_a is not None

        reg_c = TaskApprovalRegistry()
        reg_c.load_from_persistence()
        claim_c = reg_c.consume_for_execution(route.task_id)
        assert claim_c is None  # durable claim already taken

        row = tp.get_task_row(route.task_id)
        assert row["execution_claim_token"] == claim_a.execution_claim_token


# ---------------------------------------------------------------------------
# Adapter-level: full callback path through _handle_task_control_callback
# and the tr:approve/reject branch, including ownership denial.
# ---------------------------------------------------------------------------

def _make_adapter():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    config = PlatformConfig(enabled=True, token="test-token", extra={})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


def _make_query(data, *, chat_id, thread_id=None, user_id="1", first_name="Owner"):
    query = AsyncMock()
    query.data = data
    query.message = MagicMock()
    query.message.chat_id = chat_id
    query.message.message_thread_id = thread_id
    query.from_user = MagicMock()
    query.from_user.id = user_id
    query.from_user.first_name = first_name
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = MagicMock()
    update.callback_query = query
    return update, query


class TestAdapterCallbackOwnership:
    @pytest.mark.asyncio
    async def test_cancel_wrong_topic_denied_no_mutation(self, registry, monkeypatch):
        monkeypatch.setattr("gateway.task_router.get_task_registry", lambda: registry)
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="d1")

        adapter = _make_adapter()
        runner_stub = SimpleNamespace(_resume_retried_telegram_task=AsyncMock())
        adapter._message_handler = SimpleNamespace(__self__=runner_stub)

        # Callback arrives claiming chat -100999 but topic 5 (wrong topic).
        update, query = _make_query(f"tr:cancel:{route.task_id}", chat_id=-100999, thread_id="5")
        context = MagicMock()
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
        await adapter._handle_callback_query(update, context)

        assert "not valid in this chat/topic" in query.answer.call_args.kwargs.get("text", "")
        # No mutation: task is still PENDING.
        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "pending"

    @pytest.mark.asyncio
    async def test_cancel_wrong_chat_denied_no_mutation(self, registry, monkeypatch):
        monkeypatch.setattr("gateway.task_router.get_task_registry", lambda: registry)
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="d2")

        adapter = _make_adapter()
        adapter._message_handler = SimpleNamespace(
            __self__=SimpleNamespace(_resume_retried_telegram_task=AsyncMock())
        )

        update, query = _make_query(f"tr:cancel:{route.task_id}", chat_id=-555555, thread_id="3")
        context = MagicMock()
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
        await adapter._handle_callback_query(update, context)

        assert "not valid in this chat/topic" in query.answer.call_args.kwargs.get("text", "")
        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "pending"

    @pytest.mark.asyncio
    async def test_cancel_correct_chat_topic_succeeds(self, registry, monkeypatch):
        monkeypatch.setattr("gateway.task_router.get_task_registry", lambda: registry)
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="d3")

        adapter = _make_adapter()
        adapter._message_handler = SimpleNamespace(
            __self__=SimpleNamespace(_resume_retried_telegram_task=AsyncMock())
        )

        update, query = _make_query(f"tr:cancel:{route.task_id}", chat_id=-100999, thread_id="3")
        context = MagicMock()
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
        await adapter._handle_callback_query(update, context)

        query.answer.assert_called_once()
        assert "Cancelled" in query.answer.call_args.kwargs.get("text", "")
        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_approve_callback_durable_resolution_after_simulated_restart(
        self, registry, monkeypatch,
    ):
        """Task created by one registry instance, approved via a callback
        resolved against a SECOND (fresh, 'post-restart') registry instance
        that never loaded it into memory -- exercises the durable fallback
        path end-to-end through the adapter."""
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="d4")

        restarted_registry = TaskApprovalRegistry()
        monkeypatch.setattr("gateway.task_router.get_task_registry", lambda: restarted_registry)

        adapter = _make_adapter()
        resume_mock = AsyncMock()
        adapter._message_handler = SimpleNamespace(
            __self__=SimpleNamespace(_resume_approved_telegram_task=resume_mock)
        )
        # No adapter._task_approval_state entry either (simulates a fresh
        # adapter instance after restart) -- durable route status must
        # still gate the "already resolved" fast-path correctly.

        update, query = _make_query(f"tr:approve:{route.task_id}", chat_id=-100999, thread_id="3")
        context = MagicMock()
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
        await adapter._handle_callback_query(update, context)

        assert "Approved" in query.answer.call_args.kwargs.get("text", "")
        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "approved"
        resume_mock.assert_awaited_once_with(route.task_id)

    @pytest.mark.asyncio
    async def test_approve_wrong_topic_denied_durable_unchanged(self, registry, monkeypatch):
        route = _create_high(registry, chat_id="-100999", thread_id="3", dedupe_key="d5")

        restarted_registry = TaskApprovalRegistry()
        monkeypatch.setattr("gateway.task_router.get_task_registry", lambda: restarted_registry)

        adapter = _make_adapter()
        adapter._message_handler = SimpleNamespace(
            __self__=SimpleNamespace(_resume_approved_telegram_task=AsyncMock())
        )

        update, query = _make_query(f"tr:approve:{route.task_id}", chat_id=-100999, thread_id="99")
        context = MagicMock()
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
        await adapter._handle_callback_query(update, context)

        assert "not valid in this chat/topic" in query.answer.call_args.kwargs.get("text", "")
        row = tp.get_task_row(route.task_id)
        assert row["approval_status"] == "pending"
