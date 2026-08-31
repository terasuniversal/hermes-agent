from gateway.task_runtime import (
    TaskBudgets,
    TaskRuntimeRegistry,
    TaskState,
    classify_provider_failure,
    select_execution_provider,
)


def test_telegram_interactive_budget_is_20_even_when_global_max_is_150(monkeypatch):
    from gateway.config import Platform
    from gateway.run import _gateway_max_iterations
    from gateway.session import SessionSource

    monkeypatch.setenv("HERMES_MAX_ITERATIONS", "150")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123")
    assert _gateway_max_iterations(source, {"agent": {"max_turns": 150}}) == 20


def test_telegram_interactive_explicit_budget_overrides_default(monkeypatch):
    from gateway.config import Platform
    from gateway.run import _gateway_max_iterations
    from gateway.session import SessionSource

    monkeypatch.delenv("HERMES_TELEGRAM_MAX_ITERATIONS", raising=False)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123")
    assert _gateway_max_iterations(
        source, {"gateway": {"interactive_max_iterations": 37}}
    ) == 37


def test_telegram_runtime_guard_cannot_exceed_effective_budget():
    task = TaskRuntimeRegistry().start("telegram-budget", "telegram:123:general")
    for _ in range(20):
        task.record_iteration(meaningful_progress=True)
    assert task.iteration_count == 20
    assert task.watchdog() == TaskState.STALLED


def test_control_state_is_observable_and_cancel_is_interruptible():
    task = TaskRuntimeRegistry().start("t1", "telegram:chat:topic")
    task.enter_clarification("c1")
    assert task.snapshot()["state"] == TaskState.WAITING_FOR_USER.value
    assert task.request_cancel()
    assert task.cancellation_requested_now()
    assert task.wait_interruptibly(0.01)
    task.finish()
    assert task.state == TaskState.CANCELLED


def test_blocked_backoff_can_be_cancelled_while_other_topic_runs():
    registry = TaskRuntimeRegistry()
    blocked = registry.start("backoff", "telegram:chat:topic-a")
    other = registry.start("other", "telegram:chat:topic-b")
    blocked.provider_retry()
    blocked.enter_clarification("provider-backoff")
    assert registry.request_cancel("backoff")
    blocked.finish()
    other.record_iteration(meaningful_progress=True)
    assert blocked.state == TaskState.CANCELLED
    assert other.state == TaskState.RUNNING
    assert registry.snapshots("telegram:chat:topic-b")[0]["iteration_count"] == 1


def test_clarification_resumes_without_consuming_an_iteration():
    task = TaskRuntimeRegistry().start("t1", "topic")
    task.enter_clarification("c1")
    assert task.resume_after_clarification()
    assert task.state == TaskState.RUNNING
    assert task.iteration_count == 0


def test_iteration_and_no_progress_caps():
    task = TaskRuntimeRegistry().start(
        "t1", "topic", TaskBudgets(max_iterations=20, max_no_progress_iterations=3)
    )
    task.record_iteration()
    task.record_iteration()
    task.record_iteration()
    assert task.watchdog() == TaskState.STALLED

    capped = TaskRuntimeRegistry().start("cap", "topic", TaskBudgets(max_iterations=2))
    capped.record_iteration(meaningful_progress=True)
    capped.record_iteration(meaningful_progress=True)
    assert capped.state == TaskState.STALLED


def test_wall_clock_timeout_and_retry_caps():
    task = TaskRuntimeRegistry().start(
        "t1", "topic", TaskBudgets(max_wall_clock_seconds=1, max_provider_retries=2)
    )
    assert task.watchdog(task.execution_deadline + 1) == TaskState.STALLED

    task = TaskRuntimeRegistry().start("t2", "topic", TaskBudgets(max_provider_retries=2))
    assert task.provider_retry()
    assert task.provider_retry()
    assert not task.provider_retry()


def test_provider_limit_is_distinct_and_topics_are_independent():
    registry = TaskRuntimeRegistry()
    blocked = registry.start("blocked", "topic-a")
    other = registry.start("other", "topic-b")
    blocked.mark_provider_limit()
    assert blocked.state == TaskState.BLOCKED_BY_PROVIDER_LIMIT
    assert other.state == TaskState.RUNNING
    assert classify_provider_failure("HTTP 429 quota exceeded") == TaskState.BLOCKED_BY_PROVIDER_LIMIT.value


def test_codex_only_cannot_select_anthropic():
    assert select_execution_provider(
        policy="codex_only",
        requested_provider="anthropic",
        requested_model="claude-sonnet-5",
    ) == ("openai-codex", "gpt-5.6-luna")


def test_stale_running_requires_explicit_recovery():
    task = TaskRuntimeRegistry().start("t1", "topic")
    task.mark_stale()
    assert task.state == TaskState.RECOVERY_REQUIRED
    assert task.state != TaskState.RUNNING
