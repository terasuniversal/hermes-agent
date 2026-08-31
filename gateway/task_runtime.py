"""Small, process-local runtime guard for interactive gateway tasks.

The gateway's agent execution is intentionally allowed to run off the event
loop.  This module contains the state that must remain observable while that
work is waiting in a provider, retrying, or waiting for a user decision.  It
has no provider or adapter dependencies, which keeps the control path cheap
and testable.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class TaskState(str, Enum):
    RUNNING = "RUNNING"
    WAITING_FOR_USER = "WAITING_FOR_USER"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    STALLED = "STALLED"
    BLOCKED_BY_PROVIDER_LIMIT = "BLOCKED_BY_PROVIDER_LIMIT"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class TaskBudgets:
    max_iterations: int = 20
    max_wall_clock_seconds: float = 8 * 60
    max_no_progress_iterations: int = 3
    max_provider_retries: int = 2
    max_tool_timeout_retries: int = 1


@dataclass
class TaskRuntime:
    task_id: str
    topic_key: str
    budgets: TaskBudgets = field(default_factory=TaskBudgets)
    state: TaskState = TaskState.RUNNING
    execution_started_at: float = field(default_factory=time.time)
    execution_deadline: float = 0.0
    last_progress_at: float = field(default_factory=time.time)
    last_iteration_at: float = field(default_factory=time.time)
    iteration_count: int = 0
    provider_retry_count: int = 0
    tool_retry_count: int = 0
    cancellation_requested: bool = False
    clarification: Optional[str] = None
    clarification_question: Optional[str] = None
    pending_user_input_reason: Optional[str] = None
    continuation_stage: Optional[str] = None
    continuation_context: Optional[str] = None
    runtime_profile: Optional[str] = None
    last_runtime_state: Optional[str] = None
    no_progress_count: int = 0
    _last_progress_iteration: int = field(default=0, repr=False)
    _waiting_started_at: Optional[float] = field(default=None, repr=False)
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        if not self.execution_deadline:
            self.execution_deadline = (
                self.execution_started_at + self.budgets.max_wall_clock_seconds
            )

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "task_id": self.task_id,
                "topic_key": self.topic_key,
                "state": self.state.value,
                "execution_started_at": self.execution_started_at,
                "execution_deadline": self.execution_deadline,
                "last_progress_at": self.last_progress_at,
                "last_iteration_at": self.last_iteration_at,
                "iteration_count": self.iteration_count,
                "provider_retry_count": self.provider_retry_count,
                "tool_retry_count": self.tool_retry_count,
                "cancellation_requested": self.cancellation_requested,
                "clarification": self.clarification,
                "clarification_id": self.clarification,
                "clarification_question": self.clarification_question,
                "pending_user_input_reason": self.pending_user_input_reason,
                "continuation_stage": self.continuation_stage,
                "continuation_context": self.continuation_context,
                "runtime_profile": self.runtime_profile,
                "no_progress_count": self.no_progress_count,
                "last_runtime_state": self.last_runtime_state or self.state.value,
            }

    def _persist(self) -> None:
        try:
            from gateway.task_persistence import update_runtime_state
            update_runtime_state(self.task_id, self.snapshot())
        except Exception:
            # Runtime telemetry must never make the agent fail.
            pass

    def progress(self, *, iteration: bool = False) -> None:
        now = time.time()
        with self._lock:
            self.last_progress_at = now
            if iteration:
                self.iteration_count += 1
                self.last_iteration_at = now
                self._last_progress_iteration = self.iteration_count
            self._enforce_limits_locked(now)
        self._persist()

    def mark_progress(self, _description: str = "") -> None:
        with self._lock:
            self.last_progress_at = time.time()
        self._persist()

    def record_iteration(self, *, meaningful_progress: bool = False) -> None:
        """Record one loop iteration, optionally refreshing progress."""
        now = time.time()
        with self._lock:
            self.iteration_count += 1
            self.last_iteration_at = now
            if meaningful_progress:
                self.last_progress_at = now
                self._last_progress_iteration = self.iteration_count
            self._enforce_limits_locked(now)
        self._persist()

    def provider_retry(self) -> bool:
        with self._lock:
            if self.provider_retry_count >= self.budgets.max_provider_retries:
                self.state = TaskState.STALLED
                return False
            self.provider_retry_count += 1
            self.last_iteration_at = time.time()
            self._enforce_limits_locked(self.last_iteration_at)
            result = self.state == TaskState.RUNNING
        self._persist()
        return result

    def tool_timeout_retry(self) -> bool:
        with self._lock:
            if self.tool_retry_count >= self.budgets.max_tool_timeout_retries:
                self.state = TaskState.STALLED
                return False
            self.tool_retry_count += 1
            self.last_iteration_at = time.time()
            self._enforce_limits_locked(self.last_iteration_at)
            result = self.state == TaskState.RUNNING
        self._persist()
        return result

    def request_cancel(self) -> bool:
        with self._lock:
            if self.state in {TaskState.CANCELLED, TaskState.COMPLETED, TaskState.FAILED}:
                return False
            self.cancellation_requested = True
            self._cancel_event.set()
        self._persist()
        return True

    def cancellation_requested_now(self) -> bool:
        return self.cancellation_requested or self._cancel_event.is_set()

    def wait_interruptibly(self, seconds: float) -> bool:
        """Wait for cancellation without sleeping the gateway event loop."""
        return self._cancel_event.wait(max(0.0, seconds))

    def enter_clarification(self, clarification_id: str, question: str = "") -> None:
        now = time.time()
        with self._lock:
            self.state = TaskState.WAITING_FOR_USER
            self.clarification = clarification_id
            self.clarification_question = question
            self.pending_user_input_reason = "clarification"
            self.continuation_stage = "clarification_waiting"
            self.last_runtime_state = "WAITING_FOR_USER"
            self._waiting_started_at = now
        self._persist()

    def resume_after_clarification(self) -> bool:
        now = time.time()
        with self._lock:
            if self.state != TaskState.WAITING_FOR_USER:
                return False
            self.state = TaskState.RUNNING
            self.clarification = None
            self.clarification_question = None
            self.pending_user_input_reason = None
            self.continuation_stage = "clarification_answered"
            if self._waiting_started_at is not None:
                self.execution_deadline += max(0.0, now - self._waiting_started_at)
            self._waiting_started_at = None
            self.last_progress_at = now
        self._persist()
        return True

    def mark_provider_limit(self) -> None:
        with self._lock:
            self.state = TaskState.BLOCKED_BY_PROVIDER_LIMIT
        self._persist()

    def mark_stale(self) -> None:
        with self._lock:
            if self.state == TaskState.RUNNING:
                self.state = TaskState.RECOVERY_REQUIRED
        self._persist()

    def watchdog(self, now: Optional[float] = None) -> TaskState:
        with self._lock:
            if self.state == TaskState.WAITING_FOR_USER:
                return self.state
            self._enforce_limits_locked(time.time() if now is None else now)
            return self.state

    def finish(self, *, success: bool = True) -> None:
        with self._lock:
            if self.cancellation_requested:
                self.state = TaskState.CANCELLED
            elif self.state in {
                TaskState.STALLED,
                TaskState.BLOCKED_BY_PROVIDER_LIMIT,
                TaskState.RECOVERY_REQUIRED,
            }:
                return
            else:
                self.state = TaskState.COMPLETED if success else TaskState.FAILED
        self._persist()

    def _enforce_limits_locked(self, now: float) -> None:
        if self.cancellation_requested:
            self.state = TaskState.CANCELLED
        elif now >= self.execution_deadline:
            self.state = TaskState.STALLED
        elif self.iteration_count >= self.budgets.max_iterations:
            self.state = TaskState.STALLED
        elif (
            self.iteration_count - self._last_progress_iteration
            >= self.budgets.max_no_progress_iterations
        ):
            self.state = TaskState.STALLED
        self.no_progress_count = max(0, self.iteration_count - self._last_progress_iteration)


class TaskRuntimeRegistry:
    """Per-topic registry; a blocked task never locks another topic."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, TaskRuntime] = {}

    def start(self, task_id: str, topic_key: str, budgets: Optional[TaskBudgets] = None) -> TaskRuntime:
        task = TaskRuntime(task_id=task_id, topic_key=topic_key, budgets=budgets or TaskBudgets())
        try:
            from gateway.task_persistence import get_task_row
            row = get_task_row(task_id)
            if row:
                task.execution_started_at = row.get("execution_started_at") or task.execution_started_at
                task.execution_deadline = row.get("execution_deadline") or task.execution_deadline
                task.last_progress_at = row.get("last_progress_at") or task.last_progress_at
                task.last_iteration_at = row.get("last_iteration_at") or task.last_iteration_at
                task.iteration_count = int(row.get("iteration_count") or 0)
                task.provider_retry_count = int(row.get("provider_retry_count") or 0)
                task.tool_retry_count = int(row.get("tool_retry_count") or 0)
                task.cancellation_requested = bool(row.get("cancellation_requested"))
                task.no_progress_count = int(row.get("no_progress_count") or 0)
                task.runtime_profile = row.get("runtime_profile")
                task.clarification = row.get("clarification_id")
                task.clarification_question = row.get("clarification_question")
                task.pending_user_input_reason = row.get("pending_user_input_reason")
                task.continuation_stage = row.get("continuation_stage")
                task.continuation_context = row.get("continuation_context")
                if row.get("execution_status") == "waiting_for_user":
                    task.state = TaskState.WAITING_FOR_USER
                elif row.get("cancellation_requested"):
                    task.state = TaskState.CANCELLED
        except Exception:
            pass
        with self._lock:
            self._tasks[task_id] = task
        task._persist()
        return task

    def get(self, task_id: str) -> Optional[TaskRuntime]:
        with self._lock:
            return self._tasks.get(task_id)

    def request_cancel(self, task_id: str) -> bool:
        task = self.get(task_id)
        return task.request_cancel() if task else False

    def snapshots(self, topic_key: Optional[str] = None) -> list[dict]:
        with self._lock:
            tasks = list(self._tasks.values())
        return [t.snapshot() for t in tasks if topic_key is None or t.topic_key == topic_key]


_DEFAULT_REGISTRY = TaskRuntimeRegistry()


def get_task_runtime_registry() -> TaskRuntimeRegistry:
    """Return the gateway-process registry used by lightweight integrations."""
    return _DEFAULT_REGISTRY


def classify_provider_failure(error: BaseException | str) -> str:
    text = str(error).lower()
    if any(marker in text for marker in ("quota", "rate limit", "session limit", "429")):
        return TaskState.BLOCKED_BY_PROVIDER_LIMIT.value
    return "RETRYABLE_PROVIDER_FAILURE"


def select_execution_provider(*, policy: str, requested_provider: str, requested_model: str) -> tuple[str, str]:
    """Apply an explicit provider policy without silent cross-provider swaps."""
    normalized = (policy or "").strip().lower().replace("-", "_")
    if normalized in {"codex_only", "codex"}:
        return "openai-codex", requested_model if requested_provider == "openai-codex" else "gpt-5.6-luna"
    return requested_provider, requested_model


__all__ = ["TaskBudgets", "TaskRuntime", "TaskRuntimeRegistry", "TaskState", "classify_provider_failure", "get_task_runtime_registry", "select_execution_provider"]
