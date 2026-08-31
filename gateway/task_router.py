"""Risk-based task router for incoming Telegram tasks.

Classifies an inbound Telegram task's risk (LOW/MEDIUM/HIGH/CRITICAL) and
selects which agent/model is allowed to run it:

  - LOW/MEDIUM    -> gpt-5.6-luna via the openai-codex provider. No approval
                      gate; the task proceeds immediately.
  - HIGH/CRITICAL -> paused pending explicit Telegram approval. Only after an
                      authorized approver approves does it route to
                      claude-sonnet-5 via the anthropic provider.

DeepSeek is never selected by this router, at any risk level, and never used
as a fallback (see ``_FORBIDDEN_PROVIDER_SUBSTRINGS``).

This module owns its own pending-approval registry (task_id keyed,
thread-safe, atomic approve/reject/consume). It is intentionally separate
from ``tools.approval``'s dangerous-shell-command queue: task-routing
approval (which *agent* runs a whole task) and in-turn command approval
(whether one shell command inside an already-running turn is allowed) are
different concerns with different payload shapes and lifecycles. Keeping
them apart means this module can be added, tested, and reasoned about
without touching the existing, heavily-exercised command-approval logic.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger("gateway.task_router")

_AUDIT_TEXT_PREVIEW_CHARS = 200
_LONG_TASK_MEDIUM_THRESHOLD = 4000


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    EXECUTED = "executed"
    CANCELLED = "cancelled"
    # Reserved for the future /revise flow (the Telegram "Revise" button
    # already exists — see plugins/platforms/telegram/adapter.py — but its
    # callback is not wired yet; V1.1 only adds the durable state slot so
    # the schema does not need another migration once it is).
    REVISION_REQUESTED = "revision_requested"


@dataclass(frozen=True)
class AgentSelection:
    provider: str
    model: str


# The only two agent selections this router may ever return. DeepSeek (or
# any other provider) must never be selected here, at any risk level, and
# never substituted as a fallback.
_LOW_MEDIUM_AGENT = AgentSelection(provider="openai-codex", model="gpt-5.6-luna")
_HIGH_CRITICAL_AGENT = AgentSelection(provider="anthropic", model="claude-sonnet-5")

_FORBIDDEN_PROVIDER_SUBSTRINGS = ("deepseek",)


def _assert_not_forbidden(selection: AgentSelection) -> AgentSelection:
    provider = (selection.provider or "").lower()
    model = (selection.model or "").lower()
    for bad in _FORBIDDEN_PROVIDER_SUBSTRINGS:
        if bad in provider or bad in model:
            raise RuntimeError(
                f"task_router: refusing forbidden agent selection {selection!r}"
            )
    return selection


# --- Risk classification ----------------------------------------------------
#
# Keyword/regex heuristics only. ``text`` is untrusted user input: it is
# matched read-only against these patterns and is never evaluated, executed,
# or interpolated into a shell/SQL/format string.

_CRITICAL_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bdrop\s+(table|database)\b",
    r"\bdelete\s+from\b",
    r"\bformat\s+c:",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bwipe\b",
    r"\brevoke\b",
    r"\bproduction\b.*\b(deploy|delete|migrat)",
    r"\bcredentials?\b",
    r"\bapi[_ ]?keys?\b",
    r"\bsecrets?\b",
    r"\bprivate[_ ]?keys?\b",
    r"\bpayment\b",
    r"\btransfer\s+(funds|money)\b",
    r"\bwire\s+transfer\b",
    r"\bpush\s+--force\b",
    r"\bforce[- ]push\b",
    r"\bdeploy\s+to\s+prod",
    r"\bchmod\s+777\b",
    r"\bsudo\s+rm\b",
    r"\bdisable\s+(firewall|auth)\b",
]

_HIGH_PATTERNS = [
    r"\bdeploy\b",
    r"\bmigrat(e|ion)\b",
    r"\bdrop\b",
    r"\bdelete\b",
    r"\boverwrite\b",
    r"\breset\s+(database|db)\b",
    r"\bgit\s+push\b",
    r"\bpublish\b",
    r"\brelease\b",
    r"\bgrant\s+access\b",
    r"\bchange\s+password\b",
    r"\brotate\s+(key|secret)\b",
    r"\bmerge\s+to\s+main\b",
    r"\bkill\s+process\b",
    r"\brls\b",
    r"\brow[- ]level\s+security\b",
    r"\bsecurity\s+polic(?:y|ies)\b",
    r"\brbac\b",
    r"\bauthentication\b",
]


def classify_task_risk(text: Optional[str]) -> RiskLevel:
    """Classify the risk of an inbound task's free-text request.

    Pure and read-only: pattern-matches ``text`` and never executes,
    evaluates, or shells out to it. Defaults to LOW when the text is empty
    or matches nothing risky — HIGH/CRITICAL tasks are recognizable by
    clearly destructive or sensitive verbs, so an unmatched task is the
    safe default rather than a missed one.
    """
    if not text or not text.strip():
        return RiskLevel.LOW
    lowered = text.lower()
    for pattern in _CRITICAL_PATTERNS:
        if re.search(pattern, lowered):
            return RiskLevel.CRITICAL
    for pattern in _HIGH_PATTERNS:
        if re.search(pattern, lowered):
            return RiskLevel.HIGH
    if len(text) > _LONG_TASK_MEDIUM_THRESHOLD:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def select_agent_for_risk(risk: RiskLevel, *, execution_policy: str = "") -> AgentSelection:
    """Map a risk level to the agent/model allowed to run it.

    LOW/MEDIUM route directly to gpt-5.6-luna (OpenAI Codex).
    HIGH/CRITICAL route to claude-sonnet-5 (Anthropic) — callers MUST NOT
    execute a HIGH/CRITICAL task with this selection until it has cleared
    the approval gate in :class:`TaskApprovalRegistry`.
    """
    policy = (execution_policy or "").strip().lower().replace("-", "_")
    if policy in {"codex_only", "codex"}:
        return _assert_not_forbidden(_LOW_MEDIUM_AGENT)
    if risk in (RiskLevel.LOW, RiskLevel.MEDIUM):
        return _assert_not_forbidden(_LOW_MEDIUM_AGENT)
    if risk in (RiskLevel.HIGH, RiskLevel.CRITICAL):
        return _assert_not_forbidden(_HIGH_CRITICAL_AGENT)
    raise ValueError(f"unknown risk level: {risk!r}")


def requires_approval(risk: RiskLevel) -> bool:
    return risk in (RiskLevel.HIGH, RiskLevel.CRITICAL)


def infer_environment(text: Optional[str]) -> str:
    """Infer the affected environment for a human approval summary."""
    lowered = (text or "").lower()
    if re.search(r"\bproduction\b|\bprod\b", lowered):
        return "production"
    if re.search(r"\bstaging\b|\bstage\b", lowered):
        return "staging"
    return "local"


def approval_reason(risk: RiskLevel) -> str:
    if risk == RiskLevel.CRITICAL:
        return "destructive, production-sensitive, or secret-bearing operation"
    if risk == RiskLevel.HIGH:
        return "architecture, security, access-control, database, or deployment change"
    return "routine task"


def classify_and_select(text: Optional[str], *, execution_policy: str = "") -> tuple[RiskLevel, AgentSelection]:
    """Convenience: classify risk then select the corresponding agent."""
    risk = classify_task_risk(text)
    return risk, select_agent_for_risk(risk, execution_policy=execution_policy)


def infer_execution_policy(text: Optional[str]) -> str:
    """Recognize an explicit per-task Codex-only instruction.

    This is deliberately narrow: a normal mention of Codex is not a policy,
    while phrases such as ``use Codex only`` and ``no Claude`` are explicit
    routing constraints supplied by the user.
    """
    lowered = (text or "").lower()
    if re.search(r"\bcodex\s+only\b|\bonly\s+codex\b|\bno\s+(?:claude|anthropic)\b", lowered):
        return "codex_only"
    return ""


# --- Task approval registry --------------------------------------------------


def _preview(text: str, limit: int = _AUDIT_TEXT_PREVIEW_CHARS) -> str:
    text = (text or "").replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


@dataclass
class TaskRoute:
    """One inbound Telegram task's risk-routing + approval state."""

    task_id: str
    session_key: str
    chat_id: str
    thread_id: str
    user_id: str
    request_text: str
    risk: RiskLevel
    agent: AgentSelection
    status: TaskApprovalStatus
    created_at: float = field(default_factory=time.time)
    decided_at: Optional[float] = None
    decided_by: Optional[str] = None
    executed_at: Optional[float] = None
    execution_status: str = "not_started"
    prompt_sent: bool = False
    dedupe_key: Optional[str] = None
    # Durable single-execution claim token (see gateway/task_persistence.py).
    # Set only once, by consume_for_execution, and never cleared.
    execution_claim_token: Optional[str] = None


def _copy(route: TaskRoute) -> TaskRoute:
    return dataclasses.replace(route)


def _persist(route: TaskRoute) -> None:
    """Best-effort durable upsert; never raises to the caller.

    Mirrors the ledger contract in gateway/delivery_ledger.py: persistence
    is additive safety, not a dependency the in-memory registry can be
    blocked by. A DB error here is logged and swallowed so approve/reject/
    execute always complete for the live process even if the disk write
    momentarily fails.

    ``TaskRoute.status`` is a single in-memory field that also carries the
    EXECUTING/EXECUTED execution phases (for the existing in-process
    idempotency checks). The durable schema keeps ``approval_status`` and
    ``execution_status`` as two separate columns per the persistence data
    model (PHASE 2): ``approval_status`` only ever holds
    PENDING/APPROVED/REJECTED/REVISION_REQUESTED — a task that has moved on
    to EXECUTING/EXECUTED is still, and remains, "approved" from an
    approval-decision point of view. ``_approval_status_for_persistence``
    performs that narrowing so a resumed/executing task is never
    mis-recorded as needing approval again.
    """
    try:
        from gateway.task_persistence import upsert_task_row
        from gateway.task_runtime import get_task_runtime_registry

        _runtime = get_task_runtime_registry().get(route.task_id)
        _runtime_state = _runtime.snapshot() if _runtime is not None else None

        upsert_task_row(
            task_id=route.task_id,
            platform="telegram",
            chat_id=route.chat_id,
            message_thread_id=route.thread_id or "",
            session_key=route.session_key,
            user_id=route.user_id,
            dedupe_key=route.dedupe_key,
            request_text=route.request_text,
            risk_level=route.risk.value,
            selected_provider=route.agent.provider,
            selected_model=route.agent.model,
            approval_status=_approval_status_for_persistence(route.status),
            execution_status=route.execution_status,
            prompt_sent=route.prompt_sent,
            decided_by=route.decided_by,
            created_at=route.created_at,
            approved_at=route.decided_at if route.status in (
                TaskApprovalStatus.APPROVED, TaskApprovalStatus.EXECUTING, TaskApprovalStatus.EXECUTED,
            ) else None,
            rejected_at=route.decided_at if route.status == TaskApprovalStatus.REJECTED else None,
            executed_at=route.executed_at,
            runtime_state=_runtime_state,
        )
    except Exception:
        logger.error(
            "task_persistence: failed to persist task %s (status=%s) — "
            "in-memory state is authoritative for this process but will "
            "not survive a restart until this succeeds",
            route.task_id, route.status.value, exc_info=True,
        )


def _approval_status_for_persistence(status: "TaskApprovalStatus") -> str:
    """Narrow the in-memory status enum to the durable approval_status
    column's allowed values (PENDING/APPROVED/REJECTED/REVISION_REQUESTED/
    CANCELLED).

    EXECUTING and EXECUTED both mean "was approved, and execution has since
    progressed" — the approval decision itself never changes once made, so
    both persist as APPROVED. The execution_status column is the one that
    tracks executing/executed/failed/blocked_by_provider_limit separately.
    """
    if status in (TaskApprovalStatus.EXECUTING, TaskApprovalStatus.EXECUTED):
        return TaskApprovalStatus.APPROVED.value
    return status.value


def _route_from_row(row: dict) -> Optional["TaskRoute"]:
    """Reconstruct a :class:`TaskRoute` from a durable ``task_persistence``
    row. Shared by ``load_from_persistence``, ``list_for_session``, and
    ``resolve_for_callback`` so all three durable-read paths stay in sync.

    Returns ``None`` (and logs) for a malformed row rather than raising —
    callers treat that the same as "not found".
    """
    try:
        return TaskRoute(
            task_id=row["task_id"],
            session_key=row["session_key"],
            chat_id=row["chat_id"],
            thread_id=row["message_thread_id"] or "",
            user_id=row.get("user_id") or "",
            request_text=row["request_text"],
            risk=RiskLevel(row["risk_level"]),
            agent=AgentSelection(
                provider=row["selected_provider"], model=row["selected_model"]
            ),
            status=TaskApprovalStatus(row["approval_status"]),
            created_at=row["created_at"],
            decided_at=row.get("approved_at") or row.get("rejected_at"),
            decided_by=row.get("decided_by"),
            executed_at=row.get("executed_at"),
            execution_status=row["execution_status"],
            prompt_sent=bool(row.get("prompt_sent")),
            dedupe_key=row.get("dedupe_key"),
            execution_claim_token=row.get("execution_claim_token"),
        )
    except (ValueError, KeyError):
        logger.error(
            "task_persistence: skipping malformed row for task %s",
            row.get("task_id", "?"), exc_info=True,
        )
        return None


class TaskApprovalRegistry:
    """Thread-safe registry for task risk-routing + approval state.

    Mirrors the atomic pop/consume idempotency pattern used by
    ``tools.approval``'s gateway approval queue, but keyed by ``task_id`` and
    carrying task-routing fields (risk, selected agent) rather than
    shell-command payloads.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, TaskRoute] = {}
        self._dedupe: dict[str, str] = {}  # dedupe_key -> task_id

    def create_or_get(
        self,
        *,
        dedupe_key: Optional[str],
        session_key: str,
        chat_id: str,
        thread_id: str,
        user_id: str,
        request_text: str,
        risk: RiskLevel,
        agent: AgentSelection,
    ) -> TaskRoute:
        """Create a new task route, or return the existing one for ``dedupe_key``.

        Idempotent duplicate protection: a redelivered Telegram update (same
        ``dedupe_key``, e.g. ``f"{session_key}:{message_id}"``) resolves to
        the SAME task rather than spawning a second approval request or a
        second execution.
        """
        with self._lock:
            if dedupe_key:
                existing_id = self._dedupe.get(dedupe_key)
                if existing_id is not None:
                    existing = self._tasks.get(existing_id)
                    # Telegram retries preserve the original payload.  Do
                    # not let a reused/malformed message id make a different
                    # request inherit the earlier route in this process.
                    if existing is not None and existing.request_text == request_text:
                        return _copy(existing)
            task_id = uuid.uuid4().hex
            auto_approved = not requires_approval(risk)
            status = TaskApprovalStatus.APPROVED if auto_approved else TaskApprovalStatus.PENDING
            route = TaskRoute(
                task_id=task_id,
                session_key=session_key,
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
                request_text=request_text,
                risk=risk,
                agent=agent,
                status=status,
                dedupe_key=dedupe_key,
            )
            if auto_approved:
                route.decided_at = time.time()
                route.decided_by = "auto:risk_router"
            self._tasks[task_id] = route
            if dedupe_key:
                self._dedupe[dedupe_key] = task_id
        _audit("created", route)
        _persist(route)
        return _copy(route)

    def get(self, task_id: str) -> Optional[TaskRoute]:
        with self._lock:
            route = self._tasks.get(task_id)
            return _copy(route) if route else None

    def claim_prompt(self, task_id: str) -> Optional[TaskRoute]:
        """Atomically claim the one approval prompt for a pending task."""
        with self._lock:
            route = self._tasks.get(task_id)
            if route is None or route.status != TaskApprovalStatus.PENDING:
                return None
            if route.prompt_sent:
                return None
            route.prompt_sent = True
            snapshot = _copy(route)
        _audit("prompt_claimed", snapshot)
        _persist(snapshot)
        return snapshot

    def release_prompt_claim(self, task_id: str) -> None:
        """Allow a failed delivery attempt to be retried safely."""
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None and route.status == TaskApprovalStatus.PENDING:
                route.prompt_sent = False

    def approve(self, task_id: str, decided_by: str) -> Optional[TaskRoute]:
        """Atomically verify PENDING and transition to APPROVED.

        Returns ``None`` if the task is unknown or not pending — including
        a second call for a task already approved/rejected. Callers MUST
        treat ``None`` as "already handled", never retry as a fresh
        approval. This is the sole authorization + atomic-consume point for
        the approval decision itself (execution is gated separately by
        :meth:`consume_for_execution`).

        If the task is not present in this process's in-memory registry
        (e.g. it was created by a different process, or this process
        restarted without ever loading it), falls back to the durable
        ``task_persistence.approve_task`` compare-and-set — the identical
        PENDING-only guarantee, enforced in the database rather than in
        memory — and, on success, hydrates the in-memory registry from the
        now-updated durable row so subsequent calls in this process see it.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                if route.status != TaskApprovalStatus.PENDING:
                    return None
                route.status = TaskApprovalStatus.APPROVED
                route.decided_at = time.time()
                route.decided_by = decided_by
                snapshot = _copy(route)
                in_memory = True
            else:
                in_memory = False

        if in_memory:
            _audit("approved", snapshot)
            _persist(snapshot)
            return snapshot

        return self._approve_durable_only(task_id, decided_by)

    def _approve_durable_only(self, task_id: str, decided_by: str) -> Optional[TaskRoute]:
        try:
            from gateway.task_persistence import approve_task as _durable_approve

            ok = _durable_approve(task_id, decided_by=decided_by)
        except Exception:
            logger.error(
                "task_persistence: durable approve_task failed for task %s",
                task_id, exc_info=True,
            )
            return None
        if not ok:
            return None
        return self._hydrate_from_durable_row(task_id)

    def reject(self, task_id: str, decided_by: str) -> Optional[TaskRoute]:
        """Atomically verify PENDING and transition to REJECTED.

        Returns ``None`` if the task is unknown or not pending. A rejected
        task can never later be approved or executed — :meth:`approve` and
        :meth:`consume_for_execution` both require the prior state
        (PENDING / APPROVED respectively), which REJECTED never satisfies.

        Falls back to the durable ``task_persistence.reject_task``
        compare-and-set when the task is absent from this process's
        in-memory registry, mirroring :meth:`approve`'s durable-only path.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                if route.status != TaskApprovalStatus.PENDING:
                    return None
                route.status = TaskApprovalStatus.REJECTED
                route.decided_at = time.time()
                route.decided_by = decided_by
                route.execution_status = "rejected"
                snapshot = _copy(route)
                in_memory = True
            else:
                in_memory = False

        if in_memory:
            _audit("rejected", snapshot)
            _persist(snapshot)
            return snapshot

        try:
            from gateway.task_persistence import reject_task as _durable_reject

            ok = _durable_reject(task_id, decided_by=decided_by)
        except Exception:
            logger.error(
                "task_persistence: durable reject_task failed for task %s",
                task_id, exc_info=True,
            )
            return None
        if not ok:
            return None
        return self._hydrate_from_durable_row(task_id)

    def _hydrate_from_durable_row(self, task_id: str) -> Optional[TaskRoute]:
        """Re-read a task's row after a durable-only mutation and load it
        into this process's in-memory registry, so later calls in the same
        process (e.g. the follow-up ``consume_for_execution`` after an
        Approve) see consistent state without a second DB round trip.
        """
        try:
            from gateway.task_persistence import get_task_row

            row = get_task_row(task_id)
        except Exception:
            logger.error(
                "task_persistence: failed to re-read task %s after a "
                "durable-only mutation", task_id, exc_info=True,
            )
            return None
        if row is None:
            return None
        route = _route_from_row(row)
        if route is None:
            return None
        with self._lock:
            self._tasks[route.task_id] = route
            if route.dedupe_key:
                self._dedupe[route.dedupe_key] = route.task_id
            snapshot = _copy(route)
        _audit(route.status.value, snapshot)
        return snapshot

    def consume_for_execution(self, task_id: str) -> Optional[TaskRoute]:
        """Atomically verify APPROVED and transition to EXECUTING.

        A task can be consumed for execution at most once — the single
        execution gate. Returns ``None`` for anything not currently
        APPROVED (unknown, still pending, rejected, or already consumed),
        so "approve twice" or "run twice" can never execute twice.

        This gate is durable across restarts: the in-memory compare-and-set
        below is followed by a durable claim (``task_persistence.
        claim_execution``) that performs the identical
        APPROVED-and-unclaimed-only UPDATE against the persisted row. If the
        in-memory registry was rebuilt after a restart (see
        ``load_from_persistence``) and a second process/duplicate delivery
        races this call, the durable claim is the source of truth: failing
        to acquire it reverts the in-memory transition and returns ``None``
        rather than letting a task execute without a durable claim.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is None or route.status != TaskApprovalStatus.APPROVED:
                return None
            previous_execution_status = route.execution_status
            route.status = TaskApprovalStatus.EXECUTING
            route.execution_status = "executing"
            snapshot = _copy(route)

        try:
            from gateway.task_persistence import claim_execution

            token = claim_execution(task_id)
        except Exception:
            logger.error(
                "task_persistence: durable claim_execution failed for task "
                "%s — proceeding on in-memory claim only (this process's "
                "own in-memory gate still prevents a same-process double "
                "execution, but a restart could lose the claim)",
                task_id, exc_info=True,
            )
            token = "unavailable"

        if token is None:
            # Another process/replica already holds the durable claim, OR
            # (e.g. a recovery_required row) the claim token was never NULL
            # to begin with. Revert the in-memory transition to whatever
            # execution_status it actually had before this attempt — NOT
            # unconditionally "not_started" — so a recovery_required task
            # is not silently mis-flagged as fresh/never-run. Matches the
            # "second approval/consume never executes" contract either way.
            with self._lock:
                route = self._tasks.get(task_id)
                if route is not None and route.status == TaskApprovalStatus.EXECUTING:
                    route.status = TaskApprovalStatus.APPROVED
                    route.execution_status = previous_execution_status
            return None

        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                route.execution_claim_token = token
                snapshot = _copy(route)
        _audit("executing", snapshot)
        _persist(snapshot)
        return snapshot

    def mark_executed(self, task_id: str, *, success: bool) -> None:
        with self._lock:
            route = self._tasks.get(task_id)
            if route is None:
                return
            route.status = TaskApprovalStatus.EXECUTED
            route.execution_status = "executed" if success else "failed"
            route.executed_at = time.time()
            snapshot = _copy(route)
        _audit("executed", snapshot)
        _persist(snapshot)
        try:
            from gateway.task_persistence import mark_executed as _durable_mark_executed

            _durable_mark_executed(task_id, success=success)
        except Exception:
            logger.error(
                "task_persistence: failed to durably mark task %s executed",
                task_id, exc_info=True,
            )

    def mark_blocked_by_provider_limit(self, task_id: str) -> Optional[TaskRoute]:
        """Record that execution stalled on a provider/session quota limit.

        Scoped to this single task only — other tasks, sessions, and
        Telegram topics are untouched, so a Claude quota block never stalls
        Codex LOW/MEDIUM routing or any other approval flow. The task is
        reverted from EXECUTING back to APPROVED (its execution claim
        token is cleared, both in memory and durably) so it stays
        resumable: a later manual retry can call ``consume_for_execution``
        again once the quota clears. No fallback model is substituted here
        or anywhere else in this module — the task keeps its originally
        selected agent (claude-sonnet-5/anthropic) forever.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is None:
                return None
            route.status = TaskApprovalStatus.APPROVED
            route.execution_status = "blocked_by_provider_limit"
            route.execution_claim_token = None
            snapshot = _copy(route)
        _audit("blocked_by_provider_limit", snapshot)
        _persist(snapshot)
        try:
            from gateway.task_persistence import mark_blocked_by_provider_limit as _durable_block

            _durable_block(task_id)
        except Exception:
            logger.error(
                "task_persistence: failed to durably mark task %s "
                "blocked_by_provider_limit",
                task_id, exc_info=True,
            )
        return snapshot

    def cancel(self, task_id: str) -> Optional[TaskRoute]:
        """Cancel a task if it is PENDING, or APPROVED-but-not-executing.

        Eligible in-memory states: PENDING, or APPROVED with
        ``execution_status`` in {not_started, blocked_by_provider_limit,
        recovery_required}. Explicitly NOT eligible: EXECUTING (no safe
        cancellation infrastructure exists for an in-flight agent turn —
        cancelling the row here without stopping the running turn would
        just desync the two), EXECUTED, REJECTED, or already CANCELLED.

        The durable ``task_persistence.cancel_task`` CAS is the ultimate
        authority (mirrors ``consume_for_execution``'s in-memory-then-durable
        pattern): if the durable claim fails (row changed underneath, e.g. a
        resume won the race, or the row was reloaded after a restart with a
        different execution_status than this process's stale copy believed),
        the in-memory transition is reverted and this returns ``None``.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                eligible = route.status == TaskApprovalStatus.PENDING or (
                    route.status == TaskApprovalStatus.APPROVED
                    and route.execution_status in (
                        "not_started", "blocked_by_provider_limit", "recovery_required",
                    )
                )
                if not eligible:
                    return None
                previous_status = route.status
                previous_execution_status = route.execution_status
                route.status = TaskApprovalStatus.CANCELLED
                route.execution_status = "cancelled"
                route.execution_claim_token = None
                snapshot = _copy(route)
                in_memory = True
            else:
                in_memory = False

        if not in_memory:
            return self._cancel_durable_only(task_id)

        try:
            from gateway.task_persistence import cancel_task as _durable_cancel

            durable_ok = _durable_cancel(task_id)
        except Exception:
            logger.error(
                "task_persistence: durable cancel_task failed for task %s — "
                "reverting in-memory cancel to avoid diverging from the "
                "durable row", task_id, exc_info=True,
            )
            durable_ok = False

        if not durable_ok:
            with self._lock:
                route = self._tasks.get(task_id)
                if route is not None and route.status == TaskApprovalStatus.CANCELLED:
                    route.status = previous_status
                    route.execution_status = previous_execution_status
            return None

        _audit("cancelled", snapshot)
        return snapshot

    def _cancel_durable_only(self, task_id: str) -> Optional[TaskRoute]:
        """Durable-only cancel path for a task absent from this process's
        in-memory registry (see :meth:`cancel`'s docstring). The eligibility
        check lives entirely in ``task_persistence.cancel_task``'s WHERE
        clause; on success the row is hydrated into memory as CANCELLED.
        """
        try:
            from gateway.task_persistence import cancel_task as _durable_cancel

            ok = _durable_cancel(task_id)
        except Exception:
            logger.error(
                "task_persistence: durable cancel_task failed for task %s",
                task_id, exc_info=True,
            )
            return None
        if not ok:
            return None
        return self._hydrate_from_durable_row(task_id)

    def resume(self, task_id: str) -> Optional[TaskRoute]:
        """Explicitly resume a BLOCKED_BY_PROVIDER_LIMIT or
        RECOVERY_REQUIRED task — never automatic, always a distinct user
        action (Retry/Resume button or command).

        The originally selected agent (``route.agent``) is never altered —
        no fallback provider/model is ever substituted here, for any risk
        level, matching the router's HIGH/CRITICAL -> claude-sonnet-5
        contract. Returns the snapshot with ``status=EXECUTING`` on success
        so the caller can immediately re-dispatch it (same shape as
        ``consume_for_execution``); returns ``None`` if the durable CAS
        finds the row no longer eligible (already resumed by a duplicate
        tap, already cancelled, etc.).

        Works whether or not the task is present in this process's
        in-memory registry: the eligibility check that matters is the
        durable ``task_persistence.resume_task`` compare-and-set below, not
        the in-memory pre-check, which is only a cheap early-exit when we
        already have a stale-but-usually-accurate copy in memory.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                eligible = route.status == TaskApprovalStatus.APPROVED and (
                    route.execution_status in ("blocked_by_provider_limit", "recovery_required")
                )
                if not eligible:
                    return None

        try:
            from gateway.task_persistence import resume_task as _durable_resume

            token = _durable_resume(task_id)
        except Exception:
            logger.error(
                "task_persistence: durable resume_task failed for task %s",
                task_id, exc_info=True,
            )
            token = None

        if token is None:
            # Not eligible per the durable row (duplicate Retry tap, or the
            # row changed underneath this process) — no in-memory mutation.
            return None

        with self._lock:
            route = self._tasks.get(task_id)
            if route is None:
                # Task was never in this process's memory (durable-only
                # path): synthesize the in-memory entry from the row we
                # just durably claimed, rather than dropping the claim.
                pass
            else:
                route.status = TaskApprovalStatus.EXECUTING
                route.execution_status = "executing"
                route.execution_claim_token = token
                snapshot = _copy(route)

        if route is None:
            try:
                from gateway.task_persistence import get_task_row

                row = get_task_row(task_id)
            except Exception:
                logger.error(
                    "task_persistence: failed to re-read task %s after "
                    "durable-only resume claim", task_id, exc_info=True,
                )
                return None
            if row is None:
                return None
            hydrated = _route_from_row(row)
            if hydrated is None:
                return None
            # _route_from_row derives .status from the durable
            # approval_status column, which stays 'approved' even while
            # execution_status progresses to 'executing' (see
            # _approval_status_for_persistence) — override it explicitly so
            # the hydrated in-memory copy matches the EXECUTING semantics
            # the non-durable branch above sets directly.
            hydrated.status = TaskApprovalStatus.EXECUTING
            hydrated.execution_status = "executing"
            hydrated.execution_claim_token = token
            with self._lock:
                self._tasks[hydrated.task_id] = hydrated
                if hydrated.dedupe_key:
                    self._dedupe[hydrated.dedupe_key] = hydrated.task_id
                snapshot = _copy(hydrated)

        _audit("resumed", snapshot)
        _persist(snapshot)
        return snapshot

    def list_for_session(self, session_key: str, limit: int = 10) -> list["TaskRoute"]:
        """Newest-first tasks for exactly one session_key (one Telegram
        topic/DM), sourced from the durable rows so a restarted process's
        ``/tasks`` still shows history from before the restart.

        Isolation is enforced entirely by the exact ``session_key`` match in
        ``task_persistence.list_tasks_for_session`` — the same session_key
        every task in this topic/session was created with (see
        ``gateway.session.build_telegram_topic_session_key``). A different
        chat_id or thread_id produces a different session_key string, so
        this can never return another topic's or another chat's tasks.
        """
        try:
            from gateway.task_persistence import list_tasks_for_session

            rows = list_tasks_for_session(session_key, limit=limit)
        except Exception:
            logger.error(
                "task_persistence: list_tasks_for_session failed for "
                "session %s", session_key, exc_info=True,
            )
            return []

        routes: list[TaskRoute] = []
        for row in rows:
            route = _route_from_row(row)
            if route is not None:
                routes.append(route)
        return routes

    def resolve_for_callback(self, task_id: str) -> Optional[TaskRoute]:
        """Resolve a task for a Telegram callback (Approve/Reject/Revise/
        Cancel/Retry), trying the in-memory registry first and falling back
        to the durable V1.1 row if not found in memory.

        This is READ-ONLY reconstruction — it does not insert the durably
        loaded row back into ``self._tasks``, so it never silently changes
        this process's hot-registry state as a side effect of a lookup. The
        caller (adapter callback handler) uses the returned snapshot only to
        run ownership/session validation and to decide which registry
        method (``approve``/``reject``/``cancel``/``resume``) to call next;
        those methods each independently re-verify eligibility against the
        durable row via their own atomic CAS before mutating anything, so a
        stale or reconstructed snapshot here can never itself cause an
        unsafe transition — at worst a stale read makes the caller attempt
        a transition that the CAS then correctly rejects.

        Never auto-executes: this method performs no state transition and
        no execution claim by itself.
        """
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                return _copy(route)

        try:
            from gateway.task_persistence import get_task_row

            row = get_task_row(task_id)
        except Exception:
            logger.error(
                "task_persistence: durable get_task_row failed while "
                "resolving callback for task %s", task_id, exc_info=True,
            )
            return None
        if row is None:
            return None
        return _route_from_row(row)

    @staticmethod
    def validate_callback_identity(
        route: "TaskRoute", *, platform: str, chat_id: str,
        thread_id: Optional[str],
    ) -> bool:
        """Verify a callback's originating chat/topic matches the task's
        persisted identity exactly. Read-only; performs no mutation.

        Checks, in order:
          - platform is telegram (this router only ever creates Telegram
            tasks; a non-Telegram caller is trivially a mismatch)
          - chat_id matches exactly (string comparison)
          - thread_id matches exactly, EXCEPT that a private/general lane
            is intentionally normalized: an absent/None caller thread_id
            and a stored thread_id of "" both mean "no forum topic" (DM or
            a non-forum group), so those two both compare equal rather than
            None != "" failing a legitimate private-chat callback.
          - session_key, independently re-derived from the caller's own
            chat_id/thread_id via the same canonical builder used at task
            creation (``gateway.session.build_telegram_topic_session_key``),
            must match the task's stored ``session_key`` exactly. This is
            defense-in-depth on top of the chat_id/thread_id checks above:
            it catches any future divergence between how those two fields
            are compared and how session_key is actually derived, rather
            than trusting the field-by-field checks alone.

        Returns False (fail closed) for any mismatch or malformed input —
        callers must treat False as "deny, no state change, no info leak
        beyond a generic message".
        """
        if platform != "telegram":
            return False
        if str(route.chat_id) != str(chat_id or ""):
            return False
        route_thread = str(route.thread_id or "")
        caller_thread = str(thread_id) if thread_id not in (None, "") else ""
        if route_thread != caller_thread:
            return False

        try:
            from gateway.session import build_telegram_topic_session_key

            expected_session_key = build_telegram_topic_session_key(chat_id, thread_id)
        except Exception:
            logger.error(
                "task_router: failed to derive session_key for callback "
                "identity validation (task %s) — failing closed",
                route.task_id, exc_info=True,
            )
            return False
        return route.session_key == expected_session_key

    def load_from_persistence(self) -> int:
        """Startup recovery: rebuild in-memory state from durable rows.

        Called once at gateway startup (before any Telegram traffic is
        processed). Loads every non-terminal row (PENDING or APPROVED) back
        into memory so approvals/rejections and the execution claim gate
        keep working across a restart. Rows already EXECUTED/REJECTED are
        terminal and are intentionally NOT reloaded into the hot registry —
        they need no further transitions and a lookup miss on an old
        terminal task_id is expected/safe (callers treat unknown task_id as
        already-handled).

        Any row found still EXECUTING at startup (previous process died
        mid-run) is flagged RECOVERY_REQUIRED by
        ``task_persistence.recover_stale_executing_tasks`` — called first,
        below — and is loaded here with that flag intact, NOT re-queued for
        execution. This function never calls ``consume_for_execution`` or
        otherwise auto-resumes anything.
        """
        try:
            from gateway.task_persistence import (
                load_incomplete_tasks,
                recover_stale_executing_tasks,
            )

            recover_stale_executing_tasks()
            rows = load_incomplete_tasks()
        except Exception:
            logger.error(
                "task_persistence: failed to load incomplete tasks at "
                "startup — pending/approved Telegram tasks from the "
                "previous process will not be recoverable this boot",
                exc_info=True,
            )
            return 0

        loaded = 0
        with self._lock:
            for row in rows:
                route = _route_from_row(row)
                if route is None:
                    continue
                self._tasks[route.task_id] = route
                if route.dedupe_key:
                    self._dedupe[route.dedupe_key] = route.task_id
                loaded += 1
        if loaded:
            logger.info(
                "task_persistence: recovered %d incomplete Telegram task(s) "
                "from the previous process", loaded,
            )
        return loaded


_registry = TaskApprovalRegistry()


def get_task_registry() -> TaskApprovalRegistry:
    return _registry


def _audit(event: str, route: TaskRoute) -> None:
    """Emit one structured audit log line for a task-routing lifecycle event.

    Deliberately a single ``logger.info`` call with lazy ``%s`` args (not an
    f-string) so the standard logging pipeline's ``RedactingFormatter``
    (see ``hermes_logging.py``) gets a chance to scrub secret-shaped
    substrings before anything reaches disk.
    """
    logger.info(
        "task_audit event=%s task_id=%s chat_id=%s message_thread_id=%s "
        "risk=%s agent_provider=%s agent_model=%s approval_status=%s "
        "execution_status=%s request_preview=%r created_at=%s decided_at=%s "
        "decided_by=%s executed_at=%s",
        event,
        route.task_id,
        route.chat_id,
        route.thread_id or "",
        route.risk.value,
        route.agent.provider,
        route.agent.model,
        route.status.value,
        route.execution_status,
        _preview(route.request_text),
        route.created_at,
        route.decided_at,
        route.decided_by,
        route.executed_at,
    )
